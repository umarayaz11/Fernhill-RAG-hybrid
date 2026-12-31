"""The web app: JSON API and the demo pages."""

import json
import logging
import math
import time
import uuid
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StringConstraints
from starlette.concurrency import run_in_threadpool

from app.agent import Agent, OutOfBudget, PendingActions, run_confirmed
from app.answer import REFUSAL, ChatClient, LLMError, generate
from app.config import ROOT, Settings, get_settings
from app.limits import DailyBudget, RateLimiter
from app.mcp_server import create_server, http_app
from app.models import BgeEmbedder, MiniLmReranker
from app.orders import OrderStore
from app.retrieval import Result, Retrieval, Retriever
from app.store import open_store

STATIC = ROOT / "app" / "static"
log = logging.getLogger("rag")


class AskRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=300)]


class Source(BaseModel):
    id: str
    title: str
    heading: str
    text: str
    updated: str


class Ranked(BaseModel):
    """One section and its position at each step. null means that step did not return it."""

    id: str
    title: str
    heading: str
    bm25: int | None
    embeddings: int | None
    fused: int
    reranked: int
    score: float


class AskResponse(BaseModel):
    request_id: str
    # answered: written by the language model. passages: no model, closest text only.
    # refused: the documents do not cover the question.
    status: Literal["answered", "passages", "refused"]
    answer: str
    cited: list[int] = Field(description="Numbers of the sources used, starting at 1")
    sources: list[Source]
    ranking: list[Ranked]
    timings_ms: dict[str, float]
    notice: str | None = None


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class ChatRequest(BaseModel):
    """The whole conversation, oldest first. The server does not store it."""

    messages: Annotated[list[Message], Field(min_length=1, max_length=12)]


class ChatStep(BaseModel):
    tool: str
    label: str
    ok: bool


class Action(BaseModel):
    """Something the customer must confirm before it is sent."""

    id: str
    tool: str
    order_id: str
    product_name: str
    reason: str
    return_cost: str
    expected_refund: str


class ChatResponse(BaseModel):
    request_id: str
    answer: str
    cited: list[int]
    sources: list[Source]
    steps: list[ChatStep]
    action: Action | None = None
    notice: str | None = None


class ConfirmRequest(BaseModel):
    id: Annotated[str, StringConstraints(max_length=100)]


class ConfirmResponse(BaseModel):
    sent: bool
    message: str


def build_retriever(settings: Settings) -> Retriever:
    embedder = BgeEmbedder(settings.models_dir / "embedder", settings.onnx_threads)
    reranker = MiniLmReranker(settings.models_dir / "reranker", settings.onnx_threads)
    store = open_store(
        settings.database_url.get_secret_value(), settings.index_dir, embedder.dimensions
    )
    return Retriever(
        store,
        embedder,
        reranker,
        candidates=settings.candidates,
        rrf_k=settings.rrf_k,
        rerank_depth=settings.rerank_depth,
        top_k=settings.top_k,
    )


def is_covered(found: Retrieval, settings: Settings) -> bool:
    """False when neither model sees a link between the question and any section."""
    return (
        found.best_score >= settings.min_rerank_score
        or found.best_similarity >= settings.min_similarity
    )


def build_client(settings: Settings, max_wait: float = 0) -> ChatClient | None:
    if not settings.llm_enabled:
        return None
    return ChatClient(
        settings.llm_base_url,
        settings.llm_api_key.get_secret_value(),
        settings.llm_model,
        settings.llm_timeout_seconds,
        settings.llm_max_tokens,
        max_wait,
    )


def create_app(
    settings: Settings | None = None,
    retriever: Retriever | None = None,
    client: ChatClient | None = None,
) -> FastAPI:
    """Tests pass in small fakes; production builds the real parts at start-up."""
    settings = settings or get_settings()

    orders = OrderStore(settings.demo_reset_seconds)
    server = create_server(lambda: app.state.retriever, orders)
    pending = PendingActions()
    mcp_token = settings.mcp_token.get_secret_value()
    mcp_app = http_app(server, mcp_token) if mcp_token else None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.retriever = retriever or build_retriever(settings)
        app.state.client = client or build_client(settings)
        async with AsyncExitStack() as stack:
            if mcp_app:
                await stack.enter_async_context(server.session_manager.run())
            yield

    app = FastAPI(
        title="Fernhill Help",
        description="A shop assistant: hybrid RAG for documents and MCP tools for orders.",
        version="1.1.0",
        lifespan=lifespan,
    )
    limiter = RateLimiter(settings.rate_limit_per_minute)
    budget = DailyBudget(settings.llm_daily_limit)

    def check_rate(request: Request) -> None:
        visitor = request.client.host if request.client else "unknown"
        forwarded = request.headers.get("x-forwarded-for")
        if settings.trust_proxy and forwarded:
            visitor = forwarded.split(",")[0].strip()
        wait = limiter.retry_after(visitor)
        if wait is not None:
            seconds = math.ceil(wait)
            raise HTTPException(
                429,
                f"Too many questions. Try again in {seconds} seconds.",
                headers={"Retry-After": str(seconds)},
            )

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        # FastAPI's /docs page loads its scripts from a CDN, so it is left out.
        if not request.url.path.startswith(("/docs", "/redoc")):
            response.headers["Content-Security-Policy"] = "default-src 'self'; img-src 'self' data:"
        return response

    # A normal function, not async: FastAPI runs it in a thread, so the models
    # do not block other requests.
    @app.post("/api/ask", response_model=AskResponse, dependencies=[Depends(check_rate)])
    def ask(body: AskRequest, request: Request) -> AskResponse:
        request_id = uuid.uuid4().hex[:12]
        found = request.app.state.retriever.retrieve(body.question)
        top = found.selected
        llm = request.app.state.client
        status, text, cited, notice = "refused", REFUSAL, [], None

        if is_covered(found, settings):
            status, text = "passages", "These sections match your question best."
            if llm is None:
                notice = "No language model is connected, so this shows the source text."
            elif not budget.take():
                notice = "Today's limit for written answers is used up. This shows the source text."
            else:
                start = time.perf_counter()
                try:
                    answer = generate(llm, body.question, [r.chunk for r in top])
                    status = "refused" if answer.refused else "answered"
                    text, cited = answer.text, answer.cited
                except LLMError as error:
                    log.warning("request=%s %s", request_id, error)
                    notice = "The language model is unavailable, so this shows the source text."
                found.timings_ms["answer"] = round((time.perf_counter() - start) * 1000, 1)

        # The question is left out of the log because customers may type personal details.
        log.info(
            json.dumps(
                {
                    "request": request_id,
                    "status": status,
                    "best_score": found.best_score,
                    "best_similarity": found.best_similarity,
                    "sources": [r.chunk.id for r in top],
                    "timings_ms": found.timings_ms,
                }
            )
        )
        return AskResponse(
            request_id=request_id,
            status=status,
            answer=text,
            cited=cited,
            sources=[] if status == "refused" else [_source(r) for r in top],
            ranking=[_ranked(r) for r in found.results],
            timings_ms=found.timings_ms,
            notice=notice,
        )

    @app.post("/api/chat", response_model=ChatResponse, dependencies=[Depends(check_rate)])
    async def chat(body: ChatRequest, request: Request) -> ChatResponse:
        if body.messages[-1].role != "user":
            raise HTTPException(422, "The last message must be from the user.")
        request_id = uuid.uuid4().hex[:12]
        llm = request.app.state.client
        notice = "No language model is connected, so this shows documents only, not orders."
        if llm is not None:
            try:
                agent = Agent(llm, server, pending, budget.take)
                reply = await agent.reply([m.model_dump() for m in body.messages])
                # Tool names only: labels and messages may hold personal details.
                log.info(
                    json.dumps({"request": request_id, "tools": [s.tool for s in reply.steps]})
                )
                return ChatResponse(
                    request_id=request_id,
                    answer=reply.text,
                    cited=reply.cited,
                    sources=reply.sources,
                    steps=[vars(step) for step in reply.steps],
                    action=reply.action,
                )
            except OutOfBudget:
                notice = "Today's limit for the assistant is used up, so this shows documents only."
            except LLMError as error:
                log.warning("request=%s %s", request_id, error)
                notice = "The language model is unavailable, so this shows documents only."

        found = await run_in_threadpool(
            request.app.state.retriever.retrieve, body.messages[-1].content[:300]
        )
        return ChatResponse(
            request_id=request_id,
            answer="These sections match your question best.",
            cited=[],
            sources=[_source(r) for r in found.selected],
            steps=[],
            notice=notice,
        )

    @app.post("/api/confirm", response_model=ConfirmResponse, dependencies=[Depends(check_rate)])
    async def confirm(body: ConfirmRequest) -> dict:
        """Send an action that the customer has confirmed."""
        result = await run_confirmed(server, pending, body.id)
        if result is None:
            raise HTTPException(410, "This request has expired or was already sent. Ask again.")
        return result

    @app.get("/api/evals")
    def evals() -> dict:
        """The saved eval results behind the scoreboard page."""
        output: dict = {}
        for name in ("retrieval", "answers", "agent"):
            path = settings.results_dir / f"{name}.json"
            output[name] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
        return output

    @app.get("/healthz")
    def health(request: Request) -> dict:
        return {
            "status": "ok",
            "chunks": len(request.app.state.retriever.chunks),
            "language_model": request.app.state.client is not None,
        }

    @app.get("/", include_in_schema=False)
    def home() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/search", include_in_schema=False)
    def search_page() -> FileResponse:
        return FileResponse(STATIC / "search.html")

    @app.get("/evals", include_in_schema=False)
    def evals_page() -> FileResponse:
        return FileResponse(STATIC / "evals.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    if mcp_app:
        app.mount("/", mcp_app)  # last, so it only receives /mcp
    return app


def _source(result: Result) -> Source:
    c = result.chunk
    return Source(id=c.id, title=c.title, heading=c.heading, text=c.text, updated=c.updated)


def _ranked(result: Result) -> Ranked:
    return Ranked(
        id=result.chunk.id,
        title=result.chunk.title,
        heading=result.chunk.heading,
        bm25=result.bm25_rank,
        embeddings=result.embedding_rank,
        fused=result.rrf_rank,
        reranked=result.rerank_rank or 0,
        score=result.rerank_score or 0.0,
    )


logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
# The MCP library logs failed tool calls with their input, which can hold an email address
logging.getLogger("mcp").setLevel(logging.WARNING)
app = create_app()
