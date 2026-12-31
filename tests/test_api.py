import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app.answer import REFUSAL, ChatClient, LLMError, check_citations
from app.chunking import load_chunks
from app.config import ROOT, Settings
from app.limits import DailyBudget, RateLimiter
from app.main import create_app
from app.retrieval import Retriever
from app.store import FileStore
from tests.fakes import FakeClient, FakeEmbedder, FakeReranker


@pytest.fixture
def make_client(tmp_path):
    store = FileStore(tmp_path)
    store.sync(load_chunks(ROOT / "data" / "docs"), FakeEmbedder())
    retriever = Retriever(store, FakeEmbedder(), FakeReranker())

    def make(llm=None, **overrides):
        settings = Settings(_env_file=None, llm_api_key="", results_dir=tmp_path, **overrides)
        return TestClient(create_app(settings, retriever, llm))

    return make


def ask(client, question="How do I empty the toaster crumb tray?", **kwargs):
    return client.post("/api/ask", json={"question": question}, **kwargs)


def test_answer_with_citation(make_client):
    llm = FakeClient("Slide out the tray once a week [1]. Made up [9].")
    with make_client(llm) as client:
        data = ask(client).json()
    assert data["status"] == "answered"
    assert data["answer"] == "Slide out the tray once a week [1]. Made up."
    assert data["cited"] == [1]
    assert len(data["sources"]) == 5
    assert data["sources"][0]["id"].startswith("to-120-toaster")
    assert [r["reranked"] for r in data["ranking"]] == list(range(1, len(data["ranking"]) + 1))


def test_unrelated_question_never_reaches_the_model(make_client):
    llm = FakeClient()
    with make_client(llm) as client:
        data = ask(client, "zebra quantum giraffe").json()
    assert (data["status"], data["answer"], data["sources"]) == ("refused", REFUSAL, [])
    assert llm.calls == []


def test_model_refusal_is_reported(make_client):
    with make_client(FakeClient(REFUSAL.replace("'", "’"))) as client:
        assert ask(client).json()["status"] == "refused"


def test_works_without_a_language_model(make_client):
    with make_client() as client:
        data = ask(client).json()
        assert client.get("/healthz").json()["language_model"] is False
    assert data["status"] == "passages"
    assert data["sources"] and "No language model" in data["notice"]


def test_model_failure_still_returns_sources(make_client):
    with make_client(FakeClient(error=LLMError("HTTP 500"))) as client:
        response = ask(client)
    assert response.status_code == 200
    assert response.json()["status"] == "passages"
    assert "unavailable" in response.json()["notice"]


def test_daily_budget_stops_model_calls(make_client):
    llm = FakeClient()
    with make_client(llm, llm_daily_limit=1) as client:
        assert ask(client).json()["status"] == "answered"
        assert ask(client).json()["status"] == "passages"
    assert len(llm.calls) == 1


def test_rate_limit(make_client):
    with make_client(rate_limit_per_minute=2) as client:
        assert [ask(client).status_code for _ in range(3)] == [200, 200, 429]
        assert int(ask(client).headers["retry-after"]) > 0


def test_forwarded_address_is_used_only_when_trusted(make_client):
    def codes(client):
        return [
            ask(client, headers={"X-Forwarded-For": f"10.0.0.{n}"}).status_code for n in range(2)
        ]

    with make_client(rate_limit_per_minute=1) as client:
        assert codes(client) == [200, 429]
    with make_client(rate_limit_per_minute=1, trust_proxy=True) as client:
        assert codes(client) == [200, 200]


@pytest.mark.parametrize("question", ["", "  a ", "x" * 301])
def test_invalid_questions_are_rejected(make_client, question):
    with make_client() as client:
        assert ask(client, question).status_code == 422


def test_pages_and_missing_results(make_client):
    with make_client() as client:
        for path in ("/", "/search", "/evals"):
            response = client.get(path)
            assert response.status_code == 200
            assert "default-src 'self'" in response.headers["content-security-policy"]
        assert client.get("/api/evals").json() == {
            "retrieval": None,
            "answers": None,
            "agent": None,
        }


def test_question_is_not_logged(make_client, caplog):
    caplog.set_level("INFO", logger="rag")
    with make_client() as client:
        ask(client, "crumb tray for jane@example.com")
    assert caplog.records and "jane" not in caplog.text


def test_citation_groups():
    assert check_citations("Yes [1, 7] and [2][1].", 3) == ("Yes [1] and [2][1].", [1, 2])


def test_limiter_window_and_memory_cap():
    limiter = RateLimiter(limit=1, window=60, max_visitors=2)
    assert limiter.retry_after("a", now=0) is None
    assert limiter.retry_after("a", now=20) == 40
    assert limiter.retry_after("a", now=60) is None
    for visitor in "bcd":
        limiter.retry_after(visitor, now=61)
    assert len(limiter.hits) == 2


def test_budget_resets_on_a_new_day():
    budget = DailyBudget(1)
    assert [budget.take(), budget.take()] == [True, False]
    budget.day = "2000-01-01"
    assert budget.take()


def chat_client(handler):
    client = ChatClient("https://llm.test/v1", "secret", "model-x", 5, 100)
    client.http = httpx.Client(
        base_url="https://llm.test/v1/", transport=httpx.MockTransport(handler)
    )
    return client


def test_chat_client_request_and_reply():
    def handler(request):
        assert str(request.url) == "https://llm.test/v1/chat/completions"
        assert json.loads(request.content)["model"] == "model-x"
        return httpx.Response(200, json={"choices": [{"message": {"content": " Hi "}}]})

    assert chat_client(handler).complete("s", "u") == "Hi"


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(401),
        httpx.Response(200, text="not json"),
        httpx.Response(200, json={"choices": []}),
        httpx.Response(200, json={"choices": [{"message": {"content": None}}]}),
    ],
)
def test_chat_client_errors_do_not_leak_the_key(response):
    with pytest.raises(LLMError) as caught:
        chat_client(lambda request: response).complete("s", "u")
    assert "secret" not in str(caught.value)


def test_chat_client_waits_only_when_allowed(monkeypatch):
    pauses = []
    monkeypatch.setattr("app.answer.time.sleep", pauses.append)
    busy = httpx.Response(429, headers={"Retry-After": "3"})
    done = httpx.Response(200, json={"choices": [{"message": {"content": "Hi"}}]})

    replies = iter([busy, done])
    patient = chat_client(lambda request: next(replies))
    patient.max_wait = 10
    assert patient.complete("s", "u") == "Hi"
    assert pauses == [3]

    with pytest.raises(LLMError, match="429"):
        chat_client(lambda request: busy).complete("s", "u")
    assert pauses == [3]
