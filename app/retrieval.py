"""The retrieval pipeline: BM25 + embeddings, merged with RRF, then reranked."""

import time
from dataclasses import dataclass, field

from app.bm25 import BM25
from app.chunking import Chunk
from app.fusion import reciprocal_rank_fusion
from app.models import Embedder, Reranker
from app.store import Store


@dataclass
class Result:
    chunk: Chunk
    rrf_rank: int
    bm25_rank: int | None = None
    embedding_rank: int | None = None
    rerank_rank: int | None = None
    rerank_score: float | None = None


@dataclass
class Retrieval:
    results: list[Result]  # every reranked section, best first
    selected: list[Result]  # the few that go to the language model
    best_similarity: float
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def best_score(self) -> float:
        return max(
            (r.rerank_score for r in self.results if r.rerank_score is not None), default=-99
        )


class Retriever:
    def __init__(
        self,
        store: Store,
        embedder: Embedder,
        reranker: Reranker,
        candidates: int = 30,
        rrf_k: int = 60,
        rerank_depth: int = 20,
        top_k: int = 5,
    ):
        self.store, self.embedder, self.reranker = store, embedder, reranker
        self.candidates, self.rrf_k, self.rerank_depth = candidates, rrf_k, rerank_depth
        self.top_k = top_k
        self.chunks = {chunk.id: chunk for chunk in store.load()}
        self.bm25 = BM25({chunk.id: chunk.search_text for chunk in self.chunks.values()})

    def keyword_search(self, query: str) -> list[str]:
        return [i for i, _ in self.bm25.search(query, self.candidates)]

    def embedding_search(self, query: str) -> list[tuple[str, float]]:
        found = self.store.search(self.embedder.embed_query(query), self.candidates)
        # The database may hold a chunk added after this process started.
        return [(i, score) for i, score in found if i in self.chunks]

    def fuse(self, *rankings: list[str]) -> list[str]:
        return [i for i, _ in reciprocal_rank_fusion(rankings, self.rrf_k)]

    def rerank(self, query: str, ids: list[str]) -> list[tuple[str, float]]:
        scores = self.reranker.score(query, [self.chunks[i].search_text for i in ids])
        return sorted(zip(ids, scores, strict=True), key=lambda item: -item[1])

    def retrieve(self, query: str) -> Retrieval:
        timings: dict[str, float] = {}

        def timed(name, function, *args):
            start = time.perf_counter()
            value = function(*args)
            timings[name] = round((time.perf_counter() - start) * 1000, 1)
            return value

        keyword = timed("bm25", self.keyword_search, query)
        neighbours = timed("embeddings", self.embedding_search, query)
        semantic = [i for i, _ in neighbours]
        fused = timed("fusion", self.fuse, keyword, semantic)[: self.rerank_depth]
        reranked = timed("rerank", self.rerank, query, fused)

        def position(ranking: list[str], item: str) -> int | None:
            return ranking.index(item) + 1 if item in ranking else None

        results = [
            Result(
                chunk=self.chunks[i],
                rrf_rank=fused.index(i) + 1,
                bm25_rank=position(keyword, i),
                embedding_rank=position(semantic, i),
                rerank_rank=rank,
                rerank_score=round(score, 3),
            )
            for rank, (i, score) in enumerate(reranked, start=1)
        ]
        return Retrieval(
            results=results,
            selected=results[: self.top_k],
            best_similarity=round(neighbours[0][1], 3) if neighbours else 0.0,
            timings_ms=timings,
        )
