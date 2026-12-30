"""Score every version of the search pipeline. Needs no API key.

python -m evals.run_retrieval                 test set, saves results and updates README.md
python -m evals.run_retrieval --split dev     development set, prints only
python -m evals.run_retrieval --check         test set, fails if scores drop (used in CI)
"""

import argparse
import sys
import time
from collections import defaultdict
from datetime import date

from app.config import get_settings
from app.main import build_retriever, is_covered
from evals.common import (
    bootstrap_interval,
    load_questions,
    mean,
    ndcg_at,
    percentile,
    recall_at,
    reciprocal_rank,
    save,
    update_readme,
)

FINAL = "Hybrid + reranker"

# CI fails below these. Set a little under the current scores.
MINIMUM = {"recall@5": 0.90, "mrr": 0.83}


def pipelines(r, depth: int) -> dict:
    def embeddings(q):
        return [i for i, _ in r.embedding_search(q)]

    def hybrid(q):
        return r.fuse(r.keyword_search(q), embeddings(q))

    def reranked(ids, q):
        return [i for i, _ in r.rerank(q, ids)]

    return {
        "BM25 only": r.keyword_search,
        "Embeddings only": embeddings,
        "Hybrid (RRF)": hybrid,
        "Embeddings + reranker": lambda q: reranked(embeddings(q)[:depth], q),
        FINAL: lambda q: reranked(hybrid(q)[:depth], q),
    }


def evaluate(search, retriever, questions) -> dict:
    rows, latencies = [], []
    for q in questions:
        start = time.perf_counter()
        found = search(q.question)
        latencies.append((time.perf_counter() - start) * 1000)
        ranked = list(dict.fromkeys(retriever.chunks[i].section_id for i in found))
        rows.append(
            {
                "id": q.id,
                "type": q.type,
                "question": q.question,
                "expected": list(q.sources),
                "top_5": ranked[:5],
                "recall@1": recall_at(ranked, q.sources, 1),
                "recall@3": recall_at(ranked, q.sources, 3),
                "recall@5": recall_at(ranked, q.sources, 5),
                "mrr": reciprocal_rank(ranked, q.sources),
                "ndcg@5": ndcg_at(ranked, q.sources, 5),
            }
        )
    metrics = ("recall@1", "recall@3", "recall@5", "mrr", "ndcg@5")
    by_type = defaultdict(list)
    for row in rows:
        by_type[row["type"]].append(row["mrr"])
    return {
        **{m: round(mean([row[m] for row in rows]), 4) for m in metrics},
        "mrr_interval": [round(x, 4) for x in bootstrap_interval([r["mrr"] for r in rows])],
        "mrr_by_type": {k: round(mean(v), 4) for k, v in by_type.items()},
        "latency_p50_ms": round(percentile(latencies, 0.5), 1),
        "latency_p95_ms": round(percentile(latencies, 0.95), 1),
        "rows": rows,
    }


def refusal_scores(retriever, questions, settings) -> dict:
    """How well the two scores separate answerable from unanswerable questions."""
    kept = refused = 0
    answerable = [q for q in questions if q.sources]
    unanswerable = [q for q in questions if not q.sources]
    detail = []
    for q in questions:
        found = retriever.retrieve(q.question)
        covered = is_covered(found, settings)
        detail.append(
            {
                "id": q.id,
                "answerable": bool(q.sources),
                "best_score": found.best_score,
                "best_similarity": found.best_similarity,
                "covered": covered,
            }
        )
        if q.sources:
            kept += covered
        else:
            refused += not covered
    return {
        "answerable_kept": [kept, len(answerable)],
        "unanswerable_refused": [refused, len(unanswerable)],
        "detail": detail,
    }


def to_markdown(results: dict) -> str:
    lines = [
        "| Pipeline | Recall@1 | Recall@3 | Recall@5 | MRR (95% interval) | p50 latency |",
        "|---|---|---|---|---|---|",
    ]
    for name, s in results["pipelines"].items():
        low, high = s["mrr_interval"]
        ms = s["latency_p50_ms"]
        latency = "under 1 ms" if ms < 1 else f"{ms:.0f} ms"
        lines.append(
            f"| {name} | {s['recall@1']:.3f} | {s['recall@3']:.3f} | {s['recall@5']:.3f} "
            f"| {s['mrr']:.3f} ({low:.2f} to {high:.2f}) | {latency} |"
        )
    types = list(next(iter(results["pipelines"].values()))["mrr_by_type"])
    lines += [
        "",
        "MRR by question type:",
        "",
        f"| Pipeline | {' | '.join(types)} |",
        "|---" * (len(types) + 1) + "|",
    ]
    for name, s in results["pipelines"].items():
        lines.append(f"| {name} | {' | '.join(f'{s["mrr_by_type"][t]:.3f}' for t in types)} |")
    kept, refused = (results["refusal"][k] for k in ("answerable_kept", "unanswerable_refused"))
    lines += [
        "",
        f"Score check alone: kept {kept[0]} of {kept[1]} answerable questions and refused "
        f"{refused[0]} of {refused[1]} unanswerable ones before calling the language model.",
        "",
        f"{results['answerable']} answerable test questions, {results['chunks']} chunks, "
        f"run on {results['date']}.",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    settings = get_settings()
    retriever = build_retriever(settings)
    retriever.retrieve("warm up")
    questions = load_questions(args.split, {c.section_id for c in retriever.chunks.values()})
    answerable = [q for q in questions if q.sources]

    results = {
        "split": args.split,
        "date": date.today().isoformat(),
        "answerable": len(answerable),
        "chunks": len(retriever.chunks),
        "settings": {
            k: getattr(settings, k)
            for k in (
                "candidates",
                "rrf_k",
                "rerank_depth",
                "top_k",
                "min_rerank_score",
                "min_similarity",
            )
        },
        "pipelines": {
            name: evaluate(search, retriever, answerable)
            for name, search in pipelines(retriever, settings.rerank_depth).items()
        },
        "refusal": refusal_scores(retriever, questions, settings),
    }
    table = to_markdown(results)
    print(table)

    if args.check:
        final = results["pipelines"][FINAL]
        failed = {m: final[m] for m, low in MINIMUM.items() if final[m] < low}
        if failed:
            sys.exit(f"\nScores fell below the minimum {MINIMUM}: {failed}")
        print(f"\nPassed the minimum scores {MINIMUM}")
    elif args.split == "test":
        print(f"\nSaved {save('retrieval', results)}")
        update_readme("retrieval", table)


if __name__ == "__main__":
    main()
