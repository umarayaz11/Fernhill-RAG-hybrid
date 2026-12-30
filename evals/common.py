"""Shared by both eval scripts: questions, metrics and saved results."""

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import yaml

HERE = Path(__file__).parent
RESULTS = HERE / "results"


@dataclass(frozen=True)
class Question:
    id: str
    type: str
    question: str
    sources: tuple[str, ...]
    facts: tuple[str, ...]


def load_questions(split: str, known_sections: set[str]) -> list[Question]:
    raw = yaml.safe_load((HERE / "questions" / f"{split}.yaml").read_text(encoding="utf-8"))
    questions = [
        Question(q["id"], q["type"], q["question"], tuple(q["sources"]), tuple(q["facts"]))
        for q in raw
    ]
    for q in questions:
        missing = set(q.sources) - known_sections
        if missing:
            raise ValueError(f"{q.id} points to sections that do not exist: {missing}")
        if (q.type == "unanswerable") != (not q.sources):
            raise ValueError(f"{q.id}: only unanswerable questions may have no sources")
    return questions


def recall_at(ranked: list[str], relevant: tuple[str, ...], k: int) -> float:
    """Share of the needed sections found in the first k results."""
    return len(set(ranked[:k]) & set(relevant)) / len(relevant)


def reciprocal_rank(ranked: list[str], relevant: tuple[str, ...]) -> float:
    return next((1 / n for n, item in enumerate(ranked, 1) if item in relevant), 0.0)


def ndcg_at(ranked: list[str], relevant: tuple[str, ...], k: int) -> float:
    gain = sum(1 / math.log2(n + 1) for n, item in enumerate(ranked[:k], 1) if item in relevant)
    ideal = sum(1 / math.log2(n + 1) for n in range(1, min(len(relevant), k) + 1))
    return gain / ideal


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def percentile(values: list[float], share: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(share * len(ordered)) - 1)]


def bootstrap_interval(values: list[float], rounds: int = 5000) -> tuple[float, float]:
    """95% interval for the mean. Shows how far a small test set can be trusted."""
    rng = random.Random(0)
    means = sorted(mean(rng.choices(values, k=len(values))) for _ in range(rounds))
    return means[int(0.025 * rounds)], means[int(0.975 * rounds) - 1]


def save(name: str, data: dict) -> Path:
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def update_readme(marker: str, content: str) -> None:
    path = HERE.parent / "README.md"
    if not path.exists():
        return
    text = path.read_text(encoding="utf-8")
    start, end = f"<!-- {marker}:start -->", f"<!-- {marker}:end -->"
    before, _, rest = text.partition(start)
    _, _, after = rest.partition(end)
    if not after:
        raise ValueError(f"README.md has no {marker} markers")
    path.write_text(f"{before}{start}\n{content}\n{end}{after}", encoding="utf-8")
