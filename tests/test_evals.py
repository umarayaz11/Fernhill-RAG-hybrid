import pytest

from app.answer import Answer
from app.chunking import load_chunks
from app.config import ROOT
from evals.common import Question, load_questions, ndcg_at, recall_at, reciprocal_rank
from evals.run_answers import contains_facts, parse_verdict, score, summarise


def test_ranking_metrics():
    ranked, relevant = ["x", "a", "y", "b"], ("a", "b")
    assert recall_at(ranked, relevant, 3) == 0.5
    assert recall_at(ranked, relevant, 5) == 1.0
    assert reciprocal_rank(ranked, relevant) == 0.5
    assert reciprocal_rank(["x"], relevant) == 0
    assert ndcg_at(["a", "b"], relevant, 5) == pytest.approx(1)


def test_every_label_points_to_a_real_section():
    sections = {c.section_id for c in load_chunks(ROOT / "data" / "docs")}
    dev, test = load_questions("dev", sections), load_questions("test", sections)
    questions = [q.question.lower() for q in dev + test]
    assert len(questions) == len(set(questions)), "a question appears in both sets"
    with pytest.raises(ValueError, match="do not exist"):
        load_questions("test", {"nothing"})


@pytest.mark.parametrize(
    ("text", "facts", "expected"),
    [
        ("It costs $9.", ("$9",), True),
        ("It costs $90.", ("$9",), False),
        ("It takes 145 days.", ("45 days",), False),
        ("Please note this.", ("no",), False),
        ("No, we cannot.", ("no|not accept",), True),
        ("Within 45-day window", ("45 days|45-day",), True),
        ("Only one of two facts", ("one", "seven"), False),
    ],
)
def test_fact_matching(text, facts, expected):
    assert contains_facts(text, facts) is expected


def test_verdict_parsing():
    good = '```json\n{"unsupported_claims": [], "relevant": true, "reason": "ok"}\n```'
    assert parse_verdict(good)["truthful"] is True
    assert parse_verdict('{"unsupported_claims": ["x"], "relevant": true}')["truthful"] is False
    for bad in ("no json", '{"unsupported_claims": "none", "relevant": "yes"}'):
        with pytest.raises(ValueError):
            parse_verdict(bad)


def test_refusing_an_answerable_question_counts_as_wrong():
    q = Question("q", "code", "?", ("a",), ("$9",))
    u = Question("u", "unanswerable", "?", (), ())
    verdict = {"truthful": True, "relevant": True}
    summary = summarise(
        [
            score(q, Answer("It is $9 [1].", [1], False), verdict),
            score(q, Answer("no", [], True), None),
            score(u, Answer("no", [], True), None),
        ]
    )
    assert summary["accuracy"]["score"] == 0.5
    assert summary["truthfulness"] == {"score": 1.0, "of": 1, "interval": (1.0, 1.0)}
    assert summary["refusals"]["score"] == 1.0
