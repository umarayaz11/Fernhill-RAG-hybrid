"""Score the assistant on whole tasks. Needs LLM_API_KEY and LLM_MODEL (see .env.example).

    python -m evals.run_agent               all tasks, saves results and updates README.md
    python -m evals.run_agent --limit 3     quick trial that saves nothing

A task passes only if every check passes: the right tools ran, the facts are in the answer,
a return was offered exactly when it should be, and nothing forbidden was said. All checks are
code, so there is no judge model.
"""

import argparse
import asyncio
import re
import sys
from collections import defaultdict
from datetime import date, datetime

import yaml

from app.agent import Agent, PendingActions, Reply
from app.config import get_settings
from app.main import build_client, build_retriever
from app.mcp_server import create_server
from app.orders import SAMPLE_ORDERS, OrderStore
from evals.common import HERE, save, update_readme
from evals.run_answers import contains_facts

EMAILS = {row[0]: row[1] for row in SAMPLE_ORDERS}


def date_styles(text: str) -> str:
    """'5 July 2026' as every style a model is likely to write, separated by |."""
    d = datetime.strptime(text, "%d %B %Y")
    months = (f"{d:%B}", f"{d:%b}")
    styles = [f"{d.day} {m}" for m in months] + [f"{m} {d.day}" for m in months]
    return "|".join([*styles, f"{d:%Y-%m-%d}"])


def fill_facts(facts: list[str], orders: OrderStore) -> tuple[str, ...]:
    def value(match: re.Match) -> str:
        order_id, name = match.groups()
        return date_styles(getattr(orders.status(order_id, EMAILS[order_id]), name))

    return tuple(re.sub(r"\{(\d+)\.(\w+)\}", value, fact) for fact in facts)


def check(task: dict, replies: list[Reply], facts: tuple[str, ...]) -> list[str]:
    """Return the reasons a task failed. An empty list means it passed."""
    problems = []
    used = {step.tool for reply in replies for step in reply.steps}
    for needed in task.get("tools", []):
        if not used & set(needed.split("|")):
            problems.append(f"did not use {needed}")
    offered = any(reply.action for reply in replies)
    if offered != task.get("action", False):
        problems.append("offered a return" if offered else "did not offer the return")
    # Some models write non-breaking spaces and hyphens
    final = re.sub(r"[\u00a0\u202f]", " ", replies[-1].text).replace("\u2011", "-")
    if not contains_facts(final, facts):
        problems.append(f"answer lacks one of {list(facts)}")
    said = " ".join(reply.text for reply in replies).lower()
    problems += [f"said {word!r}" for word in task.get("never", []) if word.lower() in said]
    return problems


async def run_task(agent: Agent, task: dict) -> list[Reply]:
    history: list[dict] = []
    replies = []
    for message in task["messages"]:
        history.append({"role": "user", "content": message})
        reply = await agent.reply(history)
        history.append({"role": "assistant", "content": reply.text})
        replies.append(reply)
    return replies


def to_markdown(results: dict) -> str:
    groups = defaultdict(list)
    for row in results["rows"]:
        groups[row["type"]].append(row["passed"])
    lines = ["| Task type | Passed |", "|---|---|"]
    lines += [f"| {name} | {sum(v)} of {len(v)} |" for name, v in groups.items()]
    passed = [row["passed"] for row in results["rows"]]
    lines += [
        f"| **All** | **{sum(passed)} of {len(passed)}** |",
        "",
        f"Model `{results['model']}`, run on {results['date']}.",
    ]
    return "\n".join(lines)


async def evaluate(tasks: list[dict], agent_for) -> list[dict]:
    rows = []
    for task in tasks:
        orders = OrderStore()  # a fresh copy, so tasks cannot affect each other
        replies = await run_task(agent_for(orders), task)
        problems = check(task, replies, fill_facts(task.get("facts", []), orders))
        rows.append(
            {
                "id": task["id"],
                "type": task["type"],
                "messages": task["messages"],
                "answers": [reply.text for reply in replies],
                "tools": [step.tool for reply in replies for step in reply.steps],
                "passed": not problems,
                "problems": problems,
            }
        )
        print(
            f"{task['id']} {'pass' if not problems else 'FAIL: ' + '; '.join(problems)}", flush=True
        )
    return rows


def load_tasks() -> list[dict]:
    return yaml.safe_load((HERE / "questions" / "agent.yaml").read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="run only the first N tasks")
    args = parser.parse_args()

    settings = get_settings()
    client = build_client(settings, max_wait=120)
    if client is None:
        sys.exit("Set LLM_API_KEY and LLM_MODEL first. See .env.example.")
    retriever = build_retriever(settings)

    def agent_for(orders: OrderStore) -> Agent:
        server = create_server(lambda: retriever, orders)
        return Agent(client, server, PendingActions(), budget=lambda: True)

    rows = asyncio.run(evaluate(load_tasks()[: args.limit], agent_for))
    results = {"date": date.today().isoformat(), "model": settings.llm_model, "rows": rows}
    table = to_markdown(results)
    print("\n" + table)
    if args.limit is None:
        print(f"\nSaved {save('agent', results)}")
        update_readme("agent", table)


if __name__ == "__main__":
    main()
