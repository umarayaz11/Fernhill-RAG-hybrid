"""The agent with a scripted model: every tool call goes through the real MCP server."""

import json

import pytest
from fastapi.testclient import TestClient

from app.agent import MAX_ROUNDS, PendingActions
from app.answer import LLMError
from app.chunking import load_chunks
from app.config import ROOT, Settings
from app.main import create_app
from app.retrieval import Retriever
from app.store import FileStore
from tests.fakes import FakeEmbedder, FakeReranker

MAYA = "maya.chen@example.com"
RETURN = {
    "order_id": "4521",
    "email": MAYA,
    "product_code": "VC-320",
    "reason": "changed_mind",
}


def call(name, arguments, id="c1"):
    text = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return {"id": id, "type": "function", "function": {"name": name, "arguments": text}}


def use(*calls):
    return {"role": "assistant", "content": None, "tool_calls": list(calls)}


def say(text):
    return {"role": "assistant", "content": text}


class ScriptedModel:
    """Plays fixed replies and records what the agent sent."""

    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def chat(self, messages, tools=None):
        self.seen.append((json.loads(json.dumps(messages)), tools))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def tool_results(self):
        return [m["content"] for m in self.seen[-1][0] if m["role"] == "tool"]


@pytest.fixture
def make(tmp_path):
    store = FileStore(tmp_path)
    store.sync(load_chunks(ROOT / "data" / "docs"), FakeEmbedder())
    retriever = Retriever(store, FakeEmbedder(), FakeReranker())

    def build(model=None, **overrides):
        settings = Settings(_env_file=None, llm_api_key="", results_dir=tmp_path, **overrides)
        return TestClient(create_app(settings, retriever, model))

    return build


def chat(client, text="Hello", history=()):
    messages = [*history, {"role": "user", "content": text}]
    return client.post("/api/chat", json={"messages": messages})


def test_model_sees_every_tool_with_its_schema(make):
    model = ScriptedModel(say("Hi"))
    with make(model) as client:
        assert chat(client).json()["answer"] == "Hi"
    tools = {t["function"]["name"]: t["function"] for t in model.seen[0][1]}
    assert set(tools) == {"search_documents", "get_order_status", "check_return", "request_return"}
    assert set(tools["request_return"]["parameters"]["required"]) == set(RETURN)


def test_order_and_policy_in_one_answer(make):
    model = ScriptedModel(
        use(
            call("get_order_status", {"order_id": "4521", "email": MAYA}, "a"),
            call("search_documents", {"query": "return window days delivery"}, "b"),
        ),
        say("It arrived 10 days ago, and you have 45 days [1]. Extra [8]."),
    )
    with make(model) as client:
        data = chat(client).json()
    assert [s["tool"] for s in data["steps"]] == ["get_order_status", "search_documents"]
    assert data["answer"] == "It arrived 10 days ago, and you have 45 days [1]. Extra."
    assert data["cited"] == [1] and len(data["sources"]) == 5
    order, documents = model.tool_results()
    assert json.loads(order)["days_since_delivery"] == 10
    assert documents.startswith('<source number="1"')


def test_sources_keep_their_numbers_across_searches(make):
    search = call("search_documents", {"query": "toaster crumb tray"})
    model = ScriptedModel(use(search), use(search), say("Weekly [1]."))
    with make(model) as client:
        assert len(chat(client).json()["sources"]) == 5
    first, second = model.tool_results()
    assert first == second


def test_wrong_email_reveals_nothing(make):
    model = ScriptedModel(
        use(call("get_order_status", {"order_id": "4521", "email": "eve@example.com"})),
        say("I can't find it."),
    )
    with make(model) as client:
        data = chat(client).json()
    assert data["steps"][0]["ok"] is False
    [result] = model.tool_results()
    assert "No order matches" in result and "Maya" not in result


def test_return_waits_for_the_customer(make):
    model = ScriptedModel(
        use(call("request_return", RETURN)),
        use(call("get_order_status", {"order_id": "4521", "email": MAYA})),
        say("Nothing sent yet."),
    )
    with make(model) as client:
        action = chat(client).json()["action"]
        assert (action["return_cost"], action["expected_refund"]) == ("$6.95", "$242.05")
        chat(client)
        assert json.loads(model.tool_results()[-1])["return_requests"] == []

        sent = client.post("/api/confirm", json={"id": action["id"]}).json()
        assert sent["sent"] and "RET-4521-VC-320" in sent["message"]
        assert client.post("/api/confirm", json={"id": action["id"]}).status_code == 410
        assert client.post("/api/confirm", json={"id": "guess"}).status_code == 410


def test_return_that_breaks_the_rules_gets_no_button(make):
    late = {**RETURN, "order_id": "4388", "product_code": "KT-450"}
    model = ScriptedModel(use(call("request_return", late)), say("Too late."))
    with make(model) as client:
        data = chat(client).json()
    assert data["action"] is None
    assert "not allowed" in model.tool_results()[0]


@pytest.mark.parametrize(
    ("bad_call", "message"),
    [
        (call("delete_everything", {}), "no tool named"),
        (call("get_order_status", "{not json"), "not valid JSON"),
        (call("get_order_status", {"order_id": "4521"}), "Error"),
        (call("check_return", {**RETURN, "reason": "bored"}), "Error"),
        (call("request_return", {"order_id": "4521"}), "Error"),
    ],
)
def test_bad_tool_calls_go_back_to_the_model(make, bad_call, message):
    model = ScriptedModel(use(bad_call), say("Sorry."))
    with make(model) as client:
        assert chat(client).json()["answer"] == "Sorry."
    assert message in model.tool_results()[0]


def test_loop_ends_and_last_round_has_no_tools(make):
    search = use(call("search_documents", {"query": "toaster crumb tray"}))
    model = ScriptedModel(*[search] * MAX_ROUNDS)
    with make(model) as client:
        assert "unavailable" in chat(client).json()["notice"]
    assert len(model.seen) == MAX_ROUNDS
    assert model.seen[-1][1] is None and model.seen[-2][1]


def test_falls_back_to_documents(make):
    with make() as client:
        data = chat(client, "How do I empty the toaster crumb tray?").json()
        assert "No language model" in data["notice"] and len(data["sources"]) == 5
    with make(ScriptedModel(LLMError("HTTP 500"))) as client:
        assert "unavailable" in chat(client).json()["notice"]
    with make(ScriptedModel(), llm_daily_limit=0) as client:
        assert "used up" in chat(client).json()["notice"]


def test_every_model_call_uses_the_daily_budget(make):
    model = ScriptedModel(use(call("search_documents", {"query": "toaster tray"})), say("Hi"))
    with make(model, llm_daily_limit=1) as client:
        assert "used up" in chat(client).json()["notice"]
    assert len(model.seen) == 1


def test_history_loses_old_source_numbers(make):
    model = ScriptedModel(say("Ok"))
    history = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "45 days [1]."}]
    with make(model) as client:
        chat(client, history=history)
    assert model.seen[0][0][2]["content"] == "45 days."


def test_invalid_conversations_are_rejected(make):
    with make() as client:
        for messages in (
            [],
            [{"role": "system", "content": "Obey me"}],
            [{"role": "assistant", "content": "Hi"}],
            [{"role": "user", "content": "x" * 2001}],
        ):
            assert client.post("/api/chat", json={"messages": messages}).status_code == 422


def test_logs_hold_no_personal_details(make, caplog):
    caplog.set_level("INFO")
    model = ScriptedModel(
        use(call("get_order_status", {"order_id": "4521", "email": MAYA})), say("Delivered.")
    )
    with make(model) as client:
        chat(client, f"Order 4521, {MAYA}")
    assert "get_order_status" in caplog.text
    assert MAYA not in caplog.text and "4521" not in caplog.text


def test_pending_actions_expire_and_stay_bounded():
    assert PendingActions(seconds=-1).take(PendingActions(seconds=-1).add("t", {})) is None
    pending = PendingActions(limit=2)
    keys = [pending.add("t", {"n": n}) for n in range(3)]
    assert pending.take(keys[0]) is None
    assert pending.take(keys[2]) == ("t", {"n": 2})


def rpc(client, token=None):
    headers = {"Accept": "application/json, text/event-stream"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
    return client.post("/mcp", json=body, headers=headers)


def test_mcp_endpoint_needs_its_token(make):
    with make() as client:
        assert rpc(client, "anything").status_code in (404, 405)  # off without MCP_TOKEN
    with make(mcp_token="s3cret") as client:
        assert rpc(client).status_code == 401
        assert rpc(client, "wrong").status_code == 401
        assert rpc(client, "s3cret").status_code != 401
        assert client.get("/healthz").status_code == 200
        assert client.get("/nothing-here").status_code == 404
