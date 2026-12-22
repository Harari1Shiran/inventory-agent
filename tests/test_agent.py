"""Agent loop tests with a fake model: no network, no API key, no requests spent."""
import json
from types import SimpleNamespace

import pytest

from agent import agent as agent_module
from agent import config


def _tool_call(name, args, call_id="call_1"):
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=json.dumps(args)))


def _reply(content=None, tool_calls=None):
    msg = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


class FakeClient:
    """Returns the scripted replies in order and records what the agent sent."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.sent = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.sent.append(kwargs)
        return self.replies.pop(0)


@pytest.fixture
def fake(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")

    def install(replies):
        client = FakeClient(replies)
        monkeypatch.setattr(agent_module, "OpenAI", lambda **kw: client)
        return client
    return install


def test_runs_tool_then_answers(fake):
    client = fake([_reply(tool_calls=[_tool_call("inventory_policy", {"sku": "SKU-017"})]),
                   _reply(content="נקודת ההזמנה היא 335")])
    r = agent_module.run_agent([], "מה נקודת ההזמנה של SKU-017?", "groq", "m")
    assert r["answer"] == "נקודת ההזמנה היא 335"
    assert r["requests"] == 2
    assert r["steps"][0]["tool"] == "inventory_policy"
    assert r["steps"][0]["result"]["reorder_point"] == 335
    assert r["pending_action"] is None and not r["error"]
    # the tool result went back to the model in the second request
    tool_msgs = [m for m in client.sent[1]["messages"] if m["role"] == "tool"]
    assert json.loads(tool_msgs[0]["content"])["sku"] == "SKU-017"


def test_write_tool_waits_for_approval(fake):
    fake([_reply(tool_calls=[_tool_call("draft_purchase_request", {"sku": "SKU-008", "qty": 154, "reason": "x"})])])
    r = agent_module.run_agent([], "צור טיוטה", "groq", "m")
    assert r["pending_action"] == {"tool": "draft_purchase_request",
                                   "calls": [{"sku": "SKU-008", "qty": 154, "reason": "x"}]}
    assert r["steps"] == []  # nothing was written
    assert r["requests"] == 1


def test_execute_pending_rejects_other_tools():
    assert "error" in agent_module.execute_pending({"tool": "get_stock", "calls": [{}]})[0]


def test_stops_after_max_steps(fake):
    loop = [_reply(tool_calls=[_tool_call("get_stock", {"sku": "SKU-001"})]) for _ in range(config.MAX_STEPS)]
    fake(loop)
    r = agent_module.run_agent([], "שאלה", "groq", "m")
    assert r["requests"] == config.MAX_STEPS and r["error"] and r["error_kind"] == "max_steps"


def test_missing_key_is_a_message(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    r = agent_module.run_agent([], "שאלה", "groq", "m")
    assert r["error"] and r["error_kind"] == "config" and "GROQ_API_KEY" in r["answer"] and r["requests"] == 0


def test_history_is_kept_for_next_turn(fake):
    fake([_reply(content="תשובה")])
    r = agent_module.run_agent([{"role": "user", "content": "קודם"}, {"role": "assistant", "content": "כן"}],
                               "עכשיו", "groq", "m")
    assert [m["role"] for m in r["history"]] == ["user", "assistant", "user", "assistant"]
