"""Unrecoverable-fault switch in D24FaultLoop (2026-11-25). CPU only: the parent tool-processing step is faked."""
import asyncio
from types import SimpleNamespace

import pytest
from verl.experimental.agent_loop.tool_agent_loop import AgentState, ToolAgentLoop

from agentenv_tools.d24_fault_loop import _SESSION, D24FaultLoop


def make_loop(unrecoverable):
    loop = object.__new__(D24FaultLoop)          # skip the heavy ToolAgentLoop constructor
    loop.tools = {"run_python": SimpleNamespace(unrecoverable=unrecoverable)}
    return loop


def run_turn(monkeypatch, loop, statuses, training=True, parent_state=AgentState.GENERATING, earlier=()):
    async def fake_parent(self, agent_data):
        agent_data.extra_fields.setdefault("agentenv_tool_calls", []).extend({"status": s} for s in statuses)
        return parent_state

    monkeypatch.setattr(ToolAgentLoop, "_handle_processing_tools_state", fake_parent)
    agent_data = SimpleNamespace(extra_fields={"agentenv_tool_calls": [{"status": s} for s in earlier]})
    token = _SESSION.set({"step": 1} if training else None)
    try:
        return asyncio.run(loop._handle_processing_tools_state(agent_data))
    finally:
        _SESSION.reset(token)


@pytest.mark.parametrize("status", ["infra_error", "backpressure"])
def test_unrecoverable_stops_on_infra(monkeypatch, status):
    assert run_turn(monkeypatch, make_loop(True), [status]) is AgentState.TERMINATED


@pytest.mark.parametrize("status", ["ok", "code_error", "timeout", "oom", "bad_args"])
def test_unrecoverable_continues_on_model_side_status(monkeypatch, status):
    assert run_turn(monkeypatch, make_loop(True), [status]) is AgentState.GENERATING


def test_default_off_keeps_r1_behaviour(monkeypatch):
    assert run_turn(monkeypatch, make_loop(False), ["infra_error"]) is AgentState.GENERATING


def test_validation_sessions_are_not_aborted(monkeypatch):
    assert run_turn(monkeypatch, make_loop(True), ["infra_error"], training=False) is AgentState.GENERATING


def test_only_this_turns_calls_count(monkeypatch):
    # an infra_error from an earlier turn must not abort a later clean turn (cannot happen when on, but guard it)
    assert run_turn(monkeypatch, make_loop(True), ["ok"], earlier=["infra_error"]) is AgentState.GENERATING


def test_parent_termination_is_kept(monkeypatch):
    assert run_turn(monkeypatch, make_loop(True), ["ok"], parent_state=AgentState.TERMINATED) is AgentState.TERMINATED
