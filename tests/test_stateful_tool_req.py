"""requirement_of: the dataset's isolation requirement reaches every Call of a trajectory."""
import sys
import types
import unittest
from types import SimpleNamespace

if "verl" not in sys.modules:  # the tool imports verl base classes; stub them where verl is absent
    base = types.ModuleType("verl.tools.base_tool")
    base.BaseTool = type("BaseTool", (), {"__init__": lambda self, config, tool_schema: None})
    schemas = types.ModuleType("verl.tools.schemas")
    schemas.ToolResponse = lambda text=None, **kw: SimpleNamespace(text=text)
    for name, mod in {"verl": types.ModuleType("verl"), "verl.tools": types.ModuleType("verl.tools"),
                      "verl.tools.base_tool": base, "verl.tools.schemas": schemas}.items():
        sys.modules.setdefault(name, mod)

import asyncio  # noqa: E402

from agentenv_tools.stateful_code_tool import TRAJECTORY, StatefulCodeTool, Trajectory, requirement_of  # noqa: E402


def data(req=None):
    kwargs = {} if req is None else {"run_python": {"create_kwargs": {"requirement": req}}}
    return SimpleNamespace(tools_kwargs=kwargs)


class RequirementOf(unittest.TestCase):
    def test_missing_is_default_pool(self):
        self.assertEqual(requirement_of(data()), "")
        self.assertEqual(requirement_of(SimpleNamespace()), "")

    def test_tiers_round_trip(self):
        for req in ("gvisor", "microvm+lim", "gvisor+net"):
            self.assertEqual(requirement_of(data(req)), req)
        self.assertEqual(requirement_of(data("runc")), "")

    def test_typo_raises(self):
        with self.assertRaises(ValueError):
            requirement_of(data("gvisr"))
        with self.assertRaises(ValueError):
            requirement_of(data("gvisor+fast"))


class FakeClient:
    def __init__(self):
        self.calls = []

    async def submit(self, call):
        self.calls.append(call)
        return {"status": "ok", "stdout": "x"}


class FakeSessions:
    def __init__(self):
        self.closed = []

    async def transition(self, traj_id, event):
        self.closed.append((traj_id, event))


def tool(fresh, slots=None):
    t = StatefulCodeTool.__new__(StatefulCodeTool)
    t.client, t.sessions, t.timeout, t.fresh, t.slots = FakeClient(), FakeSessions(), 10.0, fresh, slots
    return t


async def two_calls(t, req=None):
    token = TRAJECTORY.set(Trajectory())
    try:
        agent = SimpleNamespace(request_id="r1", extra_fields={}, **data(req).__dict__)
        for _ in range(2):
            await t.execute("i", {"code": "print(1)"}, agent_data=agent)
        return TRAJECTORY.get(), agent
    finally:
        TRAJECTORY.reset(token)


class Sessions(unittest.TestCase):
    def test_stateful_one_session_many_turns(self):
        t = tool(False)
        traj, agent = asyncio.run(two_calls(t, "gvisor"))
        self.assertEqual([(c.traj_id, c.turn, c.req) for c in t.client.calls], [("r1", 1, "gvisor"), ("r1", 2, "gvisor")])
        self.assertEqual(t.sessions.closed, [])  # the loop closes it at the end of the trajectory
        self.assertEqual(traj.traj_id, "r1")
        self.assertEqual(len(agent.extra_fields["agentenv_tool_calls"]), 2)

    def test_fresh_new_session_per_call_closed_at_once(self):
        t = tool(True)
        traj, _ = asyncio.run(two_calls(t, "microvm+lim"))
        self.assertEqual([(c.traj_id, c.turn, c.req) for c in t.client.calls],
                         [("r1-c1", 1, "microvm+lim"), ("r1-c2", 1, "microvm+lim")])
        self.assertEqual(t.sessions.closed, [("r1-c1", "close"), ("r1-c2", "close")])
        self.assertIsNone(traj.close)  # nothing left for the loop to close

    def test_capped_calls_wait_and_release_their_slot(self):
        async def run():
            slots = asyncio.Semaphore(1)
            t = tool(True, slots)
            await two_calls(t)
            return t, slots
        t, slots = asyncio.run(run())
        self.assertEqual(len(t.client.calls), 2)  # the second call waited for the first one's slot
        self.assertFalse(slots.locked())  # every slot given back


if __name__ == "__main__":
    unittest.main()
