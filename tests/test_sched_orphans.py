"""A create request the client gave up on must not leave a sandbox behind (12-09 report §7.3)."""

import asyncio
import unittest
from types import SimpleNamespace
from unittest import mock

from agentenv_sched import sandbox as sandbox_mod
from agentenv_sched.sandbox import Sandboxes


class FakeServer:
    """In-memory OSB server: create() stores the sandbox, then may time out on the client side."""

    def __init__(self, timeout_after_store=True, appears_late=False):
        self.boxes = {}  # id -> metadata
        self.killed = []
        self.timeout_after_store = timeout_after_store
        self.appears_late = appears_late
        self.pending = []

    async def create(self, image, *, metadata, **_):
        box_id = f"sb{len(self.boxes) + len(self.pending)}"
        if self.appears_late:  # the server finishes the container only after the client's error
            self.pending.append((box_id, metadata))
        else:
            self.boxes[box_id] = metadata
        if self.timeout_after_store:
            raise TimeoutError("client gave up")
        return SimpleNamespace(id=box_id)

    def finish_pending(self):
        for box_id, metadata in self.pending:
            self.boxes[box_id] = metadata
        self.pending.clear()

    def manager(self):
        server = self

        class Manager:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            async def list_sandbox_infos(self, flt):
                want = flt.metadata or {}
                infos = [SimpleNamespace(id=i) for i, md in server.boxes.items()
                         if all(md.get(k) == v for k, v in want.items())]
                return SimpleNamespace(sandbox_infos=infos)

            async def kill_sandbox(self, box_id):
                server.boxes.pop(box_id)
                server.killed.append(box_id)

        async def create(_config):
            return Manager()
        return create


class OrphanTest(unittest.IsolatedAsyncioTestCase):
    def patch(self, server):
        self.enterContext(mock.patch.object(sandbox_mod.Sandbox, "create", server.create))
        self.enterContext(mock.patch.object(sandbox_mod.SandboxManager, "create", server.manager()))

    def sandboxes(self, checks):
        sb = Sandboxes({"1": "127.0.0.1:1"}, None, "test")
        sb.ORPHAN_CHECKS_S = checks
        return sb

    async def test_timed_out_create_is_killed(self):
        server = FakeServer()
        self.patch(server)
        sb = self.sandboxes((0,))
        with self.assertRaises(TimeoutError):
            await sb.open("1")
        await sb.aclose_reapers()
        self.assertEqual(server.boxes, {})
        self.assertEqual(server.killed, ["sb0"])

    async def test_sandbox_that_appears_late_is_killed_by_a_later_check(self):
        server = FakeServer(appears_late=True)
        self.patch(server)
        sb = self.sandboxes((0, 0.05))
        with self.assertRaises(TimeoutError):
            await sb.open("1")
        await asyncio.sleep(0.01)
        server.finish_pending()  # appears between the first and second check
        await sb.aclose_reapers()
        self.assertEqual(server.boxes, {})
        self.assertEqual(server.killed, ["sb0"])

    async def test_only_the_failed_attempt_is_killed(self):
        server = FakeServer(timeout_after_store=False)
        self.patch(server)
        sb = self.sandboxes((0,))
        kept = await sb.open("1")  # a good sandbox of the same run
        server.timeout_after_store = True
        with self.assertRaises(TimeoutError):
            await sb.open("1")
        await sb.aclose_reapers()
        self.assertEqual(list(server.boxes), [kept.id])
        self.assertEqual(server.killed, ["sb1"])
        self.assertNotEqual(server.boxes[kept.id]["attempt"], "")

    async def test_unreachable_backend_does_not_raise(self):
        server = FakeServer()
        self.patch(server)

        async def down(_config):
            raise ConnectionError("backend down")
        self.enterContext(mock.patch.object(sandbox_mod.SandboxManager, "create", down))
        sb = self.sandboxes((0,))
        with self.assertRaises(TimeoutError):
            await sb.open("1")
        await sb.aclose_reapers()  # logged, not raised; the server's TTL is the last resort
        self.assertEqual(list(server.boxes), ["sb0"])


if __name__ == "__main__":
    unittest.main()


class CreateLimitTest(unittest.IsolatedAsyncioTestCase):
    async def test_at_most_limit_creates_in_flight(self):
        inflight = peak = 0

        async def create(image, *, metadata, **_):
            nonlocal inflight, peak
            inflight += 1
            peak = max(peak, inflight)
            await asyncio.sleep(0.01)
            inflight -= 1
            return SimpleNamespace(id=metadata["attempt"])

        with mock.patch.object(sandbox_mod.Sandbox, "create", create):
            sb = Sandboxes({"1": "127.0.0.1:1", "2": "127.0.0.1:2"}, None, "test", create_limit=3)
            boxes = await asyncio.gather(*(sb.open(b) for b in ["1"] * 10 + ["2"] * 10))
        self.assertEqual(len(boxes), 20)
        self.assertEqual(peak, 6)  # 3 per backend, two backends

    async def test_cancel_while_waiting_sends_nothing_and_reaps_nothing(self):
        started = []

        async def create(image, *, metadata, **_):
            started.append(metadata["attempt"])
            await asyncio.sleep(10)

        with mock.patch.object(sandbox_mod.Sandbox, "create", create):
            sb = Sandboxes({"1": "127.0.0.1:1"}, None, "test", create_limit=1)
            first = asyncio.create_task(sb.open("1"))
            second = asyncio.create_task(sb.open("1"))
            await asyncio.sleep(0.01)
            second.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await second
            self.assertEqual((len(started), len(sb._reapers)), (1, 0))
            first.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await first
            self.assertEqual(len(sb._reapers), 1)  # the sent request may have left a sandbox
            for task in list(sb._reapers):
                task.cancel()
