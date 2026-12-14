"""Cap on sandboxes alive at once per backend (agentenv_sched.live), against a disposable Redis namespace."""

import asyncio
import os
import unittest
from types import SimpleNamespace
from unittest import mock
from uuid import uuid4

from redis.asyncio import Redis

from agentenv_sched import sandbox as sandbox_mod
from agentenv_sched.controller import HealthMonitor
from agentenv_sched.keys import Keys
from agentenv_sched.live import LiveCap
from agentenv_sched.sandbox import Sandboxes


class NotFound(Exception):
    status_code = 404


class Server:
    """Fake OpenSandbox backend: creates and kills sandboxes, counts how many exist at once."""

    def __init__(self, kill_delay=0.0):
        self.boxes = set()
        self.peak = 0
        self.kill_delay = kill_delay
        self.killing = 0
        self.kill_peak = 0

    async def create(self, image, *, metadata, **_):
        await asyncio.sleep(0.01)
        box = SimpleNamespace(id=uuid4().hex)
        self.boxes.add(box.id)
        self.peak = max(self.peak, len(self.boxes))
        return box

    def manager(self):
        server = self

        class Manager:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            async def kill_sandbox(self, box_id):
                server.killing += 1
                server.kill_peak = max(server.kill_peak, server.killing)
                try:
                    await asyncio.sleep(server.kill_delay)
                    if box_id not in server.boxes:
                        raise NotFound()
                    server.boxes.discard(box_id)
                finally:
                    server.killing -= 1

        async def create(_config):
            return Manager()
        return create


class LiveCapTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.keys = Keys(f"agentenv:sched:test:{uuid4().hex}")
        self.redis = Redis.from_url(os.getenv("AGENTENV_SCHED_REDIS_URL", "redis://127.0.0.1:6390/0"),
                                    decode_responses=True)
        self.server = Server()
        patches = [mock.patch.object(sandbox_mod.Sandbox, "create", self.server.create),
                   mock.patch.object(sandbox_mod.SandboxManager, "create", self.server.manager())]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    async def asyncTearDown(self):
        owned = [key async for key in self.redis.scan_iter(match=f"{self.keys.prefix}:*")]
        if owned:
            await self.redis.unlink(*owned)
        await self.redis.aclose()

    def sandboxes(self, limits, **kwargs):
        live = LiveCap(self.redis, self.keys, limits, poll=0.01)
        return Sandboxes({"1": "127.0.0.1:1", "2": "127.0.0.1:2"}, None, "test", live=live, **kwargs), live

    async def test_at_most_limit_sandboxes_exist_and_a_kill_frees_a_slot(self):
        sb, live = self.sandboxes({"1": 3})

        async def session():
            box = await sb.open("1")
            await asyncio.sleep(0.05)
            await sb.destroy("1", box.id)

        await asyncio.gather(*(session() for _ in range(12)))
        self.assertEqual(self.server.peak, 3)
        self.assertEqual((len(self.server.boxes), await live.count("1")), (0, 0))

    async def test_backend_without_a_limit_is_not_capped(self):
        sb, live = self.sandboxes({"1": 1})
        boxes = await asyncio.gather(*(sb.open("2") for _ in range(5)))
        self.assertEqual((len(boxes), await live.count("2")), (5, 0))

    async def test_two_processes_share_the_cap(self):
        first, live = self.sandboxes({"1": 2})
        second, _ = self.sandboxes({"1": 2})
        await first.open("1")
        await second.open("1")
        third = asyncio.create_task(first.open("1"))
        await asyncio.sleep(0.1)
        self.assertFalse(third.done())  # both slots taken, one by each process
        await second.destroy("1", next(iter(self.server.boxes)))
        await asyncio.wait_for(third, 2)
        self.assertEqual(await live.count("1"), 2)

    async def test_failed_create_gives_its_slot_back(self):
        sb, live = self.sandboxes({"1": 1})

        async def failing(image, **_):
            raise RuntimeError("create failed")

        with mock.patch.object(sandbox_mod.Sandbox, "create", failing), \
                mock.patch.object(Sandboxes, "reap_attempt", mock.AsyncMock(return_value=0)):
            with self.assertRaises(RuntimeError):
                await sb.open("1")
        self.assertEqual(await live.count("1"), 0)
        await asyncio.wait_for(sb.open("1"), 2)  # the slot is free again

    async def test_waiting_for_a_slot_can_be_cancelled_without_leaking(self):
        sb, live = self.sandboxes({"1": 1})
        await sb.open("1")
        waiting = asyncio.create_task(sb.open("1"))
        await asyncio.sleep(0.05)
        waiting.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await waiting
        self.assertEqual(await live.count("1"), 1)

    async def test_kill_of_a_sandbox_already_gone_frees_its_slot(self):
        sb, live = self.sandboxes({"1": 1})
        box = await sb.open("1")
        self.server.boxes.discard(box.id)  # expired on the server
        with self.assertRaises(Exception):
            await sb.destroy("1", box.id)
        self.assertEqual(await live.count("1"), 0)

    async def test_collect_kills_orphans_in_parallel(self):
        sb, _ = self.sandboxes({})
        self.server.kill_delay = 0.2
        boxes = [await sb.open("1") for _ in range(16)]
        for box in boxes:
            await self.redis.hset(self.keys.orphans, box.id, "1")
        monitor = HealthMonitor(SimpleNamespace(redis=self.redis, keys=self.keys), sb)
        started = asyncio.get_running_loop().time()
        await monitor.collect()
        took = asyncio.get_running_loop().time() - started
        self.assertEqual((len(self.server.boxes), await self.redis.hlen(self.keys.orphans)), (0, 0))
        self.assertEqual(self.server.kill_peak, HealthMonitor.COLLECT_CONCURRENCY)
        self.assertLess(took, 16 * 0.2 / 2)  # one at a time would take 3.2 s


if __name__ == "__main__":
    unittest.main()
