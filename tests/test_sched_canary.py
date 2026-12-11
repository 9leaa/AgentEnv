"""A canary rotation that waits (e.g. for a live slot) must not take the backend out of the healthy set."""

import asyncio
import os
import unittest
from types import SimpleNamespace
from unittest import mock
from uuid import uuid4

from redis.asyncio import Redis

from agentenv_sched import controller
from agentenv_sched.controller import HealthMonitor
from agentenv_sched.keys import Keys


class SlowSecondCanary:
    configs = {"g1": SimpleNamespace(protocol="http", domain="server")}

    def __init__(self):
        self.made = 0
        self.second_started = asyncio.Event()

    async def canary(self, backend):
        self.made += 1
        if self.made == 2:
            self.second_started.set()
            await asyncio.sleep(5.0)  # waits for a slot longer than the health key's 3 s TTL
        return f"canary{self.made}", f"execd{self.made}"


class Client:
    async def get(self, url):
        return SimpleNamespace(is_success=True)


class CanaryRotationTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.keys = Keys(f"agentenv:sched:test:{uuid4().hex}")
        self.redis = Redis.from_url(os.getenv("AGENTENV_SCHED_REDIS_URL", "redis://127.0.0.1:6390/0"),
                                    decode_responses=True)

    async def asyncTearDown(self):
        owned = [key async for key in self.redis.scan_iter(match=f"{self.keys.prefix}:*")]
        if owned:
            await self.redis.unlink(*owned)
        await self.redis.aclose()

    async def test_backend_stays_healthy_while_the_next_canary_starts(self):
        clock = [0.0]
        sandboxes = SlowSecondCanary()
        monitor = HealthMonitor(SimpleNamespace(redis=self.redis, keys=self.keys), sandboxes, interval=0.05)
        with mock.patch.object(controller, "monotonic", lambda: clock[0]):
            watch = asyncio.create_task(monitor.watch(Client(), "g1", sandboxes.configs["g1"]))
            while await self.redis.get(self.keys.health("g1")) != "healthy":
                await asyncio.sleep(0.01)
            clock[0] = 601.0  # time to rotate
            await asyncio.wait_for(sandboxes.second_started.wait(), 2)
            seen = set()
            for _ in range(160):  # 4 s, while the second canary is starting
                seen.add(await self.redis.get(self.keys.health("g1")))
                await asyncio.sleep(0.025)
            watch.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await watch
        self.assertEqual(seen, {"healthy"})
        self.assertEqual(await self.redis.hgetall(self.keys.orphans), {"canary1": "g1"})  # handed over at exit


if __name__ == "__main__":
    unittest.main()
