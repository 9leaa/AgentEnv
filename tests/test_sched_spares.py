"""Spare sandboxes kept for recovery, against a disposable Redis namespace."""

import os
import unittest
from uuid import uuid4

from redis.asyncio import Redis

from agentenv_sched.controller import SparePool
from agentenv_sched.keys import Keys
from agentenv_sched.ring import HashRing
from agentenv_sched.sessions import Sessions


class SandboxStub:
    configs = {"1": None}

    def __init__(self):
        self.created = 0

    async def create(self, backend, call_id):
        self.created += 1
        return f"sandbox-{self.created}", "context", "endpoint"


class SpareTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.keys = Keys(f"agentenv:sched:test:{uuid4().hex}")
        self.redis = Redis.from_url(os.getenv("AGENTENV_SCHED_REDIS_URL", "redis://127.0.0.1:6390/0"),
                                    decode_responses=True)
        self.sandboxes = SandboxStub()
        self.pool = SparePool(Sessions(self.redis, self.keys, HashRing(["1"])), self.sandboxes, size=2)

    async def asyncTearDown(self):
        owned = [key async for key in self.redis.scan_iter(match=f"{self.keys.prefix}:*")]
        if owned:
            await self.redis.unlink(*owned)
        await self.redis.aclose()

    async def test_fills_only_healthy_backends_up_to_size(self):
        await self.pool.fill("1")
        self.assertEqual(self.sandboxes.created, 0)
        await self.redis.set(self.keys.health("1"), "healthy")
        for _ in range(3):
            await self.pool.fill("1")
        self.assertEqual(self.sandboxes.created, 2)
        self.assertEqual(await self.pool.take("1"), ("sandbox-1", "context", "endpoint"))

    async def test_expired_spares_are_retired_and_drain_hands_the_rest_to_orphans(self):
        await self.redis.set(self.keys.health("1"), "healthy")
        await self.pool.fill("1")
        await self.pool.fill("1")
        self.pool.max_age_s = 0
        self.assertIsNone(await self.pool.take("1"))
        self.assertEqual(set(await self.redis.hkeys(self.keys.orphans)), {"sandbox-1", "sandbox-2"})
        self.pool.max_age_s = 300
        await self.pool.fill("1")
        await self.pool.drain()
        self.assertEqual(await self.redis.llen(self.keys.spares("1")), 0)
        self.assertIn("sandbox-3", await self.redis.hkeys(self.keys.orphans))


    async def test_no_spare_is_built_while_a_session_is_being_created(self):
        import time
        await self.redis.set(self.keys.health("1"), "healthy")
        now = int(time.time() * 1000)
        await self.redis.zadd(self.keys.creating("1"), {"stale": now - 1, "live": now + 60_000})
        await self.pool.fill("1")
        self.assertEqual(self.sandboxes.created, 0)
        await self.redis.zrem(self.keys.creating("1"), "live")  # only an expired creator left
        await self.pool.fill("1")
        self.assertEqual(self.sandboxes.created, 1)

if __name__ == "__main__":
    unittest.main()
