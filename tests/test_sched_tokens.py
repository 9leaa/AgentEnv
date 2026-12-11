"""Per-backend concurrency tokens in the scheduler worker, against a disposable Redis namespace."""

import asyncio
import os
import unittest
from uuid import uuid4

from redis.asyncio import Redis

from agentenv_layer.tokens import GlobalTokens
from agentenv_sched.client import Call, now_ms
from agentenv_sched.keys import Keys
from agentenv_sched.queue import GROUP, Queue
from agentenv_sched.ring import HashRing
from agentenv_sched.sessions import Sessions
from agentenv_sched.slots import slot
from agentenv_sched.worker import Worker, ensure_group
from redis.exceptions import ConnectionError as RedisConnectionError


class SlowSandbox:
    configs = {"1": None}

    def __init__(self, delay=0.2, fail=False):
        self.delay = delay
        self.fail = fail
        self.running = 0
        self.peak = 0
        self.started = asyncio.Event()

    async def create(self, backend, call_id):
        return "sandbox", "context", "endpoint"

    async def run(self, backend, sandbox, context, code, call_id, endpoint):
        self.running += 1
        self.peak = max(self.peak, self.running)
        self.started.set()
        try:
            await asyncio.sleep(self.delay)
            if self.fail:
                raise ConnectionError("fixture")
            return {"status": "ok", "stdout": "1"}
        finally:
            self.running -= 1

    async def destroy(self, backend, sandbox):
        pass


class TokenTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.keys = Keys(f"agentenv:sched:test:{uuid4().hex}")
        self.redis = Redis.from_url(os.getenv("AGENTENV_SCHED_REDIS_URL", "redis://127.0.0.1:6390/0"),
                                    decode_responses=True)
        await ensure_group(self.redis, self.keys)
        self.sessions = Sessions(self.redis, self.keys, HashRing(["1"]))

    async def asyncTearDown(self):
        owned = [key async for key in self.redis.scan_iter(match=f"{self.keys.prefix}:*")]
        if owned:
            await self.redis.unlink(*owned)
        await self.redis.aclose()

    def tokens(self, limit, lease_s=30.0):
        return GlobalTokens(self.redis, self.keys.tokens("1"), limit, lease_s=lease_s)

    async def messages(self, n):
        for i in range(n):
            await Queue(self.redis, self.keys).submit(Call(f"t{i}", 1, "x = 1", now_ms() + 10_000), 100)
        batches = await self.redis.xreadgroup(GROUP, "a", {self.keys.calls: ">"}, count=n, block=1000)
        return batches[0][1]

    def workers(self, sandboxes, n, tokens):
        return [Worker(self.redis, self.keys, self.sessions, sandboxes, f"w{i}", tokens={"1": tokens})
                for i in range(n)]

    async def test_limit_caps_concurrent_executions_on_backend(self):
        sandboxes = SlowSandbox()
        tokens = self.tokens(2)
        workers = self.workers(sandboxes, 6, tokens)
        await asyncio.gather(*(w.process(*m) for w, m in zip(workers, await self.messages(6))))
        self.assertEqual(sandboxes.peak, 2)
        self.assertEqual(await tokens.count(), 0)

    async def test_failed_execution_releases_token(self):
        tokens = self.tokens(1)
        [worker] = self.workers(SlowSandbox(delay=0.01, fail=True), 1, tokens)
        [message] = await self.messages(1)
        await worker.process(*message)
        self.assertEqual(await tokens.count(), 0)

    async def test_cancelled_execution_releases_token(self):
        sandboxes = SlowSandbox(delay=5)
        tokens = self.tokens(1)
        [worker] = self.workers(sandboxes, 1, tokens)
        [message] = await self.messages(1)
        task = asyncio.create_task(worker.process(*message))
        await asyncio.wait_for(sandboxes.started.wait(), 2)
        self.assertEqual(await tokens.count(), 1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(await tokens.count(), 0)

    async def test_fence_blocks_new_tokens_but_not_current_holders(self):
        from agentenv_sched.slots import try_acquire
        tokens = self.tokens(2)
        fence = self.keys.token_fence
        self.assertTrue(await try_acquire(tokens, "old", fence))
        await self.redis.set(fence, "new-master", px=200)
        self.assertFalse(await try_acquire(tokens, "new", fence))
        self.assertTrue(await try_acquire(tokens, "old", fence))  # a holder may refresh
        await asyncio.sleep(0.25)
        self.assertTrue(await try_acquire(tokens, "new", fence))

    async def test_crashed_holder_frees_token_after_lease(self):
        tokens = self.tokens(1, lease_s=0.2)
        self.assertTrue(await tokens.try_acquire("dead-worker"))
        self.assertFalse(await tokens.try_acquire("live-worker"))
        await asyncio.sleep(0.3)
        self.assertTrue(await tokens.try_acquire("live-worker"))

    async def test_deadline_spent_waiting_for_a_token_is_not_a_backend_failure(self):
        from types import SimpleNamespace
        from unittest import mock
        tokens = self.tokens(1)
        self.assertTrue(await tokens.try_acquire("other"))  # the only token is busy for the whole deadline
        recovery = SimpleNamespace(eligible=mock.AsyncMock(return_value=["1"]), failure=mock.Mock(),
                                   success=mock.Mock(), execution_timeout=30)
        worker = Worker(self.redis, self.keys, self.sessions, SlowSandbox(), "w", tokens={"1": tokens},
                        recovery=recovery)
        await Queue(self.redis, self.keys).submit(Call("t", 1, "x = 1", now_ms() + 300), 100)
        [[_, [message]]] = await self.redis.xreadgroup(GROUP, "a", {self.keys.calls: ">"}, count=1, block=1000)
        await worker.process(*message)
        recovery.failure.assert_not_called()


class FlakyTokens:
    """Token set whose Redis is down for the first `outage` calls of every kind."""

    lease_ms = 30_000

    def __init__(self, outage):
        self.outage = outage
        self.held = set()

    def down(self):
        if self.outage:
            self.outage -= 1
            raise RedisConnectionError("failover")

    async def try_acquire(self, holder):
        self.down()
        self.held.add(holder)
        return True

    async def renew(self, holder):
        return True

    async def release(self, holder):
        self.down()
        self.held.discard(holder)


class SlotTests(unittest.IsolatedAsyncioTestCase):
    async def test_redis_errors_while_waiting_are_retried(self):
        tokens = FlakyTokens(outage=3)
        async with slot(tokens, "w", poll=0.001):
            self.assertEqual(tokens.held, {"w"})
        self.assertEqual(tokens.held, set())

    async def test_failed_release_does_not_fail_the_call(self):
        tokens = FlakyTokens(outage=0)
        async with slot(tokens, "w"):
            tokens.outage = 1  # Redis goes down before the release
        self.assertEqual(tokens.held, {"w"})  # left to the lease

    async def test_redis_error_holds_back_new_tokens_for_cooldown(self):
        from time import monotonic
        from agentenv_sched import slots
        slots.set_cooldown(0.3)
        self.addCleanup(slots.set_cooldown, 0)
        self.addCleanup(setattr, slots, "_quiet_until", 0.0)
        tokens = FlakyTokens(outage=1)
        start = monotonic()
        async with slot(tokens, "w", poll=0.001):
            self.assertGreaterEqual(monotonic() - start, 0.3)


if __name__ == "__main__":
    unittest.main()
