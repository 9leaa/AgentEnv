"""Integration tests for the scheduler against a disposable Redis namespace."""

import asyncio
import os
import unittest
from uuid import uuid4

from redis.asyncio import Redis

from agentenv_sched.client import Call, Client, now_ms
from agentenv_sched.keys import Keys
from agentenv_sched.queue import GROUP, Queue
from agentenv_sched.recovery import Recovery
from agentenv_sched.ring import HashRing
from agentenv_sched.sessions import Sessions
from agentenv_sched.worker import Worker, ensure_group, result_digest
from agentenv_sched.breaker import Breaker


class SandboxStub:
    configs = {"1": None}

    def __init__(self):
        self.executions = 0
        self.unavailable = False

    async def create(self, backend, call_id):
        if self.unavailable:
            raise ConnectionError("fixture")
        return "sandbox", "context", "endpoint"

    async def run(self, backend, sandbox, context, code, call_id, endpoint):
        self.executions += 1
        return {"status": "ok", "stdout": str(self.executions)}

    async def destroy(self, backend, sandbox):
        pass


class QueueTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.keys = Keys(f"agentenv:sched:test:{uuid4().hex}")
        self.redis = Redis.from_url(os.getenv("AGENTENV_SCHED_REDIS_URL", "redis://127.0.0.1:6390/0"),
                                    decode_responses=True)
        await ensure_group(self.redis, self.keys)
        self.client = Client(self.redis, self.redis, self.keys, backlog_limit=2)
        self.queue = Queue(self.redis, self.keys)
        self.sandboxes = SandboxStub()
        self.sessions = Sessions(self.redis, self.keys, HashRing(["1"]))
        self.worker = Worker(self.redis, self.keys, self.sessions, self.sandboxes, "a", lease_ms=75)

    async def asyncTearDown(self):
        owned = [key async for key in self.redis.scan_iter(match=f"{self.keys.prefix}:*")]
        if owned:
            await self.redis.unlink(*owned)
        await self.redis.aclose()

    def call(self, traj="t", turn=1, code="acc += 1", deadline=5000):
        return Call(traj, turn, code, now_ms() + deadline)

    async def read(self):
        batches = await self.redis.xreadgroup(GROUP, "a", {self.keys.calls: ">"}, count=1, block=1000)
        return batches[0][1][0]

    async def reclaim(self):
        await asyncio.sleep(0.09)
        _, messages, _ = await self.redis.xautoclaim(self.keys.calls, GROUP, "b", 75, count=1)
        return messages[0]

    async def test_concurrent_submissions_raw_duplicate_and_expired_result(self):
        call = self.call()
        requests = [asyncio.create_task(self.client.submit(call)) for _ in range(20)]
        message, fields = await self.read()
        self.assertEqual(await self.redis.xlen(self.keys.calls), 1)
        self.assertEqual((await self.client.submit(self.call(code="different")))["status"], "conflict")
        await self.worker.process(message, fields)
        self.assertEqual({result["stdout"] for result in await asyncio.gather(*requests)}, {"1"})
        await self.redis.xadd(self.keys.calls, call.fields())
        await self.worker.process(*(await self.read()))
        self.assertEqual(self.sandboxes.executions, 1)
        await self.redis.delete(self.keys.result(call.call_id))
        self.assertEqual((await self.client.submit(self.call()))["status"], "result_expired")

    async def test_backpressure_and_out_of_order(self):
        self.assertEqual(await self.queue.submit(self.call(), 1), "queued")
        self.assertEqual(await self.queue.submit(self.call(), 1), "queued")
        self.assertEqual(await self.queue.submit(self.call("b"), 1), "backpressure")
        self.assertEqual(await self.queue.submit(self.call(turn=2), 3), "turn_out_of_order")

    async def test_expired_message(self):
        call = self.call(deadline=-1)
        await self.queue.submit(call, 2)
        await self.worker.process(*(await self.read()))
        self.assertEqual(self.sandboxes.executions, 0)
        self.assertEqual((await self.client.submit(self.call()))["status"], "timeout_in_queue")

    async def test_three_infrastructure_attempts_go_to_dlq(self):
        call = self.call()
        self.sandboxes.unavailable = True
        await self.queue.submit(call, 2)
        await self.worker.process(*(await self.read()))
        await self.worker.process(*(await self.reclaim()))
        await self.worker.process(*(await self.reclaim()))
        self.assertEqual(await self.redis.xlen(self.keys.dlq), 1)
        self.assertEqual((await self.redis.xpending(self.keys.calls, GROUP))["pending"], 0)
        self.assertEqual((await self.client.submit(self.call()))["attempts"], 3)

    async def test_stale_commit_and_started_marker_survive_lease(self):
        call = self.call()
        await self.queue.submit(call, 2)
        message, fields = await self.read()
        await self.queue.claim(call, message, "a-token", 75)
        await self.sessions.reserve(call.traj_id, {"1"})
        await self.sessions.activate(call.traj_id, "sandbox", "context")
        self.assertTrue(await self.queue.own(call, "a-token", "bind", 1))
        self.assertTrue(await self.queue.own(call, "a-token", "begin", 1))
        await self.reclaim()
        self.assertFalse(await self.queue.commit(call, message, "a-token", {"status": "ok"}))
        self.assertEqual((await self.redis.xpending(self.keys.calls, GROUP))["pending"], 1)
        await self.worker.process(message, fields)
        self.assertEqual((await self.client.submit(self.call()))["status"], "uncertain_state")
        self.assertEqual((await self.client.submit(self.call(turn=2)))["status"], "uncertain_state")
        self.assertEqual(self.sandboxes.executions, 0)

    async def test_closed_trajectory_blocks_retry_after_request_expiry(self):
        call = self.call()
        await self.queue.submit(call, 2)
        await self.worker.process(*(await self.read()))
        await self.sessions.transition(call.traj_id, "close")
        await self.redis.delete(self.keys.request(call.call_id), self.keys.result(call.call_id),
                                self.keys.session(call.traj_id))
        self.assertEqual((await self.client.submit(self.call()))["status"], "session_closed")
        self.assertEqual(await self.redis.xlen(self.keys.calls), 1)
        self.assertIsNone(await self.sessions.reserve(call.traj_id, {"1"}))

    async def test_closed_trajectory_marker_expires(self):
        call = self.call()
        await self.queue.submit(call, 2)
        await self.worker.process(*(await self.read()))
        await self.sessions.transition(call.traj_id, "close")
        ttl = await self.redis.ttl(self.keys.trajectory(call.traj_id))
        self.assertTrue(3500 < ttl <= 3600, ttl)  # 12-11: ~1450 markers per run were left with no expiry

    async def test_reclaims_owner_who_died_while_provisioning(self):
        call = self.call()
        await self.queue.submit(call, 2)
        message, fields = await self.read()
        await self.queue.claim(call, message, "crashed", 75)
        await self.sessions.reserve(call.traj_id, {"1"}, "crashed")
        await self.reclaim()
        await self.worker.process(message, fields)
        self.assertEqual((await self.client.submit(self.call()))["stdout"], "1")
        self.assertEqual(await self.redis.hgetall(self.keys.loads), {"1": "1"})

    async def test_fencing_replays_on_fresh_context(self):
        class Accumulator(SandboxStub):
            configs = {"1": None, "2": None}

            def __init__(self):
                self.values = {}

            async def create(self, backend, call_id):
                sandbox = uuid4().hex
                self.values[sandbox] = 0
                return sandbox, "ctx", "endpoint"

            async def run(self, backend, sandbox, context, code, call_id, endpoint):
                self.values[sandbox] += int(code)
                return {"status": "ok", "stdout": str(self.values[sandbox])}

        sessions = Sessions(self.redis, self.keys, HashRing(["1", "2"]))
        sandboxes = Accumulator()
        recovery = Recovery(sessions, sandboxes, supervised=False)
        worker = Worker(self.redis, self.keys, sessions, sandboxes, "recovery", recovery=recovery)
        first = self.call(code="1")
        await self.queue.submit(first, 2)
        await worker.process(*(await self.read()))
        original = await sessions.get(first.traj_id)
        second = self.call(turn=2, code="2")
        await self.queue.submit(second, 2)
        message, fields = await self.read()
        await self.queue.claim(second, message, "stale", 75)
        self.assertTrue(await self.queue.own(second, "stale", "begin", original["epoch"]))
        sandboxes.values[original["sandbox_id"]] = 3
        await sessions.transition(first.traj_id, "fence", original["epoch"])
        self.assertFalse(await self.queue.commit(second, message, "stale", {"status": "ok"}))
        await self.reclaim()
        await worker.process(message, fields)
        result = await self.client.submit(self.call(turn=2, code="2"))
        recovered = await sessions.get(first.traj_id)
        self.assertEqual((result["stdout"], result["recovered"]), ("3", "exact"))
        self.assertNotEqual(original["sandbox_id"], recovered["sandbox_id"])
        self.assertEqual(sandboxes.values[original["sandbox_id"]], 3)

    async def test_breaker_half_open(self):
        now = [0]
        breaker = Breaker(lambda: now[0])
        for _ in range(5):
            breaker.record(True)
        self.assertFalse(breaker.available())
        now[0] = 5
        self.assertTrue(breaker.available())
        for _ in range(3):
            breaker.record(False)
        self.assertIsNone(breaker.open_until)

    async def test_replay_digest_ignores_sdk_error_timestamp(self):
        first = {"status": "code_error", "error": {"name": "ValueError", "value": "bad", "timestamp": 100}}
        replay = {"status": "code_error", "error": {**first["error"], "timestamp": 200}}
        self.assertEqual(result_digest(first), result_digest(replay))
        replay["error"]["value"] = "different"
        self.assertNotEqual(result_digest(first), result_digest(replay))

    async def test_missing_stdout_is_uncertain_only_when_required(self):
        async def silent(*args):
            return {"status": "ok", "stdout": ""}
        self.sandboxes.run = silent
        required = Call("required", 1, "print(1)", now_ms() + 5000, expect_stdout=True)
        await self.queue.submit(required, 2)
        await self.worker.process(*(await self.read()))
        self.assertEqual((await self.client.submit(required))["status"], "uncertain_state")
        plain = Call("required", 1, "print(1)", now_ms() + 5000)
        self.assertEqual((await self.client.submit(plain))["status"], "conflict")
        silent_call = self.call("silent")
        await self.queue.submit(silent_call, 2)
        await self.worker.process(*(await self.read()))
        self.assertEqual((await self.client.submit(silent_call))["status"], "ok")


if __name__ == "__main__":
    unittest.main()
