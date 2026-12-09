"""Isolation pools: matching, per-pool capacity, recovery inside the pool, upgrades, fixed requirement."""

import os
import unittest
from uuid import uuid4

from redis.asyncio import Redis

from agentenv_sched.client import Call, Client, now_ms
from agentenv_sched.keys import Keys
from agentenv_sched.pools import Capability, Placement, Requirement
from agentenv_sched.queue import GROUP, Queue
from agentenv_sched.recovery import Recovery
from agentenv_sched.ring import HashRing
from agentenv_sched.sessions import Sessions
from agentenv_sched.worker import Worker, ensure_group

CAPS = {
    "r1": Capability("runc", limits=True), "r2": Capability("runc", limits=True),
    "g1": Capability("gvisor", "kvm"), "g2": Capability("gvisor", "kvm"),
}
RUNC = Requirement("runc", limits=True)
GVISOR = Requirement("gvisor")


class PlacementTests(unittest.TestCase):
    def setUp(self):
        self.placement = Placement(CAPS)

    def test_requirement_round_trips_and_defaults_to_empty(self):
        for req in (Requirement(), RUNC, GVISOR, Requirement("runc", True, True, True)):
            self.assertEqual(Requirement.decode(req.encode()), req)
        self.assertEqual(Requirement().encode(), "")
        self.assertEqual(Capability.parse("iso=gvisor,platform=kvm,net=0,lim=0"), CAPS["g1"])

    def test_pool_is_own_tier_with_flags_covered(self):
        self.assertEqual(self.placement.candidates(RUNC, CAPS), (["r1", "r2"], False))
        self.assertEqual(self.placement.candidates(GVISOR, CAPS), (["g1", "g2"], False))
        # No gVisor backend enforces limits: that pool is empty, and runc+lim does not take its place.
        self.assertEqual(self.placement.candidates(Requirement("gvisor", limits=True), CAPS), ([], False))
        # A plain runc requirement may use runc backends that also enforce limits, not gVisor ones.
        self.assertEqual(self.placement.candidates(Requirement(), CAPS), (["r1", "r2"], False))

    def test_upgrade_only_when_allowed_and_never_down(self):
        runc_down = ["g1", "g2"]
        self.assertEqual(self.placement.candidates(Requirement(), runc_down), ([], False))
        self.assertEqual(self.placement.candidates(Requirement(allow_upgrade=True), runc_down), (["g1", "g2"], True))
        # The upgrade keeps the flags: gVisor here has no limits, so runc+lim cannot move there.
        self.assertEqual(self.placement.candidates(Requirement("runc", limits=True, allow_upgrade=True), runc_down),
                         ([], False))
        gvisor_down = ["r1", "r2"]
        self.assertEqual(self.placement.candidates(Requirement("gvisor", allow_upgrade=True), gvisor_down), ([], False))


class PoolRedisTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.keys = Keys(f"agentenv:sched:test:{uuid4().hex}")
        self.redis = Redis.from_url(os.getenv("AGENTENV_SCHED_REDIS_URL", "redis://127.0.0.1:6390/0"),
                                    decode_responses=True)
        self.placement = Placement(CAPS)
        self.sessions = Sessions(self.redis, self.keys, HashRing(CAPS))
        self.queue = Queue(self.redis, self.keys)
        await ensure_group(self.redis, self.keys, (RUNC.pool, GVISOR.pool))

    async def asyncTearDown(self):
        owned = [key async for key in self.redis.scan_iter(match=f"{self.keys.prefix}:*")]
        if owned:
            await self.redis.unlink(*owned)
        await self.redis.aclose()

    async def test_capacity_counts_only_the_pool(self):
        # The runc pool is crowded; a gVisor reservation must still respect the gVisor pool's own bound.
        await self.redis.hset(self.keys.loads, mapping={"r1": 40, "r2": 40, "g1": 3, "g2": 0})
        placed = await self.sessions.reserve("traj", ["g1", "g2"])
        # capacity = ceil(1.25 * (3 + 0 + 1) / 2) = 3, so g1 (3) is full and the session goes to g2.
        self.assertEqual(placed, "g2")
        # Counting every backend's load would give ceil(1.25 * 84 / 2) = 53 and let g1 take it.

    async def test_trajectory_keeps_its_first_requirement_and_its_stream(self):
        first = Call("t", 1, "x = 1", now_ms() + 5000, req=GVISOR.encode())
        self.assertEqual(await self.queue.submit(first, 8), "queued")
        self.assertEqual(await self.redis.xlen(self.keys.calls_for(GVISOR.pool)), 1)
        self.assertEqual(await self.redis.xlen(self.keys.calls_for(RUNC.pool)), 0)
        moved = Call("t", 2, "x += 1", now_ms() + 5000, req=RUNC.encode())
        self.assertEqual(await self.queue.submit(moved, 8), "conflict")
        client = Client(self.redis, self.redis, self.keys)
        self.assertEqual((await client.submit(moved))["status"], "conflict")

    async def test_session_and_recovery_stay_in_the_pool(self):
        class Stub:
            configs = dict.fromkeys(CAPS)

            def __init__(self):
                self.created = []

            async def create(self, backend, call_id):
                self.created.append(backend)
                return uuid4().hex, "ctx", "endpoint"

            async def run(self, backend, sandbox, context, code, call_id, endpoint):
                return {"status": "ok", "stdout": "1"}

            async def destroy(self, backend, sandbox):
                pass

        sandboxes = Stub()
        recovery = Recovery(self.sessions, sandboxes, supervised=False, placement=self.placement)
        worker = Worker(self.redis, self.keys, self.sessions, sandboxes, "w", recovery=recovery,
                        placement=self.placement, pools=(RUNC.pool, GVISOR.pool))
        call = Call("g-traj", 1, "x = 1", now_ms() + 5000, req=GVISOR.encode())
        await self.queue.submit(call, 8)
        batches = await self.redis.xreadgroup(GROUP, "w", {self.keys.calls_for(p): ">" for p in worker.pools}, count=1)
        stream, [(message, fields)] = batches[0]
        self.assertEqual(stream, self.keys.calls_for(GVISOR.pool))
        await worker.process(message, fields)
        session = await self.sessions.get(call.traj_id)
        self.assertIn(session["backend"], {"g1", "g2"})
        result = await Client(self.redis, self.redis, self.keys).submit(call)
        self.assertEqual((result["pool"], result["tier"], result["upgraded"]), ("gvisor", "gvisor", False))

        # Fence the session: recovery must choose the other gVisor backend, never a runc one.
        await self.sessions.transition(call.traj_id, "fence", session["epoch"], "test")
        second = Call("g-traj", 2, "x += 1", now_ms() + 5000, req=GVISOR.encode())
        await self.queue.submit(second, 8)
        stream, [(message, fields)] = (await self.redis.xreadgroup(
            GROUP, "w", {self.keys.calls_for(p): ">" for p in worker.pools}, count=1))[0]
        await worker.process(message, fields)
        recovered = await self.sessions.get(call.traj_id)
        self.assertEqual({session["backend"], recovered["backend"]}, {"g1", "g2"})
        self.assertTrue(all(backend.startswith("g") for backend in sandboxes.created))

        # With the whole gVisor pool unavailable, recovery fails instead of leaving the pool.
        for backend in ("g1", "g2"):
            for _ in range(5):
                recovery.failure(backend)
        await self.sessions.transition(call.traj_id, "fence", recovered["epoch"], "test")
        recovering = await self.sessions.get(call.traj_id)
        with self.assertRaisesRegex(RuntimeError, "pool gvisor"):
            await recovery.ready(Call("g-traj", 3, "x", now_ms() + 5000, req=GVISOR.encode()), recovering, "o")


if __name__ == "__main__":
    unittest.main()
