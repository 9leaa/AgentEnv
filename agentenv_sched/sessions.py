from collections.abc import Collection
from pathlib import Path

from redis.asyncio import Redis

from agentenv_sched.keys import Keys
from agentenv_sched.queue import Queue
from agentenv_sched.ring import HashRing

_LUA = Path(__file__).with_name("lua")


class Sessions:
    """Store session placement in Redis. Use a client with decoded responses."""

    def __init__(self, redis: Redis, keys: Keys, ring: HashRing):
        self.redis = redis
        self.keys = keys
        self.ring = ring
        self.create = redis.register_script((_LUA / "create_session.lua").read_text())
        self.release_script = redis.register_script((_LUA / "release_session.lua").read_text())
        self.transition_script = Queue.script(redis, "session_transition")

    async def get(self, traj_id: str) -> dict[str, str]:
        return await self.redis.hgetall(self.keys.session(traj_id))

    async def reserve(self, traj_id: str, healthy: Collection[str], creator: str = "") -> str | None:
        candidates = self.ring.order(traj_id, healthy)
        return await self.create(
            keys=[self.keys.session(traj_id), self.keys.loads, self.keys.trajectory(traj_id)],
            args=[self.ring.epsilon, creator, *candidates],
        )

    async def activate(self, traj_id: str, sandbox_id: str, ctx_id: str, endpoint: str = "", creator: str = "") -> None:
        if not await self.transition(traj_id, "activate", "", "", sandbox_id, ctx_id, "", endpoint, creator):
            raise RuntimeError(f"creation of {traj_id} was superseded")

    async def release(self, traj_id: str, *, creator: str | None = None) -> None:
        await self.release_script(keys=[self.keys.session(traj_id), self.keys.loads],
                                  args=[] if creator is None else [creator])

    async def transition(self, traj_id, action, epoch="", *details, call_id=None):
        keys = [
            self.keys.session(traj_id), self.keys.loads, self.keys.trajectory(traj_id), self.keys.orphans,
            self.keys.requests(traj_id), self.keys.journal(traj_id),
        ]
        if call_id is not None:
            keys.append(self.keys.inflight(call_id))
        return await self.transition_script(
            keys=keys, args=[action, epoch, *details],
        )
