from collections.abc import Collection
from pathlib import Path

from redis.asyncio import Redis

from agentenv_sched.keys import Keys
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

    async def get(self, traj_id: str) -> dict[str, str]:
        return await self.redis.hgetall(self.keys.session(traj_id))

    async def reserve(self, traj_id: str, healthy: Collection[str]) -> str | None:
        candidates = self.ring.order(traj_id, healthy)
        return await self.create(
            keys=[self.keys.session(traj_id), self.keys.loads],
            args=[self.ring.epsilon, *candidates],
        )

    async def activate(self, traj_id: str, sandbox_id: str, ctx_id: str) -> None:
        await self.redis.hset(
            self.keys.session(traj_id),
            mapping={"sandbox_id": sandbox_id, "ctx_id": ctx_id, "state": "Active"},
        )

    async def release(self, traj_id: str) -> None:
        await self.release_script(keys=[self.keys.session(traj_id), self.keys.loads])
