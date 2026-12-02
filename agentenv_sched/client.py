"""Submit one turn at a time per trajectory and wait for the worker's result."""

import asyncio
from dataclasses import dataclass
import json
import time

from redis.asyncio import Redis

from agentenv_sched.keys import Keys


def now_ms() -> int:
    return time.time_ns() // 1_000_000


@dataclass(frozen=True)
class Call:
    traj_id: str
    turn: int
    code: str
    deadline_ms: int

    @property
    def call_id(self) -> str:
        return f"{self.traj_id}:{self.turn}"

    @property
    def remaining(self) -> float:
        return (self.deadline_ms - now_ms()) / 1000

    def fields(self) -> dict[str, str | int]:
        return {"traj": self.traj_id, "turn": self.turn, "code": self.code,
                "deadline_ms": self.deadline_ms, "call_id": self.call_id}

    @classmethod
    def from_fields(cls, fields: dict[str, str]) -> "Call":
        return cls(fields["traj"], int(fields["turn"]), fields["code"], int(fields["deadline_ms"]))


class Client:
    def __init__(self, redis: Redis, wait_redis: Redis, keys: Keys):
        self.redis = redis
        self.wait_redis = wait_redis
        self.keys = keys

    async def submit(self, call: Call) -> dict:
        expired = {"call_id": call.call_id, "status": "deadline_exceeded"}
        remaining = call.remaining
        if remaining <= 0:
            return expired
        try:
            async with asyncio.timeout(remaining):
                await self.redis.xadd(self.keys.calls, call.fields())
                remaining = call.remaining
                if remaining <= 0:
                    return expired
                result = await self.wait_redis.blpop(self.keys.wait(call.call_id), timeout=remaining)
                return json.loads(result[1]) if result else expired
        except TimeoutError:
            return expired
