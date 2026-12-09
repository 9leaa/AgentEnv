"""Submit one turn at a time per trajectory and wait for the worker's result."""

import asyncio
from dataclasses import dataclass
import json
import random
import time

from redis.asyncio import Redis
from redis.exceptions import ConnectionError as RedisConnectionError, TimeoutError as RedisTimeout

from agentenv_sched.keys import Keys
from agentenv_sched.pools import Requirement
from agentenv_sched.queue import Queue


def now_ms() -> int:
    return time.time_ns() // 1_000_000


@dataclass(frozen=True)
class Call:
    traj_id: str
    turn: int
    code: str
    deadline_ms: int
    expect_stdout: bool = False
    req: str = ""  # Requirement.encode(); the same for every call of a trajectory

    @property
    def requirement(self) -> Requirement:
        return Requirement.decode(self.req)

    @property
    def pool(self) -> str:
        return self.requirement.pool

    @property
    def call_id(self) -> str:
        return f"{self.traj_id}:{self.turn}"

    @property
    def remaining(self) -> float:
        return (self.deadline_ms - now_ms()) / 1000

    def fields(self) -> dict[str, str | int]:
        fields = {"traj": self.traj_id, "turn": self.turn, "code": self.code,
                  "deadline_ms": self.deadline_ms, "call_id": self.call_id, "expect_stdout": int(self.expect_stdout)}
        if self.req:
            fields["req"] = self.req
        return fields

    @classmethod
    def from_fields(cls, fields: dict[str, str]) -> "Call":
        return cls(fields["traj"], int(fields["turn"]), fields["code"], int(fields["deadline_ms"]),
                   fields.get("expect_stdout") == "1", fields.get("req", ""))


class Client:
    def __init__(self, redis: Redis, wait_redis: Redis, keys: Keys, backlog_limit: int = 32):
        self.redis = redis
        self.wait_redis = wait_redis
        self.keys = keys
        self.queue = Queue(redis, keys)
        self.backlog_limit = backlog_limit

    async def submit(self, call: Call) -> dict:
        expired = {"call_id": call.call_id, "status": "deadline_exceeded"}
        remaining = call.remaining
        if remaining <= 0:
            return expired
        try:
            async with asyncio.timeout(remaining):
                admitted = False
                retry_delay = 0.05
                while True:
                    try:
                        if not admitted:
                            state = await self.queue.submit(call, self.backlog_limit)
                            if state not in ("queued", "running", "done"):
                                return {"call_id": call.call_id, "status": state}
                            admitted = True
                        state = await self.redis.hget(self.keys.request(call.call_id), "state")
                        if state is None:
                            return {"call_id": call.call_id, "status": "uncertain_state"}
                        if state == "done":
                            result = await self.redis.get(self.keys.result(call.call_id))
                            return json.loads(result) if result else {
                                "call_id": call.call_id, "status": "result_expired",
                            }
                        remaining = call.remaining
                        if remaining <= 0:
                            return expired
                        await self.wait_redis.blpop(self.keys.wait(call.call_id), timeout=min(0.25, remaining))
                        retry_delay = 0.05
                    except (RedisConnectionError, RedisTimeout):
                        await asyncio.sleep(random.uniform(0, retry_delay))
                        retry_delay = min(0.8, retry_delay * 2)
        except TimeoutError:
            return expired
