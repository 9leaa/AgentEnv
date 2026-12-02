import asyncio
import json
import logging

from redis.asyncio import Redis
from redis.exceptions import ResponseError

from agentenv_sched.client import Call, now_ms
from agentenv_sched.keys import Keys
from agentenv_sched.sandbox import Sandboxes
from agentenv_sched.sessions import Sessions
from agentenv_sched.timing import LOGGER as TIMINGS

GROUP = "workers"
LOGGER = logging.getLogger(__name__)


async def ensure_group(redis: Redis, keys: Keys) -> None:
    try:
        await redis.xgroup_create(keys.calls, GROUP, id="0-0", mkstream=True)
    except ResponseError as error:
        if not str(error).startswith("BUSYGROUP"):
            raise


class Worker:
    def __init__(self, redis: Redis, keys: Keys, sessions: Sessions, sandboxes: Sandboxes, name: str):
        self.redis = redis
        self.keys = keys
        self.sessions = sessions
        self.sandboxes = sandboxes
        self.name = name

    async def get_or_create(self, call: Call) -> tuple[str, str, str]:
        traj_id = call.traj_id
        session = await self.sessions.get(traj_id)
        if session:
            if session["state"] != "Active":
                raise RuntimeError(f"trajectory {traj_id} is still creating its session")
            return session["backend"], session["sandbox_id"], session["ctx_id"]

        backend = await self.sessions.reserve(traj_id, self.sandboxes.configs.keys())
        if backend is None:
            raise RuntimeError(f"could not reserve a backend for trajectory {traj_id}")

        sandbox_id = None
        try:
            sandbox_id, ctx_id = await self.sandboxes.create(backend, call.call_id)
            await self.sessions.activate(traj_id, sandbox_id, ctx_id)
        except BaseException:
            if sandbox_id is not None:
                await self.sandboxes.destroy(backend, sandbox_id)
            await self.sessions.release(traj_id)
            raise
        return backend, sandbox_id, ctx_id

    async def execute(self, call: Call) -> dict:
        started = call.remaining
        if started <= 0:
            return {"status": "timeout_in_queue"}
        try:
            async with asyncio.timeout(started):
                backend, sandbox_id, ctx_id = await self.get_or_create(call)
                result = await self.sandboxes.run(backend, sandbox_id, ctx_id, call.code, call.call_id)
                return {"backend": backend, **result}
        except TimeoutError:
            return {"status": "timeout"}

    async def run(self) -> None:
        while True:
            batches = await self.redis.xreadgroup(
                GROUP, self.name, {self.keys.calls: ">"}, count=1, block=1000,
            )
            for _, messages in batches:
                for message_id, fields in messages:
                    call = Call.from_fields(fields)
                    if TIMINGS.isEnabledFor(logging.INFO):
                        queued_ms = now_ms() - int(message_id.split("-", 1)[0])
                        TIMINGS.info(
                            "call=%s worker=%s phase=queue_wait event=complete elapsed_ms=%d",
                            call.call_id, self.name, queued_ms,
                        )
                    try:
                        result = await self.execute(call)
                    except Exception:
                        LOGGER.exception("Execution failed for %s; stream entry remains pending", call.call_id)
                        continue
                    payload = json.dumps({"call_id": call.call_id, "worker": self.name, **result})
                    wait_key = self.keys.wait(call.call_id)
                    async with self.redis.pipeline(transaction=True) as transaction:
                        transaction.set(self.keys.result(call.call_id), payload, ex=3600)
                        transaction.lpush(wait_key, payload)
                        transaction.expire(wait_key, 120)
                        transaction.xack(self.keys.calls, GROUP, message_id)
                        await transaction.execute()
