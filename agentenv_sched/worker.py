import asyncio
import json
import logging
from contextlib import suppress
from hashlib import sha256
from time import monotonic
from uuid import uuid4

from redis.asyncio import Redis
from redis.exceptions import ConnectionError as RedisConnectionError, ResponseError, TimeoutError as RedisTimeout

from agentenv_sched.client import Call, now_ms
from agentenv_sched.keys import Keys
from agentenv_sched.pools import DEFAULT_POOL
from agentenv_sched.queue import GROUP, Queue
from agentenv_sched.sandbox import Sandboxes, check_execution
from agentenv_sched.sessions import Sessions
from agentenv_sched.slots import note_redis_error, slot
from agentenv_sched.timing import LOGGER as TIMINGS, record

LOGGER = logging.getLogger(__name__)


async def ensure_group(redis: Redis, keys: Keys, pools=(DEFAULT_POOL,)) -> None:
    for pool in pools:
        try:
            await redis.xgroup_create(keys.calls_for(pool), GROUP, id="0-0", mkstream=True)
        except ResponseError as error:
            if not str(error).startswith("BUSYGROUP"):
                raise


class Worker:
    def __init__(self, redis: Redis, keys: Keys, sessions: Sessions, sandboxes: Sandboxes, name: str,
                 *, lease_ms: int = 15_000, before_execution=None, after_execution=None, recovery=None,
                 tokens=None, fast_retry=True, placement=None, pools=(DEFAULT_POOL,)):
        self.redis = redis
        self.keys = keys
        self.sessions = sessions
        self.sandboxes = sandboxes
        self.name = name
        self.queue = Queue(redis, keys)
        self.lease_ms = lease_ms
        self.before_execution = before_execution
        self.after_execution = after_execution
        self.recovery = recovery
        self.tokens = tokens or {}
        self.fast_retry = fast_retry
        self.placement = placement  # None: every backend serves every trajectory (one pool)
        self.pools = tuple(pools)   # streams this worker reads

    async def get_or_create(self, call: Call, owner) -> dict:
        traj_id = call.traj_id
        session = await self.sessions.get(traj_id)
        if session.get("state") == "Creating" and session.get("creator") not in (None, owner):
            await self.sessions.release(traj_id, creator=session["creator"])
            session = await self.sessions.get(traj_id)
        if session:
            if self.recovery:
                session = await self.recovery.ready(call, session, owner)
            if session["state"] != "Active":
                raise RuntimeError(f"trajectory {traj_id} is still creating its session")
            return session

        candidates = list(self.sandboxes.configs)
        if self.recovery:
            candidates = await self.recovery.eligible()
        if self.placement:
            candidates, upgraded = self.placement.candidates(call.requirement, candidates)
            if upgraded:
                LOGGER.warning("Trajectory %s needs pool %s; placing it on a stronger tier", traj_id, call.pool)
        backend = await self.sessions.reserve(traj_id, candidates, owner)
        if backend is None:
            raise RuntimeError(f"could not reserve a backend in pool {call.pool} for trajectory {traj_id}"
                               f" (candidates {candidates})")

        sandbox_id = None
        creating = self.keys.creating(backend)
        try:
            with suppress(RedisConnectionError, RedisTimeout):  # only a hint for SparePool
                await self.redis.zadd(creating, {owner: now_ms() + 60_000})
            sandbox_id, ctx_id, endpoint = await self.sandboxes.create(backend, call.call_id)
            await self.sessions.activate(traj_id, sandbox_id, ctx_id, endpoint, owner)
        except BaseException as error:
            if sandbox_id is not None:
                await self.sandboxes.destroy(backend, sandbox_id)
            await self.sessions.release(traj_id, creator=owner)
            # A cancel is the call's deadline (or a shutdown), often while it waits for a sandbox slot: not the
            # backend's fault. Counting it would open the breaker and leave the pool with no backend to reserve.
            if self.recovery and isinstance(error, Exception) and not isinstance(error, (RedisConnectionError, RedisTimeout)):
                self.recovery.failure(backend)
            raise
        finally:
            with suppress(RedisConnectionError, RedisTimeout):
                await self.redis.zrem(creating, owner)
        return await self.sessions.get(traj_id)

    async def keep_lease(self, call, owner):
        while True:
            await asyncio.sleep(self.lease_ms / 3000)
            if not await self.queue.own(call, owner, "renew", self.lease_ms):
                return

    async def process(self, message_id: str, fields: dict[str, str]) -> str | None:
        """Handle one call. Returns "retry" when it was handed back after it may have run, so the
        caller can claim it again at once instead of leaving it to the Reclaimer's idle threshold."""
        call = Call.from_fields(fields)
        if TIMINGS.isEnabledFor(logging.INFO):
            queued_ms = now_ms() - int(message_id.split("-", 1)[0])
            TIMINGS.info("call=%s worker=%s phase=queue_wait event=complete elapsed_ms=%d",
                         call.call_id, self.name, queued_ms)
        owner = uuid4().hex
        claim = await self.queue.claim(call, message_id, owner, self.lease_ms)
        if claim[0] != "claimed":
            return
        _, _, attempts, started = claim
        changed = started == "1"
        heartbeat = asyncio.create_task(self.keep_lease(call, owner))
        journal = dead_letter = blocked = ""
        try:
            trajectory_state = await self.redis.hget(self.keys.trajectory(call.traj_id), "state")
            if trajectory_state:
                result = {"status": trajectory_state}
            elif changed and (not self.recovery or call.remaining <= 0):
                result = {"status": "uncertain_state"}
                blocked = "uncertain_state"
            elif call.remaining <= 0:
                result = {"status": "timeout_in_queue"}
            else:
                backend = None
                try:
                    async with asyncio.timeout(call.remaining):
                        if changed:
                            await self.recovery.recover_interrupted(call, owner)
                        session = await self.get_or_create(call, owner)
                        backend = session["backend"]
                        if not await self.queue.own(call, owner, "bind", session["epoch"]):
                            return
                        waiting = monotonic()
                        async with slot(self.tokens.get(backend), f"{self.name}:{owner}", fence=self.keys.token_fence):
                            if self.tokens.get(backend):
                                record("token_wait", call.call_id, backend, (monotonic() - waiting) * 1000)
                            if self.before_execution:
                                await self.before_execution(call)
                            if not await self.queue.own(call, owner, "begin", session["epoch"]):
                                return
                            changed = True
                            budget = self.recovery.execution_timeout if self.recovery else None
                            async with asyncio.timeout(budget):
                                result = await self.sandboxes.run(backend, session["sandbox_id"], session["ctx_id"],
                                                                  call.code, call.call_id, session["endpoint"])
                            check_execution(result, call.expect_stdout)
                            if self.after_execution:
                                await self.after_execution(call)
                            result.update(backend=backend, recovered=session.get("recovered"))
                            if self.placement:
                                tier = self.placement.capability(backend).isolation
                                result.update(pool=call.pool, tier=tier, upgraded=tier != call.requirement.isolation)
                            if self.recovery:
                                self.recovery.success(backend)
                            digest = result_digest(result)
                            journal = json.dumps({"turn": call.turn, "code": call.code, "digest": digest,
                                                  "expect_stdout": call.expect_stdout})
                except Exception as error:
                    redis_error = isinstance(error, (RedisConnectionError, RedisTimeout))
                    if redis_error:
                        note_redis_error()
                    # Neither a Redis outage nor the call's own deadline (spent waiting for a slot or a token) is
                    # the backend's fault; a slow run ends sooner, at the execution timeout, and still counts.
                    deadline = isinstance(error, TimeoutError) and call.remaining <= 0
                    if self.recovery and backend and not redis_error and not deadline:
                        self.recovery.failure(backend)
                    if changed and (not self.recovery or call.remaining <= 0):
                        blocked = "uncertain_state"
                        result = {"status": blocked}
                    elif int(attempts) >= 3:
                        result = {"status": "infra_error", "attempts": int(attempts)}
                        dead_letter = json.dumps({"call": call.fields(), "error": type(error).__name__})
                        if changed:
                            blocked = "uncertain_state"
                    else:
                        LOGGER.warning("Call %s remains pending after %s: %.200s", call.call_id, type(error).__name__, error)
                        await self.queue.own(call, owner, "retry", type(error).__name__)
                        # Once the call has begun, the next claim recovers it; no live owner to wait for.
                        return "retry" if changed and self.fast_retry else None
            payload = {"call_id": call.call_id, "worker": self.name, **result}
            if not await self.queue.commit(call, message_id, owner, payload, journal=journal,
                                           dead_letter=dead_letter, blocked=blocked):
                LOGGER.warning("Rejected stale commit for %s", call.call_id)
        finally:
            heartbeat.cancel()
            with suppress(asyncio.CancelledError):
                await heartbeat

    async def run(self) -> None:
        while True:
            try:
                batches = await self.redis.xreadgroup(
                    GROUP, self.name, {self.keys.calls_for(pool): ">" for pool in self.pools}, count=1, block=1000,
                )
                for _, messages in batches:
                    for message_id, fields in messages:
                        while await self.process(message_id, fields) == "retry":
                            await asyncio.sleep(0.2)
            except (RedisConnectionError, RedisTimeout):
                note_redis_error()
                await asyncio.sleep(0.5)


def result_digest(result):
    semantic = {key: result.get(key) for key in ("status", "stdout", "stderr", "error")}
    if isinstance(semantic["error"], dict):
        semantic["error"] = {key: value for key, value in semantic["error"].items() if key != "timestamp"}
    return sha256(json.dumps(semantic, sort_keys=True).encode()).hexdigest()
