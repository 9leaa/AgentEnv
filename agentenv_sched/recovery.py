import asyncio
import json
import logging

from agentenv_sched.breaker import Breaker
from agentenv_sched.sandbox import check_execution
from agentenv_sched.slots import slot
from agentenv_sched.worker import result_digest

LOGGER = logging.getLogger(__name__)


class Recovery:
    def __init__(self, sessions, sandboxes, *, execution_timeout=30, supervised=True, tokens=None, spares=None,
                 placement=None):
        self.sessions = sessions
        self.sandboxes = sandboxes
        self.redis = sessions.redis
        self.keys = sessions.keys
        self.execution_timeout = execution_timeout
        self.supervised = supervised
        self.breakers = {backend: Breaker() for backend in sandboxes.configs}
        self.tokens = tokens or {}
        self.spares = spares
        self.placement = placement

    async def eligible(self):
        names = list(self.breakers)
        statuses = await self.redis.mget(*(self.keys.health(name) for name in names))
        return [name for name, status in zip(names, statuses)
                if (status == "healthy" or not self.supervised) and self.breakers[name].available()]

    def success(self, backend):
        self.breakers[backend].record(False)

    def failure(self, backend):
        breaker = self.breakers[backend]
        was_open = not breaker.available()
        breaker.record(True)
        if not was_open and not breaker.available():
            LOGGER.warning("Breaker open on %s for 5 s", backend)

    async def recover_interrupted(self, call, owner):
        if await self.redis.get(self.keys.inflight(call.call_id)) != owner:
            raise RuntimeError("execution lease lost")
        session = await self.sessions.get(call.traj_id)
        if session["state"] == "Active":
            await self.sessions.transition(call.traj_id, "fence", session["epoch"], "execution_unconfirmed")

    async def ready(self, call, session, owner):
        status = await self.redis.get(self.keys.health(session["backend"])) if session.get("backend") else None
        if session["state"] == "Active" and status == "dead":
            await self.sessions.transition(call.traj_id, "fence", session["epoch"], "execd_unreachable")
            session = await self.sessions.get(call.traj_id)
        if session["state"] != "Recovering":
            return session

        options = await self.eligible()
        if self.placement:  # recovery stays in the trajectory's pool (or a stronger tier it allows)
            options, _ = self.placement.candidates(call.requirement, options)
        old = session["backend"]
        healthy = [name for name in options if name != old] or options
        loads = {name: int(load) for name, load in (await self.redis.hgetall(self.keys.loads)).items()}
        backend = self.sessions.ring.pick(call.traj_id, loads, healthy)
        if backend is None:
            raise RuntimeError(f"no healthy recovery backend in pool {call.pool}")
        spare = await self.spares.take(backend) if self.spares else None
        try:
            sandbox_id, ctx_id, endpoint = spare or await self.sandboxes.create(backend, call.call_id)
        except Exception:
            self.failure(backend)
            raise
        try:
            records = await self.redis.lrange(self.keys.journal(call.traj_id), 0, -1)
            match = True
            # Replay runs on the new backend too, so it holds one of that backend's tokens.
            async with slot(self.tokens.get(backend), f"recovery:{owner}", fence=self.keys.token_fence):
                for encoded in records:
                    row = json.loads(encoded)
                    async with asyncio.timeout(self.execution_timeout):
                        replayed = await self.sandboxes.run(backend, sandbox_id, ctx_id, row["code"], call.call_id,
                                                            endpoint)
                    check_execution(replayed, row.get("expect_stdout", False))
                    match = match and result_digest(replayed) == row["digest"]
            recovered = "exact" if match and session.get("recovered") != "divergent" else "divergent"
            if not await self.sessions.transition(call.traj_id, "restore", session["epoch"], backend,
                                                  sandbox_id, ctx_id, recovered, endpoint, owner, call_id=call.call_id):
                raise RuntimeError("recovery epoch changed")
        except BaseException:
            await self.redis.hset(self.keys.orphans, sandbox_id, backend)
            raise
        LOGGER.info("Recovered %s from %s onto %s as %s (%s)%s", call.traj_id, old, backend, recovered,
                    session.get("recovery_reason"), " on a spare" if spare else "")
        return await self.sessions.get(call.traj_id)
