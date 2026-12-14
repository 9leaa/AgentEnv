import asyncio
import json
import logging
from contextlib import suppress
from time import monotonic, time

import httpx
from redis.exceptions import ConnectionError as RedisConnectionError, TimeoutError as RedisTimeout

from agentenv_sched.queue import GROUP, Queue
from agentenv_sched.slots import note_redis_error

LOGGER = logging.getLogger(__name__)


class Reclaimer:
    """Picks up calls whose owner stopped (lease idle) or gave them back for a retry.

    With concurrency > 1 it claims up to that many at once and processes them in parallel: after a
    Redis failover many calls come back together, and handling them one by one pushed the last ones
    past their deadline (E4 with tokens, 12-09).
    """

    def __init__(self, worker, *, idle_ms=15_000, interval=2, concurrency=1):
        self.worker = worker
        self.idle_ms = idle_ms
        self.interval = interval
        self.concurrency = concurrency
        self.trim = Queue.script(worker.redis, "trim")

    async def run(self):
        streams = [self.worker.keys.calls_for(pool) for pool in self.worker.pools]
        cursors = dict.fromkeys(streams, "0-0")
        while True:
            busy = False
            for stream in streams:
                messages = []
                try:
                    cursors[stream], messages, _ = await self.worker.redis.xautoclaim(
                        stream, GROUP, self.worker.name, self.idle_ms, cursors[stream], count=self.concurrency,
                    )
                    await asyncio.gather(*(self.worker.process(message_id, fields) for message_id, fields in messages))
                    if cursors[stream] == "0-0":
                        await self.trim(keys=[stream], args=[100_000])
                except (RedisConnectionError, RedisTimeout):
                    cursors[stream] = "0-0"
                busy |= cursors[stream] != "0-0" and bool(messages)
            if not busy:
                await asyncio.sleep(self.interval)


class HealthMonitor:
    def __init__(self, sessions, sandboxes, *, interval=1, probe_timeout=0.7):
        self.sessions = sessions
        self.sandboxes = sandboxes
        self.redis = sessions.redis
        self.keys = sessions.keys
        self.interval = interval
        # Seconds one /health or canary /ping may take. 12-09 smoke (group A, no faults): with load ~20 on
        # 406 the 0.7 s default flapped backends between healthy, degraded, suspect and dead, so calls found
        # no healthy backend (40 of 64 sessions lost in one step) and live sessions were fenced.
        self.probe_timeout = probe_timeout

    async def probe(self, client, url):
        try:
            return (await client.get(url)).is_success
        except httpx.HTTPError:
            return False

    async def fence_backend(self, backend):
        prefix = f"{self.keys.prefix}:sess:"
        async for key in self.redis.scan_iter(match=f"{prefix}*"):
            if await self.redis.type(key) != "hash":
                continue
            session = await self.redis.hgetall(key)
            if session.get("backend") == backend and session.get("state") == "Active":
                await self.sessions.transition(key.removeprefix(prefix), "fence", session["epoch"], "execd_unreachable")

    async def watch(self, client, backend, config):
        canary = None
        rotation = None  # the next canary, started in the background
        rotate_at = 0.0
        misses = 0
        previous = None
        try:
            while True:
                server_up = await self.probe(client, f"{config.protocol}://{config.domain}/health")
                # 12-12: the canary was created inline. Its create waits for a live slot, and meanwhile the
                # health key (3 s TTL) expired, so every 10 min the whole pool had no backend to reserve. Now
                # the old canary is probed and the key refreshed until the new one is ready.
                if server_up and rotation is None and (canary is None or monotonic() >= rotate_at):
                    rotation = asyncio.create_task(self.sandboxes.canary(backend))
                if rotation is not None and rotation.done():
                    try:
                        replacement = rotation.result()
                    except Exception as error:
                        rotate_at = monotonic() + 30
                        LOGGER.warning("Cannot start canary for %s: %s", backend, type(error).__name__)
                    else:
                        if canary:
                            await self.redis.hset(self.keys.orphans, canary[0], backend)
                        canary = replacement
                        rotate_at = monotonic() + 600
                    rotation = None
                execd_up = bool(canary and await self.probe(client, f"{config.protocol}://{canary[1]}/ping"))
                if canary is None and rotation is not None:  # the first canary is still starting
                    state = "suspect"
                else:
                    misses = 0 if execd_up else misses + 1
                    state = ("healthy" if server_up else "degraded") if execd_up else "suspect"
                    if misses >= 3:
                        state = "dead"
                try:
                    await self.redis.set(self.keys.health(backend), state, px=max(3000, int(self.interval * 3000)))
                    if state == "dead":
                        await self.fence_backend(backend)
                        if canary:
                            await self.redis.hset(self.keys.orphans, canary[0], backend)
                            canary = None
                except (RedisConnectionError, RedisTimeout):
                    await asyncio.sleep(self.interval)
                    continue
                if state != previous:
                    LOGGER.info("Backend %s health: %s", backend, state)
                    previous = state
                await asyncio.sleep(self.interval)
        finally:
            if rotation is not None:
                rotation.cancel()
                with suppress(BaseException):
                    started = await rotation
                    await self.redis.hset(self.keys.orphans, started[0], backend)
            if canary:
                await self.redis.hset(self.keys.orphans, canary[0], backend)

    # Kills in flight per backend. 12-11: one at a time, a kill took 11 s on average under load (g1 server
    # log), so the sandboxes of a finished step were still alive while the next step created its own.
    COLLECT_CONCURRENCY = 8

    async def collect(self, *, healthy_only=False):
        orphans = await self.redis.hgetall(self.keys.orphans)
        backends = set(orphans.values())
        if healthy_only:
            backends = {b for b in backends if await self.redis.get(self.keys.health(b)) == "healthy"}
        slots = {backend: asyncio.Semaphore(self.COLLECT_CONCURRENCY) for backend in backends}

        async def one(sandbox_id, backend):
            async with slots[backend]:
                try:
                    await self.sandboxes.destroy(backend, sandbox_id)
                except Exception as error:
                    status = getattr(error, "status_code", None) or getattr(getattr(error, "error", None), "status_code", None)
                    if status != 404:
                        return
                await self.redis.hdel(self.keys.orphans, sandbox_id)

        await asyncio.gather(*(one(sandbox_id, backend) for sandbox_id, backend in orphans.items()
                               if backend in backends), return_exceptions=True)

    async def collect_forever(self):
        while True:
            try:
                await self.collect(healthy_only=True)
            except (RedisConnectionError, RedisTimeout):
                pass
            await asyncio.sleep(2)

    async def run(self):
        async with httpx.AsyncClient(timeout=self.probe_timeout, trust_env=False) as client, asyncio.TaskGroup() as tasks:
            for backend, config in self.sandboxes.configs.items():
                tasks.create_task(self.watch(client, backend, config))
            tasks.create_task(self.collect_forever())


class SparePool:
    """Ready sandboxes kept on each healthy backend for recovery, so recovery skips the 4-5 s create.

    Each backend's spares are a Redis list of {sandbox_id, ctx_id, endpoint, created_s}. A spare older
    than max_age_s is retired (OpenSandbox ends idle sandboxes after their timeout). drain() hands every
    spare to the orphan table at shutdown; a spare left by a crashed process ends at its sandbox timeout.
    """

    def __init__(self, sessions, sandboxes, *, size=1, max_age_s=300, interval=1, yield_to_creates=True):
        self.redis = sessions.redis
        self.keys = sessions.keys
        self.sandboxes = sandboxes
        self.size = size
        self.max_age_s = max_age_s
        self.interval = interval
        self.yield_to_creates = yield_to_creates

    async def take(self, backend):
        while encoded := await self.redis.lpop(self.keys.spares(backend)):
            spare = json.loads(encoded)
            if time() - spare["created_s"] < self.max_age_s:
                return spare["sandbox_id"], spare["ctx_id"], spare["endpoint"]
            await self.redis.hset(self.keys.orphans, spare["sandbox_id"], backend)
        return None

    async def fill(self, backend):
        if await self.redis.get(self.keys.health(backend)) != "healthy":
            return
        oldest = await self.redis.lindex(self.keys.spares(backend), 0)
        if oldest and time() - json.loads(oldest)["created_s"] >= self.max_age_s:
            await self.take(backend)  # retires it (and any other expired one at the head)
        if await self.redis.llen(self.keys.spares(backend)) >= self.size:
            return
        # Session creates come first: a spare built during a burst of first turns delays them
        # (12-09 report, regression table: first turn 70 s -> up to 112 s with spares).
        if self.yield_to_creates and await self.redis.zcount(self.keys.creating(backend), int(time() * 1000), "+inf"):
            return
        sandbox_id, ctx_id, endpoint = await self.sandboxes.create(backend, f"spare-{backend}")
        await self.redis.rpush(self.keys.spares(backend), json.dumps(
            {"sandbox_id": sandbox_id, "ctx_id": ctx_id, "endpoint": endpoint, "created_s": time()}))

    async def drain(self):
        for backend in self.sandboxes.configs:
            while encoded := await self.redis.lpop(self.keys.spares(backend)):
                await self.redis.hset(self.keys.orphans, json.loads(encoded)["sandbox_id"], backend)

    async def run(self):
        while True:
            for backend in self.sandboxes.configs:
                try:
                    await self.fill(backend)
                except (RedisConnectionError, RedisTimeout):
                    pass
                except Exception as error:
                    LOGGER.warning("Cannot add a spare on %s: %s", backend, type(error).__name__)
            await asyncio.sleep(self.interval)


class MasterWatch:
    """Fence token handout for cooldown_ms whenever the Redis master changes (its run_id differs).

    After a failover the new master may lack the newest tokens. Executions holding those tokens keep
    running, so for a while the set undercounts. Holding back new tokens for at least the longest
    execution lets them finish first (12-09 report, D, amplified window).
    """

    def __init__(self, redis, keys, cooldown_ms, *, interval=0.1):
        self.redis = redis
        self.keys = keys
        self.cooldown_ms = cooldown_ms
        self.interval = interval
        self.changes = []

    async def run(self):
        seen = None
        while True:
            try:
                run_id = (await self.redis.info("server"))["run_id"]
                if seen and run_id != seen:
                    note_redis_error()
                    await self.redis.set(self.keys.token_fence, run_id, px=self.cooldown_ms)
                    self.changes.append(run_id)
                    LOGGER.warning("Redis master changed; no new tokens for %d ms", self.cooldown_ms)
                seen = run_id
            except (RedisConnectionError, RedisTimeout):
                note_redis_error()
            await asyncio.sleep(self.interval)
