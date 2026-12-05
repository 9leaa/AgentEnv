import asyncio
import logging
from time import monotonic

import httpx
from redis.exceptions import ConnectionError as RedisConnectionError, TimeoutError as RedisTimeout

from agentenv_sched.queue import GROUP, Queue

LOGGER = logging.getLogger(__name__)


class Reclaimer:
    def __init__(self, worker, *, idle_ms=15_000, interval=2):
        self.worker = worker
        self.idle_ms = idle_ms
        self.interval = interval
        self.trim = Queue.script(worker.redis, "trim")

    async def run(self):
        cursor = "0-0"
        while True:
            messages = []
            try:
                cursor, messages, _ = await self.worker.redis.xautoclaim(
                    self.worker.keys.calls, GROUP, self.worker.name, self.idle_ms, cursor, count=1,
                )
                for message_id, fields in messages:
                    await self.worker.process(message_id, fields)
                if cursor == "0-0":
                    await self.trim(keys=[self.worker.keys.calls], args=[100_000])
            except (RedisConnectionError, RedisTimeout):
                cursor = "0-0"
            if cursor == "0-0" or not messages:
                await asyncio.sleep(self.interval)


class HealthMonitor:
    def __init__(self, sessions, sandboxes, *, interval=1):
        self.sessions = sessions
        self.sandboxes = sandboxes
        self.redis = sessions.redis
        self.keys = sessions.keys
        self.interval = interval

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
        rotate_at = 0.0
        misses = 0
        previous = None
        try:
            while True:
                server_up = await self.probe(client, f"{config.protocol}://{config.domain}/health")
                if server_up and (canary is None or monotonic() >= rotate_at):
                    try:
                        replacement = await self.sandboxes.canary(backend)
                    except Exception as error:
                        rotate_at = monotonic() + 30
                        LOGGER.warning("Cannot start canary for %s: %s", backend, type(error).__name__)
                    else:
                        if canary:
                            await self.redis.hset(self.keys.orphans, canary[0], backend)
                        canary = replacement
                        rotate_at = monotonic() + 600
                execd_up = bool(canary and await self.probe(client, f"{config.protocol}://{canary[1]}/ping"))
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
            if canary:
                await self.redis.hset(self.keys.orphans, canary[0], backend)

    async def collect(self, *, healthy_only=False):
        for sandbox_id, backend in (await self.redis.hgetall(self.keys.orphans)).items():
            if healthy_only and await self.redis.get(self.keys.health(backend)) != "healthy":
                continue
            try:
                await self.sandboxes.destroy(backend, sandbox_id)
            except Exception as error:
                status = getattr(error, "status_code", None) or getattr(getattr(error, "error", None), "status_code", None)
                if status != 404:
                    continue
            await self.redis.hdel(self.keys.orphans, sandbox_id)

    async def collect_forever(self):
        while True:
            try:
                await self.collect(healthy_only=True)
            except (RedisConnectionError, RedisTimeout):
                pass
            await asyncio.sleep(2)

    async def run(self):
        async with httpx.AsyncClient(timeout=0.7, trust_env=False) as client, asyncio.TaskGroup() as tasks:
            for backend, config in self.sandboxes.configs.items():
                tasks.create_task(self.watch(client, backend, config))
            tasks.create_task(self.collect_forever())
