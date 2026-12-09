"""Run the stateful OpenSandbox scheduler on a dedicated Redis namespace."""

import argparse
import asyncio
import logging
import os
import signal
from contextlib import suppress
from hashlib import sha256

from redis.asyncio import Redis

from agentenv_layer.tokens import GlobalTokens
from agentenv_sched.controller import HealthMonitor, Reclaimer, SparePool
from agentenv_sched.keys import Keys
from agentenv_sched.pools import DEFAULT_POOL, Capability, Placement
from agentenv_sched.recovery import Recovery
from agentenv_sched.ring import HashRing
from agentenv_sched.sandbox import Sandboxes
from agentenv_sched.sessions import Sessions
from agentenv_sched.worker import Worker, ensure_group


async def run(args):
    async with Redis.from_url(args.redis_url, decode_responses=True) as redis:
        keys = Keys(args.prefix)
        domains = dict(item.split("=", 1) for item in args.backend)
        capabilities = {backend: Capability.parse(spec)
                        for backend, spec in (item.split(":", 1) for item in args.capability)}
        placement = Placement(capabilities) if capabilities else None
        pools = tuple(args.pool) or (DEFAULT_POOL,)
        sessions = Sessions(redis, keys, HashRing(domains))
        run_label = sha256(args.prefix.encode()).hexdigest()[:32]
        sandboxes = Sandboxes(domains, os.getenv("OPEN_SANDBOX_API_KEY"), run_label)
        tokens = {backend: GlobalTokens(redis, keys.tokens(backend), int(limit))
                  for backend, limit in (item.split("=", 1) for item in args.token_limit)}
        spares = SparePool(sessions, sandboxes, size=args.spares) if args.spares else None
        recovery = Recovery(sessions, sandboxes, execution_timeout=args.execution_timeout, tokens=tokens,
                            spares=spares, placement=placement)
        monitor = HealthMonitor(sessions, sandboxes)
        await ensure_group(redis, keys, pools)
        try:
            async with asyncio.TaskGroup() as tasks:
                tasks.create_task(monitor.run())
                if spares:
                    tasks.create_task(spares.run())
                if args.role in ("all", "reclaimer"):
                    worker = Worker(redis, keys, sessions, sandboxes, f"{args.name}-reclaimer",
                                    recovery=recovery if args.recover else None, tokens=tokens,
                                    placement=placement, pools=pools)
                    tasks.create_task(Reclaimer(worker, concurrency=args.reclaim_concurrency).run())
                if args.role in ("all", "worker"):
                    for index in range(args.workers):
                        worker = Worker(redis, keys, sessions, sandboxes, f"{args.name}-{index}",
                                        recovery=recovery if args.recover else None, tokens=tokens,
                                        placement=placement, pools=pools)
                        tasks.create_task(worker.run())
        finally:
            if spares:
                await spares.drain()
            await monitor.collect()


async def serve(args):
    service = asyncio.create_task(run(args))
    loop = asyncio.get_running_loop()
    for signum in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(signum, service.cancel)
    with suppress(asyncio.CancelledError):
        await service


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--redis-url", default=os.getenv("AGENTENV_SCHED_REDIS_URL", "redis://127.0.0.1:6390/0"))
    parser.add_argument("--prefix", default=os.getenv("AGENTENV_SCHED_PREFIX", "agentenv:sched"))
    parser.add_argument("--backend", action="append", required=True, help="backend ID=host:port")
    parser.add_argument("--capability", action="append", default=[], metavar="ID:SPEC",
                        help="isolation of backend ID, e.g. g1:iso=gvisor,platform=kvm,net=0,lim=0 (default runc)")
    parser.add_argument("--pool", action="append", default=[],
                        help="isolation pool whose stream the workers read, e.g. runc+lim, gvisor (default runc)")
    parser.add_argument("--token-limit", action="append", default=[], metavar="ID=N",
                        help="cap concurrent executions on backend ID at N across all workers")
    parser.add_argument("--reclaim-concurrency", type=int, default=1, help="calls the Reclaimer handles at once")
    parser.add_argument("--spares", type=int, default=0, help="ready sandboxes kept per backend for recovery")
    parser.add_argument("--workers", default=2, type=int)
    parser.add_argument("--recover", action="store_true")
    parser.add_argument("--execution-timeout", type=float, default=30)
    parser.add_argument("--role", choices=("all", "reclaimer", "worker"), default="all")
    parser.add_argument("--name", default="sched")
    asyncio.run(serve(parser.parse_args()))
