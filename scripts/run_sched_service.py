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
from agentenv_sched.live import LiveCap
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
        pool_workers = {pool: int(count) for pool, count in (item.split("=", 1) for item in args.pool_workers)}
        pools = tuple(dict.fromkeys([*args.pool, *pool_workers])) or (DEFAULT_POOL,)
        # Worker groups: with --pool-workers each pool gets its own workers and its own reclaimer, so a
        # pool whose tokens are exhausted cannot hold the workers of another (M3, 12-09: runc p50 6.27 s
        # shared vs 0.36 s with workers per pool). Without it, --workers serve every pool together.
        groups = ([((pool,), count) for pool, count in pool_workers.items()] if pool_workers
                  else [(pools, args.workers)])
        sessions = Sessions(redis, keys, HashRing(domains))
        run_label = sha256(args.prefix.encode()).hexdigest()[:32]
        live_limits = {backend: int(limit) for backend, limit in (item.split("=", 1) for item in args.live_limit)}
        live = LiveCap(redis, keys, live_limits) if live_limits else None
        sandboxes = Sandboxes(domains, os.getenv("OPEN_SANDBOX_API_KEY"), run_label, create_limit=args.create_limit,
                              request_timeout_s=args.request_timeout, ready_timeout_s=args.ready_timeout,
                              cell_limit_s=args.cell_limit, live=live)
        tokens = {backend: GlobalTokens(redis, keys.tokens(backend), int(limit))
                  for backend, limit in (item.split("=", 1) for item in args.token_limit)}
        spares = SparePool(sessions, sandboxes, size=args.spares) if args.spares else None
        recovery = Recovery(sessions, sandboxes, execution_timeout=args.execution_timeout, tokens=tokens,
                            spares=spares, placement=placement)
        monitor = HealthMonitor(sessions, sandboxes, probe_timeout=args.probe_timeout)
        await ensure_group(redis, keys, pools)
        try:
            async with asyncio.TaskGroup() as tasks:
                if args.monitor:
                    tasks.create_task(monitor.run())
                if spares:
                    tasks.create_task(spares.run())
                for served, count in groups:
                    tag = "+".join(served) if pool_workers else ""

                    def worker(name):
                        return Worker(redis, keys, sessions, sandboxes, f"{args.name}{tag and '-' + tag}-{name}",
                                      recovery=recovery if args.recover else None, tokens=tokens,
                                      placement=placement, pools=served)
                    if args.role in ("all", "reclaimer"):
                        tasks.create_task(Reclaimer(worker("reclaimer"), concurrency=args.reclaim_concurrency).run())
                    if args.role in ("all", "worker"):
                        for index in range(count):
                            tasks.create_task(worker(str(index)).run())
        finally:
            if spares:
                await spares.drain()
            if args.monitor:
                await monitor.collect()
            await sandboxes.aclose_reapers()  # finish the orphan checks of failed creates


async def serve(args):
    service = asyncio.create_task(run(args))
    loop = asyncio.get_running_loop()
    for signum in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(signum, service.cancel)
    with suppress(asyncio.CancelledError):
        await service


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s:%(name)s:%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--redis-url", default=os.getenv("AGENTENV_SCHED_REDIS_URL", "redis://127.0.0.1:6390/0"))
    parser.add_argument("--prefix", default=os.getenv("AGENTENV_SCHED_PREFIX", "agentenv:sched"))
    parser.add_argument("--backend", action="append", required=True, help="backend ID=host:port")
    parser.add_argument("--capability", action="append", default=[], metavar="ID:SPEC",
                        help="isolation of backend ID, e.g. g1:iso=gvisor,platform=kvm,net=0,lim=0 (default runc)")
    parser.add_argument("--pool", action="append", default=[],
                        help="isolation pool whose stream the workers read, e.g. runc+lim, gvisor (default runc)")
    parser.add_argument("--pool-workers", action="append", default=[], metavar="POOL=N",
                        help="N workers (and one reclaimer) that serve only POOL; replaces --workers")
    parser.add_argument("--token-limit", action="append", default=[], metavar="ID=N",
                        help="cap concurrent executions on backend ID at N across all workers")
    parser.add_argument("--reclaim-concurrency", type=int, default=1, help="calls the Reclaimer handles at once")
    parser.add_argument("--spares", type=int, default=0, help="ready sandboxes kept per backend for recovery")
    parser.add_argument("--request-timeout", type=float, default=0,
                        help="OpenSandbox SDK HTTP timeout in seconds (0 = SDK default, 30 s)")
    parser.add_argument("--cell-limit", type=int, default=0,
                        help="seconds a call's code may run before the kernel stops it with TimeoutError (0 = no limit)")
    parser.add_argument("--probe-timeout", type=float, default=0.7,
                        help="seconds one health probe (server /health, canary /ping) may take")
    parser.add_argument("--ready-timeout", type=float, default=60,
                        help="seconds a new sandbox may take to pass its health check")
    parser.add_argument("--create-limit", type=int, default=0,
                        help="sandbox creates in flight per backend in this process (0 = no cap)")
    parser.add_argument("--live-limit", action="append", default=[], metavar="ID=N",
                        help="sandboxes that may exist at once on backend ID, across all processes (default no cap)")
    parser.add_argument("--workers", default=2, type=int)
    parser.add_argument("--recover", action="store_true")
    parser.add_argument("--execution-timeout", type=float, default=30)
    parser.add_argument("--role", choices=("all", "reclaimer", "worker"), default="all")
    parser.add_argument("--name", default="sched")
    parser.add_argument("--no-monitor", dest="monitor", action="store_false",
                        help="skip the health monitor (a second worker-only process beside one that has it)")
    asyncio.run(serve(parser.parse_args()))
