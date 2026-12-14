"""Run concurrent sequential-turn trajectories through Redis and OpenSandbox."""

import argparse
import asyncio
from collections import Counter
import json
import logging
import os
import time
from uuid import uuid4

import redis.asyncio as redis

from agentenv_sched.client import Call, Client, now_ms
from agentenv_sched.controller import HealthMonitor, Reclaimer
from agentenv_sched.keys import Keys
from agentenv_sched.ring import HashRing
from agentenv_sched.recovery import Recovery
from agentenv_sched.sandbox import Sandboxes
from agentenv_sched.sessions import Sessions
from agentenv_sched.worker import GROUP, Worker, ensure_group

DOMAINS = {"1": "127.0.0.1:18091", "2": "127.0.0.1:18093", "3": "127.0.0.1:18094"}


async def trajectory(client: Client, traj_id: str, n_turns: int, timeout: float) -> dict:
    acc = 0
    workers = set()
    backends = set()
    for turn in range(1, n_turns + 1):
        code = ("acc = 0\n" if turn == 1 else "") + f"acc = (acc * 31 + {turn}) % 2**31\nprint(acc)"
        result = await client.submit(Call(traj_id, turn, code, now_ms() + int(timeout * 1000), expect_stdout=True))
        acc = (acc * 31 + turn) % 2**31
        if result["status"] != "ok" or result["stdout"].strip() != str(acc):
            raise RuntimeError(f"{traj_id}, turn {turn}: expected {acc}, got {result}")
        workers.add(result["worker"])
        backends.add(result["backend"])
    if len(backends) != 1:
        raise RuntimeError(f"{traj_id} changed backends: {backends}")
    return {"backend": backends.pop(), "workers": workers, "final": acc}


async def cleanup(sessions: Sessions, sandboxes: Sandboxes, traj_ids: list[str]) -> None:
    async def close(traj_id: str) -> None:
        session = await sessions.get(traj_id)
        if session.get("sandbox_id"):
            await sandboxes.destroy(session["backend"], session["sandbox_id"])
        await sessions.release(traj_id)

    results = await asyncio.gather(*(close(traj) for traj in traj_ids), return_exceptions=True)
    errors = [result for result in results if isinstance(result, Exception)]
    if errors:
        raise ExceptionGroup("sandbox cleanup failed", errors)
    if await sessions.redis.exists(sessions.keys.loads):
        raise RuntimeError("backend load counter still present after cleanup")
    owned_keys = [key async for key in sessions.redis.scan_iter(match=f"{sessions.keys.prefix}:*")]
    if owned_keys:
        await sessions.redis.unlink(*owned_keys)


async def main(args: argparse.Namespace) -> None:
    run_id = uuid4().hex
    keys = Keys(f"agentenv:sched:smoke:{run_id}")
    url = os.getenv("AGENTENV_SCHED_REDIS_URL", "redis://127.0.0.1:6390/0")
    domains = {backend: DOMAINS[backend] for backend in args.backends}
    sandboxes = Sandboxes(domains, os.getenv("OPEN_SANDBOX_API_KEY"), run_id)
    traj_ids = [f"trajectory-{i}" for i in range(args.trajectories)]
    async with (
        redis.from_url(url, decode_responses=True) as connection,
        redis.from_url(url, decode_responses=True, socket_timeout=None) as wait_connection,
    ):
        sessions = Sessions(connection, keys, HashRing(domains))
        recovery = Recovery(sessions, sandboxes, execution_timeout=args.execution_timeout) if args.recover else None
        monitor = HealthMonitor(sessions, sandboxes) if recovery else None
        client = Client(connection, wait_connection, keys, backlog_limit=max(32, args.trajectories))
        await ensure_group(connection, keys)
        print(f"Run {run_id}: {args.trajectories} trajectories × {args.turns} turns", flush=True)
        started = time.monotonic()
        try:
            async with asyncio.TaskGroup() as worker_group:
                if monitor:
                    monitor_task = worker_group.create_task(monitor.run())
                    async with asyncio.timeout(70):
                        while len(await recovery.eligible()) < len(domains):
                            await asyncio.sleep(0.2)
                workers = [
                    worker_group.create_task(Worker(connection, keys, sessions, sandboxes, f"worker-{i + 1}",
                                                    recovery=recovery).run())
                    for i in range(args.workers)
                ]
                workers.append(worker_group.create_task(
                    Reclaimer(Worker(connection, keys, sessions, sandboxes, "reclaimer", recovery=recovery)).run()
                ))
                try:
                    async with asyncio.TaskGroup() as load_group:
                        tasks = [
                            load_group.create_task(trajectory(client, traj, args.turns, args.timeout))
                            for traj in traj_ids
                        ]
                finally:
                    for worker in workers:
                        worker.cancel()
                    if monitor:
                        monitor_task.cancel()
            elapsed = time.monotonic() - started
            results = [task.result() for task in tasks]
            pending = (await connection.xpending(keys.calls, GROUP))["pending"]
            entries = await connection.xlen(keys.calls)
            if pending or entries != args.trajectories * args.turns:
                raise RuntimeError(f"unexpected stream accounting: pending={pending}, entries={entries}")
            summary = {
                "trajectories_passed": len(results),
                "calls_checked": entries,
                "backend_loads": dict(sorted(Counter(result["backend"] for result in results).items())),
                "cross_worker_trajectories": sum(len(result["workers"]) > 1 for result in results),
                "final_values": sorted({result["final"] for result in results}),
                "pending": pending,
                "elapsed_seconds": round(elapsed, 2),
            }
        finally:
            if monitor:
                await monitor.collect()
            await cleanup(sessions, sandboxes, traj_ids)
        print(json.dumps(summary, indent=2))
        print("Sandbox cleanup and Redis namespace cleanup complete")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectories", type=int, default=16)
    parser.add_argument("--turns", type=int, default=6)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--backends", nargs="+", choices=DOMAINS, default=list(DOMAINS))
    parser.add_argument("--recover", action="store_true")
    parser.add_argument("--execution-timeout", type=float, default=30)
    parser.add_argument("--timeout", type=float, default=120, help="per-turn deadline in seconds")
    parser.add_argument("--timings", action="store_true", help="log queue and sandbox timings")
    options = parser.parse_args()
    if min(options.trajectories, options.turns, options.workers, options.timeout) <= 0:
        parser.error("all load settings must be positive")
    if options.timings:
        logging.getLogger("agentenv_sched.timing").setLevel(logging.INFO)
    asyncio.run(main(options))
