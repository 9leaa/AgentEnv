"""Isolation-pool demos M1-M4 (docs/2026-12-09-多隔离等级后端设计.md §6) on the private rootful dockerd.

Backends come from scripts/pools/osb.sh: r1, r2 runc; g1 gVisor systrap; g2 gVisor KVM. Each trajectory
runs a 6-turn accumulator whose value the driver checks, so a lost or replayed turn shows up as a wrong
value. Every result records the backend, its tier and whether the call left its pool.

  M1  mixed batch: half runc+lim, half gvisor; every call correct and on its own tier.
  M2  pool fault: stop g1 after turn 3; its trajectories move to g2 only, runc trajectories stay put.
  M3  interference: gVisor work is slow and token-capped; runc p50 with one shared stream and shared
      workers vs one stream and its own workers per pool.
  S3  M3's load against a running scheduler service (the service decides the worker layout).
  M4  pool down: stop g1 and g2; gVisor trajectories fail inside their pool, never on runc.
  M5  three pools: runc / gVisor / microVM (k1, Kata) thirds, each pool with its own workers; every call
      correct and on its own tier.
  M6  microVM pool down: stop k1 after turn 2; microVM trajectories fail inside their pool (no runc or
      gVisor fallback, since they do not allow upgrade and nothing is stronger), the other pools stay correct.
"""

import argparse
import asyncio
import json
import logging
import os
import subprocess
import time
from collections import Counter
from contextlib import AsyncExitStack
from statistics import median
from uuid import uuid4

from redis.asyncio import Redis

from agentenv_layer.tokens import GlobalTokens
from agentenv_sched.client import Call, Client, now_ms
from agentenv_sched.controller import HealthMonitor, Reclaimer
from agentenv_sched.keys import Keys
from agentenv_sched.pools import Capability, Placement, Requirement
from agentenv_sched.recovery import Recovery
from agentenv_sched.ring import HashRing
from agentenv_sched.sandbox import Sandboxes
from agentenv_sched.sessions import Sessions
from agentenv_sched.worker import Worker, ensure_group

DOMAINS = {"r1": "127.0.0.1:18101", "r2": "127.0.0.1:18102", "g1": "127.0.0.1:18103", "g2": "127.0.0.1:18104"}
CAPS = {"r1": "iso=runc,lim=1", "r2": "iso=runc,lim=1",
        "g1": "iso=gvisor,platform=systrap,lim=1", "g2": "iso=gvisor,platform=kvm,lim=1"}
RUNC, GVISOR = Requirement("runc", limits=True), Requirement("gvisor", limits=True)
MICROVM = Requirement("microvm", limits=True)
# M5/M6 add k1 (Kata, scripts/pools/osb.sh start k1); M1-M4 keep the four backends above
DOMAINS3 = {**DOMAINS, "k1": "127.0.0.1:18105"}
CAPS3 = {**CAPS, "k1": "iso=microvm,lim=1"}
OSB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pools/osb.sh")
LOGGER = logging.getLogger("pools-demo")


def osb(action, *ids):
    out = subprocess.run(["bash", OSB, action, *ids], capture_output=True, text=True, timeout=180)
    LOGGER.info("osb %s %s: %s", action, " ".join(ids), out.stdout.strip().replace("\n", "; "))


class SharedKeys(Keys):
    """The pre-pool layout: one stream for every requirement."""

    def calls_for(self, pool):
        return self.calls


class Trial:
    def __init__(self, args, redis, waiter, *, shared_stream=False, tokens=None, prefix=None,
                 domains=DOMAINS, caps=CAPS, pools=(RUNC.pool, GVISOR.pool)):
        self.args = args
        self.domains, self.pools = domains, pools
        self.redis = redis
        self.keys = (SharedKeys if shared_stream else Keys)(prefix or f"agentenv:sched:pools:{uuid4().hex}")
        self.placement = Placement({b: Capability.parse(s) for b, s in caps.items()})
        self.sandboxes = Sandboxes(domains, os.getenv("OPEN_SANDBOX_API_KEY"), self.keys.prefix.split(":")[-1])
        self.sessions = Sessions(redis, self.keys, HashRing(domains))
        self.tokens = {b: GlobalTokens(redis, self.keys.tokens(b), n) for b, n in (tokens or {}).items()}
        self.recovery = Recovery(self.sessions, self.sandboxes, execution_timeout=args.execution_timeout, tokens=self.tokens,
                                 placement=self.placement)
        self.monitor = HealthMonitor(self.sessions, self.sandboxes)
        self.client = Client(redis, waiter, self.keys, backlog_limit=64)
        self.expected, self.rows, self.created = {}, [], []
        create = self.sandboxes.create

        async def counted(backend, call_id):
            self.created.append((call_id.rsplit(":", 1)[0], backend))
            return await create(backend, call_id)
        self.sandboxes.create = counted

    def worker(self, name, pools):
        return Worker(self.redis, self.keys, self.sessions, self.sandboxes, name, recovery=self.recovery,
                      tokens=self.tokens, placement=self.placement, pools=pools)

    def tasks(self, layout):
        """layout: [(name, pools)], plus one reclaimer over every pool."""
        every = self.pools
        return [*(self.worker(name, pools).run() for name, pools in layout),
                Reclaimer(self.worker("reclaim", every), idle_ms=5000, concurrency=4).run(),
                self.monitor.run()]

    async def turn(self, traj, req, number, work=""):
        code = ("acc = 0\n" if number == 1 else "") + work + f"acc = (acc * 31 + {number}) % 2**31\nprint(acc)"
        started = time.monotonic()
        res = await self.client.submit(Call(traj, number, code, now_ms() + self.args.deadline_s * 1000,
                                            expect_stdout=True, req=req.encode()))
        want = (self.expected.get(traj, 0) * 31 + number) % 2**31
        ok = res.get("status") == "ok" and res.get("stdout", "").strip() == str(want)
        if ok:
            self.expected[traj] = want
        self.rows.append({"traj": traj, "pool": req.pool, "turn": number, "ok": ok, "status": res.get("status"),
                          "backend": res.get("backend"), "tier": res.get("tier"), "upgraded": res.get("upgraded"),
                          "recovered": res.get("recovered"), "s": round(time.monotonic() - started, 3)})
        return ok

    async def turns(self, trajs, numbers, work=None, delay=None):
        """delay: {pool: seconds} before that pool's calls are submitted in each turn."""
        async def one(traj, req, number):
            await asyncio.sleep((delay or {}).get(req.pool, 0))
            return await self.turn(traj, req, number, (work or {}).get(req.pool, ""))
        for number in numbers:
            await asyncio.gather(*(one(t, r, number) for t, r in trajs.items()))

    async def close(self, trajs):
        for traj in trajs:
            session = await self.sessions.get(traj) or {}
            if session.get("sandbox_id"):
                try:
                    await self.sandboxes.destroy(session["backend"], session["sandbox_id"])
                except Exception:
                    pass
            await self.sessions.transition(traj, "close")
        await self.monitor.collect()

    async def healthy(self, backends, timeout=90):
        for _ in range(timeout):
            states = await self.redis.mget(*(self.keys.health(b) for b in backends))
            if all(s == "healthy" for s in states):
                return
            await asyncio.sleep(1)
        raise RuntimeError(f"backends not healthy: {dict(zip(backends, states))}")

    def summary(self, name, trajs, **extra):
        by_pool = {}
        for pool in self.pools:
            rows = [r for r in self.rows if r["pool"] == pool]
            by_pool[pool] = {
                "calls": len(rows), "correct": sum(r["ok"] for r in rows),
                "status": dict(Counter(r["status"] for r in rows)),
                "backends": dict(Counter(r["backend"] for r in rows if r["backend"])),
                "off_tier": sum(1 for r in rows if r["tier"] and r["tier"] != pool.split("+")[0]),
                "p50_s": median(r["s"] for r in rows) if rows else None,
            }
        created = Counter((trajs[t].pool, b) for t, b in self.created if t in trajs)
        return {"scenario": name, "pools": by_pool,
                "sandboxes_created": {f"{p}@{b}": n for (p, b), n in sorted(created.items())}, **extra}


def batch(n):
    return {**{f"r-{i}": RUNC for i in range(n // 2)}, **{f"g-{i}": GVISOR for i in range(n - n // 2)}}


async def run_tasks(trial, layout, body):
    tasks = [asyncio.create_task(t) for t in trial.tasks(layout)]
    try:
        return await body()
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await trial.monitor.collect()  # the canaries the cancelled monitor handed to the orphan list
        await trial.sandboxes.aclose_reapers()  # let the checks for failed creates finish their kills


async def m1(args, redis, waiter):
    trial = Trial(args, redis, waiter)
    await ensure_group(redis, trial.keys, (RUNC.pool, GVISOR.pool))
    trajs = batch(args.trajectories)
    shared = [(f"w{i}", (RUNC.pool, GVISOR.pool)) for i in range(args.workers)]

    async def body():
        await trial.healthy(list(DOMAINS))
        await trial.turns(trajs, range(1, 7))
        await trial.close(trajs)
    await run_tasks(trial, shared, body)
    return trial.summary("M1", trajs)


async def m2(args, redis, waiter):
    trial = Trial(args, redis, waiter)
    await ensure_group(redis, trial.keys, (RUNC.pool, GVISOR.pool))
    trajs = batch(args.trajectories)
    shared = [(f"w{i}", (RUNC.pool, GVISOR.pool)) for i in range(args.workers)]

    async def body():
        await trial.healthy(list(DOMAINS))
        await trial.turns(trajs, range(1, 4))
        before = {t: (await trial.sessions.get(t))["backend"] for t in trajs}
        await asyncio.to_thread(osb, "stop", "g1")
        await trial.turns(trajs, range(4, 7))
        after = {t: (await trial.sessions.get(t))["backend"] for t in trajs}
        await trial.close(trajs)
        moved = Counter(f"{before[t]}->{after[t]}" for t in trajs if before[t] != after[t])
        runc_moved = sum(1 for t in trajs if trajs[t] is RUNC and before[t] != after[t])
        return {"on_g1_before": sum(1 for b in before.values() if b == "g1"), "moved": dict(moved),
                "runc_moved": runc_moved}
    try:
        extra = await run_tasks(trial, shared, body)
    finally:
        await asyncio.to_thread(osb, "start", "g1")
    return trial.summary("M2", trajs, **extra)


async def m3(args, redis, waiter):
    """gVisor turns sleep and hold a token (1 per gVisor backend); runc turns are instant.

    In each turn the gVisor calls are submitted first and the runc calls 0.3 s later, so with a shared
    stream the runc calls queue behind gVisor calls whose workers wait for a token.
    """
    work = {GVISOR.pool: f"import time; time.sleep({args.slow_s})\n"}
    results = {}
    for layout_name in ("shared", "per_pool"):
        trial = Trial(args, redis, waiter, shared_stream=layout_name == "shared", tokens={"g1": 1, "g2": 1})
        await ensure_group(redis, trial.keys, (RUNC.pool, GVISOR.pool))
        trajs = {**{f"r-{i}": RUNC for i in range(args.m3_runc)}, **{f"g-{i}": GVISOR for i in range(args.m3_gvisor)}}
        half = args.workers // 2
        layout = ([(f"w{i}", (RUNC.pool, GVISOR.pool)) for i in range(args.workers)] if layout_name == "shared" else
                  [(f"r{i}", (RUNC.pool,)) for i in range(half)] + [(f"g{i}", (GVISOR.pool,)) for i in range(half)])

        async def body():
            await trial.healthy(list(DOMAINS))
            await trial.turns(trajs, [1])  # create sessions outside the measurement
            trial.rows.clear()
            await trial.turns(trajs, range(2, 5), work, delay={RUNC.pool: 0.3})
            await trial.close(trajs)
        await run_tasks(trial, layout, body)
        results[layout_name] = trial.summary(f"M3-{layout_name}", trajs)
    return {"scenario": "M3", "workers": args.workers, "slow_s": args.slow_s, **results}


async def s3(args, redis, waiter):
    """M3's load against a running run_sched_service.py (--prefix); the service owns workers and tokens."""
    work = {GVISOR.pool: f"import time; time.sleep({args.slow_s})\n"}
    trial = Trial(args, redis, waiter, prefix=args.prefix)
    trajs = {**{f"r-{i}": RUNC for i in range(args.m3_runc)}, **{f"g-{i}": GVISOR for i in range(args.m3_gvisor)}}
    trajs = {f"{t}-{uuid4().hex[:6]}": r for t, r in trajs.items()}
    await trial.healthy(list(DOMAINS))
    await trial.turns(trajs, [1])
    trial.rows.clear()
    await trial.turns(trajs, range(2, 5), work, delay={RUNC.pool: 0.3})
    await trial.close(trajs)
    return {"scenario": "S3", "label": args.label, **trial.summary("S3", trajs)}


async def m4(args, redis, waiter):
    trial = Trial(args, redis, waiter)
    await ensure_group(redis, trial.keys, (RUNC.pool, GVISOR.pool))
    trajs = batch(args.trajectories)
    shared = [(f"w{i}", (RUNC.pool, GVISOR.pool)) for i in range(args.workers)]

    async def body():
        await trial.healthy(list(DOMAINS))
        await trial.turns(trajs, range(1, 3))
        await asyncio.to_thread(osb, "stop", "g1", "g2")
        await trial.turns(trajs, range(3, 5))
        await trial.close(trajs)
    try:
        await run_tasks(trial, shared, body)
    finally:
        await asyncio.to_thread(osb, "start", "g1", "g2")
    return trial.summary("M4", trajs)


def batch3(n):
    third = n // 3
    return {**{f"r-{i}": RUNC for i in range(third)}, **{f"g-{i}": GVISOR for i in range(third)},
            **{f"k-{i}": MICROVM for i in range(n - 2 * third)}}


def three_pool_trial(args, redis, waiter):
    pools = (RUNC.pool, GVISOR.pool, MICROVM.pool)
    trial = Trial(args, redis, waiter, domains=DOMAINS3, caps=CAPS3, pools=pools)
    per_pool = max(1, args.workers // 2)
    layout = [(f"{pool.split('+')[0][0]}{i}", (pool,)) for pool in pools for i in range(per_pool)]
    return trial, pools, layout


async def m5(args, redis, waiter):
    trial, pools, layout = three_pool_trial(args, redis, waiter)
    await ensure_group(redis, trial.keys, pools)
    trajs = batch3(args.trajectories)

    async def body():
        await trial.healthy(list(DOMAINS3))
        await trial.turns(trajs, range(1, 7))
        await trial.close(trajs)
    await run_tasks(trial, layout, body)
    return trial.summary("M5", trajs, workers_per_pool=len(layout) // len(pools))


async def m6(args, redis, waiter):
    trial, pools, layout = three_pool_trial(args, redis, waiter)
    await ensure_group(redis, trial.keys, pools)
    trajs = batch3(args.trajectories)

    async def body():
        await trial.healthy(list(DOMAINS3))
        await trial.turns(trajs, range(1, 3))
        await asyncio.to_thread(osb, "stop", "k1")
        await trial.turns(trajs, range(3, 5))
        await trial.close(trajs)
    try:
        await run_tasks(trial, layout, body)
    finally:
        await asyncio.to_thread(osb, "start", "k1")
    return trial.summary("M6", trajs, workers_per_pool=len(layout) // len(pools))


async def main(args):
    async with AsyncExitStack() as stack:
        redis = await stack.enter_async_context(Redis.from_url(args.redis_url, decode_responses=True))
        waiter = await stack.enter_async_context(
            Redis.from_url(args.redis_url, decode_responses=True, socket_timeout=None))
        for name in args.scenario:
            result = await {"M1": m1, "M2": m2, "M3": m3, "M4": m4, "S3": s3, "M5": m5, "M6": m6}[name](
                args, redis, waiter)
            print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    LOGGER.setLevel(logging.INFO)
    logging.getLogger("agentenv_sched.controller").setLevel(logging.INFO)
    logging.getLogger("agentenv_sched.timing").setLevel(logging.INFO)  # phase lines (create, context_init, run)
    logging.getLogger("agentenv_sched.sandbox").setLevel(logging.INFO)  # orphan kills after failed creates
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--redis-url", default=os.getenv("AGENTENV_SCHED_REDIS_URL", "redis://127.0.0.1:6390/0"))
    parser.add_argument("--scenario", nargs="+", default=["M1", "M2", "M3", "M4"], choices=["M1", "M2", "M3", "M4", "S3", "M5", "M6"])
    parser.add_argument("--trajectories", type=int, default=24)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--deadline-s", type=int, default=120)
    parser.add_argument("--execution-timeout", type=float, default=30, help="same default as run_sched_service.py")
    parser.add_argument("--slow-s", type=float, default=2.0, help="M3: seconds each gVisor turn sleeps")
    parser.add_argument("--m3-runc", type=int, default=8)
    parser.add_argument("--m3-gvisor", type=int, default=8)
    parser.add_argument("--prefix", help="S3: Redis prefix of the running scheduler service")
    parser.add_argument("--label", default="", help="S3: name of the service layout, copied to the output")
    asyncio.run(main(parser.parse_args()))
