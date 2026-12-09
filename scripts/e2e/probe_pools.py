"""CPU check of the end-to-end scheduler layout: one two-turn trajectory per pool (write a file, read it back).

Usage: python probe_pools.py REDIS_URL PREFIX [N]   (services from run_e2e.sh must be running)
Without N: one trajectory per pool, one JSON line each. With N: a capacity check, N trajectories at once
in the training mix (60% gVisor, 30% runc, 10% microVM), then one JSON summary line: per-pool success,
first-turn (session create) p50/p90 and the peak number of sandbox containers on the private daemon.
"""
import asyncio
import json
import os
import subprocess
import sys
import time
from uuid import uuid4

from redis.asyncio import Redis

from agentenv_sched.client import Call, Client, now_ms
from agentenv_sched.keys import Keys
from agentenv_sched.ring import HashRing
from agentenv_sched.sessions import Sessions

TURNS = ("open('p.txt', 'w').write('41')", "print(int(open('p.txt').read()) + 1)")


async def one(client, sessions, req):
    traj, out = f"probe-{req or 'runc'}-{uuid4().hex[:8]}", []
    for turn, code in enumerate(TURNS, 1):
        started = time.monotonic()
        result = await client.submit(Call(traj, turn, code, now_ms() + 600_000, req=req))
        session = await sessions.redis.hgetall(f"{sessions.keys.prefix}:sess:{traj}")
        out.append({"status": result["status"], "stdout": (result.get("stdout") or "").strip(),
                    "backend": session.get("backend"), "s": round(time.monotonic() - started, 2)})
    await sessions.transition(traj, "close")
    return {"pool": req or "runc", "turns": out}


def containers():
    env = {**os.environ, "DOCKER_HOST": "unix:///run/docker-agentenv.sock"}
    out = subprocess.run(["docker", "ps", "-q", "--filter", "label=opensandbox.io/id"], capture_output=True,
                         text=True, env=env).stdout
    return len(out.split())


async def watch(peak):
    while True:
        peak[0] = max(peak[0], await asyncio.to_thread(containers))
        await asyncio.sleep(2)


def pct(values, q):
    values = sorted(values)
    return round(values[min(len(values) - 1, int(q * len(values)))], 1) if values else None


async def main(url, prefix, n=None):
    redis, waiter = Redis.from_url(url, decode_responses=True), Redis.from_url(url, decode_responses=True)
    keys = Keys(prefix)
    client, sessions = Client(redis, waiter, keys, 1024), Sessions(redis, keys, HashRing([]))
    if n is None:
        for line in await asyncio.gather(*(one(client, sessions, req) for req in ("", "gvisor", "microvm"))):
            print(json.dumps(line))
        return
    n = int(n)
    mix = ["microvm" if i % 10 == 9 else ("gvisor" if i % 10 < 6 else "") for i in range(n)]
    peak = [0]
    watcher = asyncio.create_task(watch(peak))
    started = time.monotonic()
    lines = await asyncio.gather(*(one(client, sessions, req) for req in mix))
    wall = time.monotonic() - started
    watcher.cancel()
    pools = {}
    for line in lines:
        pool = pools.setdefault(line["pool"], {"n": 0, "ok": 0, "first_s": []})
        pool["n"] += 1
        pool["ok"] += all(t["status"] == "ok" for t in line["turns"]) and line["turns"][1]["stdout"] == "42"
        pool["first_s"].append(line["turns"][0]["s"])
    summary = {"n": n, "wall_s": round(wall, 1), "peak_containers": peak[0], "load1": os.getloadavg()[0]}
    for name, pool in pools.items():
        summary[name] = {"ok": f"{pool['ok']}/{pool['n']}", "first_p50": pct(pool["first_s"], 0.5),
                         "first_p90": pct(pool["first_s"], 0.9)}
    print(json.dumps(summary))


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:4]))
