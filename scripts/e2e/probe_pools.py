"""CPU check of the end-to-end scheduler layout: one two-turn trajectory per pool (write a file, read it back).

Usage: python probe_pools.py REDIS_URL PREFIX     (services from run_e2e.sh must be running)
Prints one JSON line per pool with each turn's status, backend and wall time.
"""
import asyncio
import json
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
        result = await client.submit(Call(traj, turn, code, now_ms() + 90_000, req=req))
        session = await sessions.redis.hgetall(f"{sessions.keys.prefix}:sess:{traj}")
        out.append({"status": result["status"], "stdout": (result.get("stdout") or "").strip(),
                    "backend": session.get("backend"), "s": round(time.monotonic() - started, 2)})
    await sessions.transition(traj, "close")
    return {"pool": req or "runc", "turns": out}


async def main(url, prefix):
    redis, waiter = Redis.from_url(url, decode_responses=True), Redis.from_url(url, decode_responses=True)
    keys = Keys(prefix)
    client, sessions = Client(redis, waiter, keys, 64), Sessions(redis, keys, HashRing([]))
    for line in await asyncio.gather(*(one(client, sessions, req) for req in ("", "gvisor", "microvm"))):
        print(json.dumps(line))


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:3]))
