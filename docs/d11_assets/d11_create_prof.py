import asyncio
import json
import sys
import time
from datetime import timedelta

from opensandbox import Sandbox
from opensandbox.config import ConnectionConfig

CONN = ConnectionConfig(domain="127.0.0.1:18090", protocol="http")
OUT = sys.argv[1]
LEVELS = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [1, 2, 4, 8]
ROUNDS = int(sys.argv[3]) if len(sys.argv) > 3 else 5

async def create_one(c, r):
    w0 = time.time()
    t0 = time.monotonic()
    sb = await Sandbox.create("python:3.12-slim", connection_config=CONN, timeout=timedelta(seconds=300), metadata={"owner": "agentenv"})
    return sb, {"c": c, "round": r, "id": sb.id, "create_s": round(time.monotonic() - t0, 3), "wall_start": w0}

async def one_round(c, r, f):
    sbs = []
    try:
        res = await asyncio.gather(*[create_one(c, r) for _ in range(c)], return_exceptions=True)
        for x in res:
            if isinstance(x, BaseException):
                print(f" c={c} r={r} create 失败: {x!r}")
                continue

            sb, rec = x
            sbs.append(sb)
            f.write(json.dumps(rec) + "\n")
            print(f"c={c} round={r} create_s={rec['create_s']}", flush=True)
    finally:
        await asyncio.gather(*[sb.destroy() for sb in sbs], return_exceptions=True)


async def main():
    with open(OUT, "w") as f:
        for c in LEVELS:
            for r in range(ROUNDS):
                await one_round(c, r, f)

asyncio.run(main())
