"""How often does a trivial cell hang on runc vs gVisor? (12-09 pools demo: 4/333 on gVisor, 0/320 on runc.)

For each backend, opens --sessions sandboxes through the scheduler's Sandboxes (same image, execd setting
and recorder as training) and runs --calls cells in each, one after another, all backends at once. A cell
that takes longer than --hang-s is a hang; the cell is abandoned at --timeout-s and the session moves on
to its next cell (execd may then answer "session is busy", which Sandboxes.execute_when_free waits out).
Prints one JSON line per backend: calls, hangs, timeouts, errors, p50/p99 seconds.
"""

import argparse
import asyncio
import json
import os
import time
from collections import Counter
from statistics import median

from agentenv_sched.sandbox import Sandboxes

DOMAINS = {"r1": "127.0.0.1:18101", "r2": "127.0.0.1:18102", "g1": "127.0.0.1:18103", "g2": "127.0.0.1:18104"}


async def session(sandboxes, backend, index, args, stats):
    sandbox_id, ctx, endpoint = await sandboxes.create(backend, f"stall-{backend}-{index}:0")
    try:
        for turn in range(1, args.calls + 1):
            code = ("acc = 0\n" if turn == 1 else "") + f"acc = (acc * 31 + {turn}) % 2**31\nprint(acc)"
            started = time.monotonic()
            try:
                async with asyncio.timeout(args.timeout_s):
                    result = await sandboxes.run(backend, sandbox_id, ctx, code, f"stall-{backend}-{index}:{turn}",
                                                 endpoint)
                outcome = result["status"]
            except TimeoutError:
                outcome = "timeout"
            except Exception as error:
                outcome = type(error).__name__
            elapsed = time.monotonic() - started
            stats[backend]["s"].append(elapsed)
            stats[backend]["outcome"][outcome] += 1
            if elapsed > args.hang_s:
                stats[backend]["hangs"].append([index, turn, round(elapsed, 1), outcome])
    finally:
        await sandboxes.destroy(backend, sandbox_id)


async def main(args):
    sandboxes = Sandboxes({b: DOMAINS[b] for b in args.backend}, os.getenv("OPEN_SANDBOX_API_KEY"), "stall-probe")
    stats = {b: {"s": [], "outcome": Counter(), "hangs": []} for b in args.backend}
    started = time.monotonic()
    results = await asyncio.gather(*(session(sandboxes, b, i, args, stats)
                                     for b in args.backend for i in range(args.sessions)), return_exceptions=True)
    failed = [repr(r)[:200] for r in results if isinstance(r, BaseException)]
    for backend, data in stats.items():
        ordered = sorted(data["s"])
        print(json.dumps({
            "backend": backend, "calls": len(ordered), "hangs": len(data["hangs"]), "hang_list": data["hangs"],
            "outcomes": dict(data["outcome"]),
            "p50_s": round(median(ordered), 3) if ordered else None,
            "p99_s": round(ordered[int(0.99 * (len(ordered) - 1))], 3) if ordered else None,
        }), flush=True)
    print(json.dumps({"wall_s": round(time.monotonic() - started, 1), "session_failures": failed}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", action="append", required=True, choices=list(DOMAINS))
    parser.add_argument("--sessions", type=int, default=8, help="sandboxes per backend")
    parser.add_argument("--calls", type=int, default=250, help="cells per sandbox")
    parser.add_argument("--hang-s", type=float, default=10.0)
    parser.add_argument("--timeout-s", type=float, default=30.0)
    asyncio.run(main(parser.parse_args()))
