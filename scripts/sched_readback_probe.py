"""Run many calls through Sandboxes.run on one real sandbox and check every result, readbacks included.

Each call appends its index in the kernel and prints the new length, so a call that ran twice or not
at all shows up as a wrong output (and in the final length).

    python scripts/sched_readback_probe.py 127.0.0.1:18094 --calls 600 > readback.json
"""

import argparse
import asyncio
import json
import logging
import os
import time

from agentenv_sched.sandbox import ExecutionUnconfirmed, Sandboxes


async def main(args):
    sandboxes = Sandboxes({"b": args.domain}, os.getenv("OPEN_SANDBOX_API_KEY"), "readback-probe")
    sandbox_id, ctx_id, endpoint = await sandboxes.create("b", "probe")
    out = {"calls": args.calls, "readbacks": 0, "unconfirmed": 0, "wrong": 0, "slow_s": []}
    try:
        await sandboxes.run("b", sandbox_id, ctx_id, "seen = []\nprint(0)", "probe:0", endpoint)
        expected = 0
        for index in range(1, args.calls + 1):
            started = time.monotonic()
            try:
                result = await sandboxes.run("b", sandbox_id, ctx_id, f"seen.append({index})\nprint(len(seen))",
                                             f"probe:{index}", endpoint)
            except ExecutionUnconfirmed as error:
                out["unconfirmed"] += 1
                out.setdefault("unconfirmed_detail", []).append([index, str(error)])
                result = await sandboxes.run("b", sandbox_id, ctx_id, "print(len(seen))", f"check:{index}", endpoint)
                expected = int(result["stdout"])  # resync on what the kernel really holds
                continue
            seconds = time.monotonic() - started
            if seconds > 1:
                out["slow_s"].append(round(seconds, 2))
            expected += 1
            out["readbacks"] += result.get("readback") == "recorded"
            if result["stdout"].strip() != str(expected):
                out["wrong"] += 1
                out.setdefault("wrong_detail", []).append([index, result["stdout"], expected])
        final = await sandboxes.run("b", sandbox_id, ctx_id, "print(len(seen), len(set(seen)))", "final", endpoint)
        out["final_len_unique"] = final["stdout"].split()
    finally:
        await sandboxes.destroy("b", sandbox_id)
        print(json.dumps(out))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain")
    parser.add_argument("--calls", type=int, default=600)
    asyncio.run(main(parser.parse_args()))
