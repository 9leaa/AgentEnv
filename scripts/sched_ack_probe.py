"""Reproduce execd's KernelAcknowledgmentTimeout on one quiet sandbox and check whether the code ran anyway.

Each call appends its index to `seen` in the kernel and prints it. After a call fails with
KernelAcknowledgmentTimeout the probe asks the kernel for `seen`: if the index is there, the code ran
even though execd reported it unacknowledged. The sandbox is kept until the end so its execd/Jupyter
log can be saved next to the result.

    python scripts/sched_ack_probe.py 127.0.0.1:18093 --calls 2000 --log /path/ack.log > ack.json
"""

import argparse
import asyncio
from datetime import datetime, timedelta, timezone
import json
import os
import subprocess
import time

from code_interpreter import CodeInterpreter, SupportedLanguage
from opensandbox import Sandbox, SandboxManager
from opensandbox.config import ConnectionConfig

IMAGE = "opensandbox/code-interpreter:v1.1.0"
ENTRY = ["/opt/code-interpreter/code-interpreter.sh"]


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


async def main(args):
    config = ConnectionConfig(domain=args.domain, api_key=os.getenv("OPEN_SANDBOX_API_KEY"), disable_metrics=True)
    sandbox = await Sandbox.create(IMAGE, connection_config=config, entrypoint=ENTRY,
                                   metadata={"purpose": "agentenv-ack-probe"},
                                   env=dict(item.split("=", 1) for item in args.env) or None,
                                   timeout=timedelta(minutes=60), ready_timeout=timedelta(seconds=180))
    out = {"sandbox": sandbox.id, "gap_s": args.gap, "env": args.env, "calls": 0, "failures": []}
    try:
        interpreter = await CodeInterpreter.create(sandbox=sandbox)
        ctx = await interpreter.codes.create_context(SupportedLanguage.PYTHON)
        await interpreter.codes.run("seen = []", context=ctx)
        latencies = []
        for index in range(1, args.calls + 1):
            sent, started = utc(), time.monotonic()
            execution = await interpreter.codes.run(f"seen.append({index})\nprint({index})", context=ctx)
            latencies.append(time.monotonic() - started)
            out["calls"] = index
            if execution.error:
                check = await interpreter.codes.run("print(seen[-3:], len(seen))", context=ctx)
                out["failures"].append({
                    "index": index, "sent_utc": sent, "error": execution.error.name,
                    "elapsed_s": round(latencies[-1], 3),
                    "stdout_seen": "".join(m.text for m in execution.logs.stdout).strip(),
                    "kernel_after": "".join(m.text for m in check.logs.stdout).strip(),
                })
                if len(out["failures"]) >= args.max_failures:
                    break
            if args.gap:
                await asyncio.sleep(args.gap)
        latencies.sort()
        out["p50_ms"] = round(latencies[len(latencies) // 2] * 1000, 1)
        out["p99_ms"] = round(latencies[int(len(latencies) * 0.99)] * 1000, 1)
        out["max_ms"] = round(latencies[-1] * 1000, 1)
    finally:
        if args.log and args.docker_host:
            name = f"sandbox-{sandbox.id}"
            with open(args.log, "w") as log:
                subprocess.run(["docker", "--host", args.docker_host, "logs", "--timestamps", name],
                               stdout=log, stderr=subprocess.STDOUT, check=False)
        async with await SandboxManager.create(config) as manager:
            await manager.kill_sandbox(sandbox.id)
        print(json.dumps(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain")
    parser.add_argument("--calls", type=int, default=2000)
    parser.add_argument("--max-failures", type=int, default=5)
    parser.add_argument("--gap", type=float, default=0.0, help="seconds to wait between calls")
    parser.add_argument("--env", action="append", default=[], metavar="KEY=VALUE",
                        help="sandbox environment, e.g. EXECD_JUPYTER_EXECUTE_ACKNOWLEDGMENT_TIMEOUT=1s")
    parser.add_argument("--log", help="write the sandbox's docker log here before it is killed")
    parser.add_argument("--docker-host", help="dockerd socket of the backend, e.g. unix:///run/user/.../docker.sock")
    asyncio.run(main(parser.parse_args()))
