"""Create one sandbox on an OpenSandbox backend, run stateful turns, then delete it.

Usage: OPEN_SANDBOX_API_KEY=... python probe_backend.py 127.0.0.1:18095 [--turns 20]
Prints the raw get_endpoint(44772) JSON, per-turn latency and p50, and always deletes the sandbox.
"""

import argparse
import asyncio
import os
from statistics import median
import time

from code_interpreter import CodeInterpreter, SupportedLanguage
from code_interpreter.adapters.factory import AdapterFactory
from opensandbox import Sandbox, SandboxManager
from opensandbox.config import ConnectionConfig
from opensandbox.models.sandboxes import SandboxEndpoint
from datetime import timedelta

IMAGE = "opensandbox/code-interpreter:v1.1.0"


async def main(args):
    config = ConnectionConfig(domain=args.domain, api_key=os.getenv("OPEN_SANDBOX_API_KEY"), disable_metrics=True)
    started = time.monotonic()
    sandbox = await Sandbox.create(
        IMAGE,
        connection_config=config,
        entrypoint=["/opt/code-interpreter/code-interpreter.sh"],
        metadata={"purpose": "agentenv-dual-probe"},
        timeout=timedelta(minutes=10),
        ready_timeout=timedelta(seconds=120),
    )
    print(f"sandbox {sandbox.id} created in {time.monotonic() - started:.2f}s")
    try:
        async with sandbox:
            endpoint = await sandbox.get_endpoint(44772)
            print("endpoint raw:", endpoint.model_dump_json())
            async with await CodeInterpreter.create(sandbox=sandbox) as interpreter:
                ctx = await interpreter.codes.create_context(SupportedLanguage.PYTHON)
            # Same path as agentenv_sched.sandbox.Sandboxes.run: direct to the endpoint.
            target = SandboxEndpoint.model_validate_json(endpoint.model_dump_json())
            codes = AdapterFactory(config).create_code_execution_service(target)
            latencies, outputs = [], []
            try:
                for turn in range(args.turns):
                    code = ("x = 1\n" if turn == 0 else "x += 1\n") + "print(x)"
                    t0 = time.monotonic()
                    execution = await codes.run(code, context=ctx)
                    latencies.append(time.monotonic() - t0)
                    outputs.append("".join(m.text for m in execution.logs.stdout).strip())
                    if execution.error:
                        print("error:", execution.error)
            finally:
                await codes.aclose()
            expected = [str(i + 1) for i in range(args.turns)]
            print("outputs:", " ".join(outputs), "| exact:", outputs == expected)
            print("latency ms:", " ".join(f"{x * 1000:.0f}" for x in latencies))
            print(f"p50 {median(latencies) * 1000:.1f} ms | p50 excl. first {median(latencies[1:]) * 1000:.1f} ms")
    finally:
        manager = await SandboxManager.create(config)
        async with manager:
            await manager.kill_sandbox(sandbox.id)
        print(f"sandbox {sandbox.id} deleted")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("domain")
    parser.add_argument("--turns", type=int, default=20)
    asyncio.run(main(parser.parse_args()))
