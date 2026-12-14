"""Check that each backend retains Python and filesystem state across calls."""

import argparse
import asyncio
import os
from datetime import timedelta

from code_interpreter import CodeInterpreter, SupportedLanguage
from opensandbox import Sandbox
from opensandbox.config import ConnectionConfig

BACKEND_PORTS = {1: 18091, 2: 18093, 3: 18094}
IMAGE = "opensandbox/code-interpreter:v1.1.0"


async def smoke(backend: int) -> None:
    config = ConnectionConfig(
        domain=f"127.0.0.1:{BACKEND_PORTS[backend]}",
        api_key=os.getenv("OPEN_SANDBOX_API_KEY"),
        request_timeout=timedelta(seconds=60),
        disable_metrics=True,
    )
    sandbox = await Sandbox.create(
        IMAGE,
        connection_config=config,
        entrypoint=["/opt/code-interpreter/code-interpreter.sh"],
        metadata={"purpose": "agentenv-sched-s1"},
        timeout=timedelta(minutes=5),
        ready_timeout=timedelta(seconds=60),
    )
    async with sandbox:
        try:
            async with await CodeInterpreter.create(sandbox=sandbox) as interpreter:
                context = await interpreter.codes.create_context(SupportedLanguage.PYTHON)
                first = await interpreter.codes.run(
                    "from pathlib import Path\n"
                    "x = 1\n"
                    "Path('/tmp/agentenv-sched-s1').write_text(str(x))",
                    context=context,
                )
                if first.error:
                    raise RuntimeError(f"Backend {backend}, first call: {first.error}")
                second = await interpreter.codes.run(
                    "from pathlib import Path\n"
                    "print(x + 1)\n"
                    "print(Path('/tmp/agentenv-sched-s1').read_text())",
                    context=context,
                )
                stdout = " ".join(message.text for message in second.logs.stdout).split()
                if second.error or stdout != ["2", "1"]:
                    raise RuntimeError(f"Backend {backend}, second call: {second.error}, stdout={stdout!r}")
        finally:
            await sandbox.destroy()
    print(f"Backend {backend}: Python=2, file=1, sandbox removed")


async def main(backends: list[int]) -> None:
    for backend in backends:
        await smoke(backend)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", nargs="*", type=int, metavar="BACKEND", help="1, 2, or 3 (default: all)")
    args = parser.parse_args()
    if any(backend not in BACKEND_PORTS for backend in args.backend):
        parser.error("backend must be 1, 2, or 3")
    asyncio.run(main(args.backend or list(BACKEND_PORTS)))
