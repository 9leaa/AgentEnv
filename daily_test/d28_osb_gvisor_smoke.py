"""亮点3 gVisor 冒烟：在 18092（runsc）上建沙箱 → print(1) + /proc/version → 删除"""
import asyncio, sys, time
from datetime import timedelta
from opensandbox import Sandbox
from opensandbox.config import ConnectionConfig
from opensandbox.models.execd import RunCommandOpts

PORT = sys.argv[1] if len(sys.argv) > 1 else "18092"
CONFIG = ConnectionConfig(domain=f"127.0.0.1:{PORT}", protocol="http")

async def main():
    sb, marks = None, {}
    try:
        t0 = time.monotonic()
        sb = await Sandbox.create("python:3.12-slim", connection_config=CONFIG,
                                  timeout=timedelta(minutes=5), ready_timeout=timedelta(seconds=60),
                                  metadata={"owner": "agentenv", "exp": "d28-gvisor-smoke"})
        marks["create"] = round((time.monotonic() - t0) * 1000, 1)
        for cmd in ["python3 -c 'print(1)'", "cat /proc/version"]:
            t0 = time.monotonic()
            ex = await sb.commands.run(cmd, opts=RunCommandOpts(timeout=timedelta(seconds=10)))
            marks[cmd[:12]] = round((time.monotonic() - t0) * 1000, 1)
            print(repr(cmd), "exit_code =", ex.exit_code, "stdout =", repr("".join(m.text for m in ex.logs.stdout)))
    finally:
        if sb is not None:
            t0 = time.monotonic(); await sb.destroy(); marks["destroy"] = round((time.monotonic() - t0) * 1000, 1)
        print("耗时(ms):", marks)

asyncio.run(main())
