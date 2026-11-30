import asyncio
import time
from datetime import timedelta

from opensandbox import Sandbox
from opensandbox.config import ConnectionConfig
from opensandbox.models.execd import RunCommandOpts
from opensandbox.exceptions import SandboxException

# D9 在服务器上跑：server 默认监听 127.0.0.1:18090（被占用就改这里）
CONFIG = ConnectionConfig(domain="127.0.0.1:18090", protocol="http")
IMAGE = "python:3.12-slim"   # 沙箱镜像，自带 python3


class Timer:
    """记录每一步耗时，单位毫秒"""
    def __init__(self):
        self.marks = {}

    def step(self, name, t0):
        self.marks[name] = round((time.monotonic() - t0) * 1000, 1)


async def hello_once():
    t = Timer()

    sandbox = None
    ok = False
    try:
        t0 = time.monotonic()
        sandbox = await Sandbox.create(
            IMAGE,
            connection_config = CONFIG,
            timeout=timedelta(minutes=5),
            ready_timeout=timedelta(seconds=60),
            metadata={"owner": "agentenv"},
        )
        t.step("create", t0)
        t0 = time.monotonic()
        execution = await sandbox.commands.run(
            "python3 -c 'print(1+1)'",
            opts=RunCommandOpts(timeout=timedelta(seconds=10)),
        )
        t.step("run", t0)

        stdout = "".join(m.text for m in execution.logs.stdout)
        print("exit_code =", execution.exit_code, "stdout = ", repr(stdout))
        ok = (execution.exit_code == 0 and stdout.strip() == "2")

    except SandboxException as e:
        print(f"沙箱错误：[{e.error.code}] {e.error.message}  request_id={e.request_id}")
    except Exception as e:
        print(f"其他错误：{type(e).__name__}: {e}")
    finally:
        if sandbox is not None:
            t0 = time.monotonic()
            await sandbox.destroy()
            t.step("destroy", t0)
        print("耗时(ms):", t.marks)

    return ok, t.marks

import statistics
import sys

async def main(n):
    results = []
    for i in range(n):
        ok, marks = await hello_once()
        results.append((ok, marks))
        print(f"[{i + 1}/{n}] ok={ok} {marks}")

    good = [m for ok, m in results if ok]
    print(f"\n成功 {len(good)}/{n}")

    for key in ("create", "run", "destroy"):
        vals = [m[key] for m in good if key in m]
        if vals:
            print(f"{key:8s} p50={statistics.median(vals):8.1f} ms  max={max(vals):8.1f} ms")

if __name__ == "__main__":
    n = int(sys.argv[1] if len(sys.argv) > 1 else 5)
    asyncio.run(main(n))