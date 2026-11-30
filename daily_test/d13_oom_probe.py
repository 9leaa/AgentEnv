"""D13：确认 OOM 故障真的是 cgroup OOM killer 杀的，以及 execd 怎么报。
同一个 256Mi 沙箱里：看 memory.max → 跑分配 512MB 的代码 → 再看 memory.events 的 oom_kill 计数和 execd 是否还活着。
用法：source .env.osb; PYTHONPATH=. third_party/verl/.venv/bin/python daily_test/d13_oom_probe.py [domain] [limit]"""
import asyncio, sys, time
from datetime import timedelta
from opensandbox import Sandbox
from opensandbox.config import ConnectionConfig
from opensandbox.models.execd import RunCommandOpts
from agentenv_bench.faults import oom_code


async def run(sb, cmd):
    t0 = time.monotonic()
    ex = await sb.commands.run(cmd, opts=RunCommandOpts(timeout=timedelta(seconds=10)))
    dt = time.monotonic() - t0
    out = " | ".join(m.text.strip() for m in ex.logs.stdout)
    err = "".join(m.text for m in ex.logs.stderr).strip()
    print(f"[{dt:.2f}s] $ {cmd[:70]}\n  exit={ex.exit_code} error={ex.error!r}\n  stdout={out[:300]!r} stderr={err[-200:]!r}")


async def main():
    domain = sys.argv[1] if len(sys.argv) > 1 else "127.0.0.1:18091"
    limit = sys.argv[2] if len(sys.argv) > 2 else "256Mi"
    sb = await Sandbox.create("python:3.12-slim", connection_config=ConnectionConfig(domain=domain, protocol="http"),
                              timeout=timedelta(seconds=120), metadata={"owner": "agentenv"},
                              env={"EXECD_API_GRACE_SHUTDOWN": "50ms"}, resource={"cpu": "1", "memory": limit})
    try:
        await run(sb, "cat /sys/fs/cgroup/memory.max /sys/fs/cgroup/memory.current /sys/fs/cgroup/memory.swap.max; grep oom /sys/fs/cgroup/memory.events")
        code = oom_code(512).replace("'", '"')
        await run(sb, f"python3 -c '{code}'")
        await run(sb, "grep oom /sys/fs/cgroup/memory.events; cat /sys/fs/cgroup/memory.swap.peak 2>/dev/null || cat /sys/fs/cgroup/memory.swap.current; echo execd-alive")
        await run(sb, "python3 -c 'x = b\"\\x01\" * (100 << 20); print(len(x))'")   # 100MB 在上限内应该成功
    finally:
        await sb.destroy()

asyncio.run(main())
