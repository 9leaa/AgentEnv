"""亮点④（OpenSandbox 级）：同一个 docker-gv 上，runc / runsc / runsc-kvm 三种 server 配置下的
建沙箱 → 首条命令 → 删除耗时。先顺序跑 --reps 次，再并发建 --burst 个跑 --bursts 轮。

用法：.venv-osb/bin/python scripts/iso_osb_bench.py --port 18092 --label runsc-kvm --out artifacts/iso/osb
"""
import argparse
import asyncio
import json
import time
from datetime import timedelta
from pathlib import Path

from opensandbox import Sandbox
from opensandbox.config import ConnectionConfig
from opensandbox.models.execd import RunCommandOpts


async def one(config, label, phase):
    rec, sb = {"label": label, "phase": phase}, None
    try:
        t = time.monotonic()
        sb = await Sandbox.create("python:3.12-slim", connection_config=config,
                                  timeout=timedelta(minutes=5), ready_timeout=timedelta(seconds=60),
                                  metadata={"owner": "agentenv", "exp": "iso-osb"})
        rec["create_s"] = time.monotonic() - t
        t = time.monotonic()
        ex = await sb.commands.run("cat /proc/version", opts=RunCommandOpts(timeout=timedelta(seconds=10)))
        rec["first_cmd_s"] = time.monotonic() - t
        rec["kernel"] = "".join(m.text for m in ex.logs.stdout)[:30]
    except Exception as e:  # 记下失败，不中断整轮
        rec["error"] = f"{type(e).__name__}: {e}"[:200]
    finally:
        if sb is not None:
            t = time.monotonic()
            try:
                await sb.destroy()
                rec["destroy_s"] = time.monotonic() - t
            except Exception as e:
                rec["destroy_error"] = str(e)[:200]
    return rec


async def main(a):
    config = ConnectionConfig(domain=f"127.0.0.1:{a.port}", protocol="http")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"{a.label}.jsonl").open("w") as f:
        await one(config, a.label, "warmup")
        for _ in range(a.reps):
            r = await one(config, a.label, "seq")
            f.write(json.dumps(r) + "\n")
            print(json.dumps(r), flush=True)
        for b in range(a.bursts):
            t = time.monotonic()
            rs = await asyncio.gather(*(one(config, a.label, f"burst{a.burst}") for _ in range(a.burst)))
            wall = time.monotonic() - t
            for r in rs:
                r["burst_wall_s"] = wall
                r["burst_idx"] = b
                f.write(json.dumps(r) + "\n")
                print(json.dumps(r), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="18092")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--burst", type=int, default=8)
    ap.add_argument("--bursts", type=int, default=3)
    asyncio.run(main(ap.parse_args()))
