"""D13 补实验 P3b：OOM 时 swap 开 / 关对照（只动自己的沙箱容器）。
每轮建两个 128Mi 沙箱：on = OSB 默认（Docker memory-swap = 2×memory，即另有 128 MiB swap）；
off = 建好后对容器 `docker update --memory 128m --memory-swap 128m`（swap = 0）。
两个沙箱都跑同一段分配 512 MB 的代码（execd 超时 10 s，让它自然被杀），记录 run_s、exit、oom_kill、swap.max、swap.peak。
沙箱 metadata owner=agentenv-probe，不会被 run_bench 的残留检查/清理碰到；本脚本 finally 里自己 destroy。
用法：source .env.osb; PYTHONPATH=. third_party/verl/.venv/bin/python daily_test/d13_oom_swap_ctrl.py 127.0.0.1:18091 8"""
import asyncio, json, os, subprocess, sys, time
from datetime import timedelta
from opensandbox import Sandbox
from opensandbox.config import ConnectionConfig
from opensandbox.models.execd import RunCommandOpts
from agentenv_bench.faults import oom_code
from agentenv_tools.opensandbox_code_tool import parse_oom_kill, join_lines, wrap_code

DH = dict(os.environ, DOCKER_HOST="unix:///run/user/%d/docker.sock" % os.getuid())


def docker(*args):
    return subprocess.run(["docker", *args], capture_output=True, text=True, env=DH)


async def cat(sb, path):
    ex = await sb.commands.run(f"cat {path}", opts=RunCommandOpts(timeout=timedelta(seconds=5)))
    return join_lines(ex.logs.stdout).strip()


async def one(domain, variant):
    sb = await Sandbox.create("python:3.12-slim", connection_config=ConnectionConfig(domain=domain, protocol="http"),
                              timeout=timedelta(seconds=180), metadata={"owner": "agentenv-probe"},
                              env={"EXECD_API_GRACE_SHUTDOWN": "50ms"}, resource={"cpu": "1", "memory": "128Mi"})
    rec = {"variant": variant, "sandbox_id": sb.id}
    try:
        if variant == "off":
            name = docker("ps", "-q", "--filter", f"label=opensandbox.io/id={sb.id}").stdout.split()
            r = docker("update", "--memory", "128m", "--memory-swap", "128m", *name)
            rec["docker_update"] = (r.returncode, (r.stderr or r.stdout).strip()[:200], len(name))
        rec["swap_max"] = await cat(sb, "/sys/fs/cgroup/memory.swap.max")
        rec["mem_max"] = await cat(sb, "/sys/fs/cgroup/memory.max")
        t0 = time.monotonic()
        ex = await sb.commands.run(wrap_code(oom_code(512)), opts=RunCommandOpts(timeout=timedelta(seconds=10)))
        rec["run_s"] = round(time.monotonic() - t0, 3)
        rec["exit_code"] = ex.exit_code
        rec["oom_kill"] = parse_oom_kill(await cat(sb, "/sys/fs/cgroup/memory.events"))
        rec["swap_peak"] = await cat(sb, "/sys/fs/cgroup/memory.swap.peak")
    except Exception as e:
        rec["error"] = repr(e)[:300]
    finally:
        await sb.destroy()
    return rec


async def main():
    domain, rounds = sys.argv[1], int(sys.argv[2])
    recs = []
    for i in range(rounds):
        for v in (("on", "off") if i % 2 == 0 else ("off", "on")):   # 交替先后顺序
            r = await one(domain, v); r["round"] = i; r["t_wall"] = time.time()
            print(json.dumps(r, ensure_ascii=False), flush=True); recs.append(r)
    for v in ("on", "off"):
        xs = sorted(r["run_s"] for r in recs if r["variant"] == v and "run_s" in r)
        ok = sum(1 for r in recs if r["variant"] == v and (r.get("oom_kill") or 0) > 0)
        print(f"SUMMARY {v}: n={len(xs)} oom_kill>0={ok} run_s sorted={xs}")

asyncio.run(main())
