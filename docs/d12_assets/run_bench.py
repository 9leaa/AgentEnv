"""一批负载 + 一组工具 → calls.jsonl / summary.json。
例：PYTHONPATH=. third_party/verl/.venv/bin/python agentenv_bench/run_bench.py --group A --domain 127.0.0.1:18091 --n 4 --out artifacts/d12/A_ssd_n4"""
import argparse, asyncio, json, os, subprocess, time
from agentenv_bench.fake_llm import make_schedule, run_batch, summarize, pct


def leftover():
    out = subprocess.run(["docker", "ps", "-aq", "--filter", "label=owner=agentenv"], capture_output=True, text=True).stdout
    env = dict(os.environ, DOCKER_HOST="unix:///run/user/%d/docker.sock" % os.getuid())
    out2 = subprocess.run(["docker", "ps", "-aq", "--filter", "label=owner=agentenv"], capture_output=True, text=True, env=env).stdout
    return len(out.split()) + len(out2.split())


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="A"); ap.add_argument("--domain", default="127.0.0.1:18090")
    ap.add_argument("--n", type=int, default=4); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-turns", type=int, default=None, help="小规模试跑：每条轨迹最多几轮")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sched = make_schedule(a.n, a.seed)
    if a.max_turns:
        for tr in sched: tr["turns"] = tr["turns"][:a.max_turns]
    if a.group == "A":
        from agentenv_bench.tool_a import make_a_tool
        tool = make_a_tool(a.domain)
    else:
        raise SystemExit(f"group {a.group} 还没实现")
    os.makedirs(a.out, exist_ok=True)
    load = os.getloadavg()[0]
    calls, wall = await run_batch(sched, tool)
    with open(f"{a.out}/calls.jsonl", "w") as f:
        for c in calls: f.write(json.dumps(c, ensure_ascii=False) + "\n")
    s = summarize(calls, wall, a.n)
    for k in ("sandbox_create_s", "run_s", "destroy_s"):
        xs = [c[k] for c in calls if c.get(k) is not None]
        s[f"{k}_p50"], s[f"{k}_p99"] = pct(xs, 50), pct(xs, 99)
    s.update(group=a.group, domain=a.domain, seed=a.seed, loadavg_1m_before=round(load, 2), leftover_containers=leftover(),
             note="单次运行，不是最终结果")
    json.dump(s, open(f"{a.out}/summary.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(s, ensure_ascii=False))

asyncio.run(main())
