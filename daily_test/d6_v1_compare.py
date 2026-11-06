import asyncio
import collections
import time

from baselines.subprocess_ref import FAULT_CODE, SubprocessExecutor, build_workload, pct
from agentenv_tools.executor import run_code


def summarize(name, recs, wall):
    cnt = collections.Counter(r["status"] for r in recs)
    ok = [r["t_end"] - r["t_start"] if "t_end" in r else r["exec_s"] for r in recs if r["status"] == "ok"]
    print(f"{name}: wall={wall:.1f}s  {dict(cnt)}  ok_exec p50={pct(ok, 50)*1000:.1f}ms p99={pct(ok, 99)*1000:.1f}ms")


async def main(n=1000, fault_rate=0.1, seed=42, conc=16, timeout=2.0):
    # 1. 生成和 v1 实验一模一样的剧本，并把注入的故障代码替换进去
    calls = []
    for t in build_workload(n, 3, fault_rate, seed):
        for turn, (kind, code) in enumerate(t["calls"]):
            if t["fault_turn"] == turn:
                kind, code = "fault_" + t["fault"], FAULT_CODE[t["fault"]]
            calls.append((t["task_id"], turn, kind, code))
    print("调用总数", len(calls))

    # 2. 预热，不计时
    v1 = SubprocessExecutor(conc, timeout)
    sem = asyncio.Semaphore(conc)
    for _ in range(5):
        await v1.execute("print(1)")
        await run_code("print(1)", sem=sem)

    # 3. v1 跑一遍
    t0 = time.monotonic()
    r1 = await asyncio.gather(*(v1.execute(c[3]) for c in calls))
    summarize("v1", r1, time.monotonic() - t0)

    # 4. v2 跑一遍
    t0 = time.monotonic()
    r2 = await asyncio.gather(*(run_code(c[3], sem=sem, timeout=timeout) for c in calls))
    summarize("v2", r2, time.monotonic() - t0)

    # 5. 逐条对比 status
    diff = [(c[:3], a["status"], b["status"]) for c, a, b in zip(calls, r1, r2) if a["status"] != b["status"]]
    print("status 不一致的调用数:", len(diff))
    for d in diff[:10]:
        print("  ", d)


asyncio.run(main())