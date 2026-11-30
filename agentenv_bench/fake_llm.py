"""假 LLM 负载器（D12）：N 条轨迹并发，每轮「生成延迟 → 调用 1 次工具」。
A/B/C 三组共用：工具通过参数注入，签名 async def tool(traj_id, turn, code, fault) -> dict(status=..., ...)
用法见文件末尾 main()。"""
import argparse
import asyncio
import json
import math
import os
import random
import time

# ---------------- 1. 调度表：所有随机数提前用固定种子生成，三组读同一份 ----------------
CODES = [
    "print(sum(range(1000)))",
    "print(''.join(reversed('agentenv')))",
    "import math; print(math.factorial(20))",
    "print(sorted([5, 3, 9, 1]))",
]


def make_schedule(n_traj, seed, fault=None, fault_rate=0.0, burst=False):
    """返回 [{traj_id, turns:[{turn, gen_s, code, fault}]}]
    K ~ 均匀 2..5；生成延迟 ~ 对数正态（中位数 0.8 s，σ=0.6）；fault 按 fault_rate 标记在某些调用上；
    burst=True 时第一轮生成延迟为 0（并发冲高场景）。"""
    rng = random.Random(seed)
    sched = []
    for i in range(n_traj):
        k = rng.randint(2, 5)
        turns = []
        for t in range(k):
            gen_s = 0.0 if (burst and t == 0) else round(rng.lognormvariate(math.log(0.8), 0.6), 3)
            turns.append({"turn": t, "gen_s": gen_s, "code": rng.choice(CODES),
                          "fault": fault if (fault and rng.random() < fault_rate) else None})
        sched.append({"traj_id": f"t{i:03d}", "turns": turns})
    return sched


# ---------------- 2. 负载器 ----------------
async def run_traj(traj, tool, calls_out):
    for tn in traj["turns"]:
        await asyncio.sleep(tn["gen_s"])                         # 假装 LLM 在生成
        t0 = time.monotonic()
        try:
            rec = await tool(traj["traj_id"], tn["turn"], tn["code"], tn["fault"])
        except Exception as e:                                   # 工具实现漏掉的异常也记成 infra_error，不拖垮整批
            rec = {"status": "infra_error", "error": f"loader: {e!r}"[:300]}
        rec.update(traj_id=traj["traj_id"], turn=tn["turn"], fault=tn["fault"],
                   call_s=round(time.monotonic() - t0, 3))
        calls_out.append(rec)


async def run_batch(sched, tool):
    calls = []
    t0 = time.monotonic()
    async with asyncio.TaskGroup() as tg:                        # 外部取消能停下整批，且不留后台任务
        for traj in sched:
            tg.create_task(run_traj(traj, tool, calls))
    return calls, time.monotonic() - t0


# ---------------- 3. 指标 ----------------
def pct(xs, p):
    """nearest-rank 分位数：排序后取第 ceil(p/100 * n) 个"""
    if not xs:
        return None
    xs = sorted(xs)
    return xs[max(1, math.ceil(p / 100 * len(xs))) - 1]


def summarize(calls, wall, n_traj):
    by_traj = {}
    for c in calls:
        by_traj.setdefault(c["traj_id"], []).append(c)
    effective = sum(1 for cs in by_traj.values() if all(c["status"] not in ("infra_error", "backpressure") for c in cs))
    statuses = {}
    for c in calls:
        statuses[c["status"]] = statuses.get(c["status"], 0) + 1
    cs = [c["call_s"] for c in calls]
    return {"n_traj": n_traj, "n_calls": len(calls), "wall_s": round(wall, 3),
            "effective_traj": effective, "effective_traj_per_s": round(effective / wall, 3),
            "status_ratio": {k: round(v / len(calls), 4) for k, v in sorted(statuses.items())},
            "call_s_p50": pct(cs, 50), "call_s_p99": pct(cs, 99)}


# ---------------- 4. 空工具：只 sleep，用来验证负载器本身 ----------------
def make_null_tool(delay=0.05):
    async def tool(traj_id, turn, code, fault):
        await asyncio.sleep(delay)
        return {"status": "ok"}
    return tool


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="artifacts/d12/null")
    a = ap.parse_args()
    sched = make_schedule(a.n, a.seed)
    os.makedirs(a.out, exist_ok=True)
    with open(f"{a.out}/schedule.jsonl", "w") as f:
        for tr in sched:
            f.write(json.dumps(tr) + "\n")
    calls, wall = await run_batch(sched, make_null_tool())
    with open(f"{a.out}/calls.jsonl", "w") as f:
        for c in calls:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    s = summarize(calls, wall, a.n)
    # 期望墙钟 ≈ 最长那条轨迹的 Σ(gen_s + 0.05)
    s["expected_wall_s"] = round(max(sum(t["gen_s"] + 0.05 for t in tr["turns"]) for tr in sched), 3)
    json.dump(s, open(f"{a.out}/summary.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(s, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
