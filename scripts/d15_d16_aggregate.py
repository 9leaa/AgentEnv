"""D15/D16 汇总：列出每一次运行（不做跨次合并、不下结论）。
用法：PYTHONPATH=. third_party/verl/.venv/bin/python scripts/d15_d16_aggregate.py
输出：artifacts/d16/aggregate.csv、artifacts/d16/aggregate.md
目录名约定：<组>_<盘>_n<N>_<场景>_s<seed>"""
import csv, glob, json, os, re
from agentenv_bench.fake_llm import pct

PAT = re.compile(r"^([ABC])_(ssd|hdd)_n(\d+)_(.+)_s(\d+)$")
P99_MIN = 500          # 调用数 ≥ 500 才报 p99（nearest-rank 在样本少时就是最大值附近）
STATUSES = ["ok", "code_error", "timeout", "oom", "infra_error", "backpressure"]


def one(d, name=None):
    m = PAT.match(name or os.path.basename(d))
    if not m:
        return None
    g, disk, n, sc, seed = m.groups()
    row = {"stage": d.split("/")[1], "group": g, "disk": disk, "N": int(n), "fault": sc, "seed": int(seed), "run_dir": d}
    sp = f"{d}/summary.json"
    if not os.path.exists(sp):
        row["run_status"] = "FAILED(no summary)"
        return row
    s = json.load(open(sp))
    calls = [json.loads(l) for l in open(f"{d}/calls.jsonl")] if os.path.exists(f"{d}/calls.jsonl") else []
    cs = [c["call_s"] for c in calls if c.get("call_s") is not None]
    row.update(run_status="ok", wall_s=s.get("wall_s"), n_calls=s.get("n_calls"),
               effective_traj=s.get("effective_traj"), effective_traj_per_s=s.get("effective_traj_per_s"),
               call_s_p50=pct(cs, 50), call_s_p95=pct(cs, 95),
               call_s_p99=pct(cs, 99) if len(cs) >= P99_MIN else "",
               create_s_p50=s.get("sandbox_create_s_p50"),
               n_injected_calls=s.get("n_injected_calls", 0),
               tokens=s.get("tokens", ""), deadline=s.get("deadline", ""), max_idle=s.get("max_idle", ""),
               from_pool_ratio=s.get("from_pool_ratio", ""), leftover=s.get("leftover_containers"),
               loadavg_before=s.get("loadavg_1m_before"))
    for k in STATUSES:
        row[f"r_{k}"] = s.get("status_ratio", {}).get(k, 0)
    other = {k: v for k, v in s.get("status_ratio", {}).items() if k not in STATUSES}
    row["r_other"] = json.dumps(other) if other else ""
    return row


def main():
    dirs = sorted(p for p in glob.glob("artifacts/d15/*") + glob.glob("artifacts/d16/ssd/*") + glob.glob("artifacts/d16/hdd/*")
                  if os.path.isdir(p))
    rows = [r for r in map(one, dirs) if r]
    cols = ["stage", "group", "disk", "N", "fault", "seed", "run_status", "wall_s", "effective_traj", "effective_traj_per_s",
            *[f"r_{k}" for k in STATUSES], "r_other", "n_calls", "call_s_p50", "call_s_p95", "call_s_p99", "create_s_p50",
            "n_injected_calls", "tokens", "deadline", "max_idle", "from_pool_ratio", "leftover", "loadavg_before", "run_dir"]
    with open("artifacts/d16/aggregate.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)

    short = ["stage", "group", "disk", "N", "fault", "seed", "run_status", "wall_s", "effective_traj_per_s",
             "r_ok", "r_code_error", "r_timeout", "r_oom", "r_infra_error", "r_backpressure",
             "call_s_p50", "call_s_p95", "call_s_p99", "tokens", "deadline", "run_dir"]
    out = ["# D15/D16 每次运行一览（单次/非最终，未做解读）", "",
           "- 每一行是一次独立运行；不合并、不下结论。p99 只在调用数 ≥ %d 时给出。" % P99_MIN,
           "- 状态比例是调用级；有效轨迹 = 所有调用都不是 infra_error/backpressure。",
           "- swap 开着：OOM 可能被判成 timeout（D13 实测 37.5–50%）。",
           "- C 组 deadline 取值见 deadline_ssd.txt / deadline_hdd.txt（未验证）。", ""]
    for title, sel in [("正常场景（nofault）", lambda r: r["fault"] == "nofault"), ("故障场景", lambda r: r["fault"] != "nofault")]:
        out += [f"## {title}", "", "| " + " | ".join(short) + " |", "|" + "---|" * len(short)]
        for r in sorted(filter(sel, rows), key=lambda r: (r["stage"], r["disk"], r["fault"], r["seed"], r["group"])):
            out.append("| " + " | ".join(str(r.get(c, "")) for c in short) + " |")
        out.append("")
    # deadline 扫描（不在主矩阵里）：目录名多一个 _dl<值> 后缀
    sw = []
    for p in sorted(glob.glob("artifacts/d15/deadline_sweep/*")):
        if not os.path.isdir(p):
            continue
        base, _, dl = os.path.basename(p).rpartition("_dl")
        r = one(p, base)
        if not r:
            continue
        r["sweep_deadline"] = dl
        sw.append(r)
    if sw:
        cols_sw = ["group", "disk", "N", "seed", "sweep_deadline", "run_status", "wall_s", "effective_traj", "effective_traj_per_s",
                   "r_ok", "r_backpressure", "r_infra_error", "call_s_p50", "call_s_p95", "run_dir"]
        out += ["## deadline 扫描（C 组 nofault seed0，不在主矩阵里）", "", "| " + " | ".join(cols_sw) + " |", "|" + "---|" * len(cols_sw)]
        for r in sw:
            out.append("| " + " | ".join(str(r.get(c, "")) for c in cols_sw) + " |")
        out.append("")
    open("artifacts/d16/aggregate.md", "w").write("\n".join(out))
    print(f"{len(rows)} runs → artifacts/d16/aggregate.csv / aggregate.md")


main()
