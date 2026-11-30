"""Execution-layer comparison summary (2026-11-25, CPU, read-only).

Arms: direct (PLAN A), pool (B, SDK warm pool only), layer (C, pool + AgentEnv layer); fault 0% / 10%; seeds 42-44.
Per run: per-call tool latency (create, run, whole call t_create0 -> t_destroy1), per-trajectory time spent in tool
calls, call status mix, invalid trajectories, timing_s/gen and timing_s/step (0.05 s sampler), valid trajectories
per second of generation. Paired by seed: mean over seeds of (arm X - arm Y) with a t interval (n=3, df=2).
Usage: python scripts/analyze_d25_layer.py <AgentEnv root> > summary.json
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from statistics import mean, median, stdev
import sys

T95 = {2: 12.706, 3: 4.303}
INFRA = ("infra_error", "backpressure")


def pct(xs, q):
    xs = sorted(xs)
    return xs[max(0, int(round(q * len(xs))) - 1)] if xs else None


def run_stats(run, log):
    rows = [json.loads(l) for l in (run / "tq_probe.jsonl").open()]
    train = [r for r in rows if r["partition"] == "train"]
    calls = [c for r in train for c in r["calls"]]
    whole = [c["t_destroy1"] - c["t_create0"] for c in calls if "t_create0" in c and c.get("t_destroy1")]
    create = [c["sandbox_create_s"] for c in calls if c.get("sandbox_create_s") is not None and not c.get("injected")]
    runs = [c["run_s"] for c in calls if c.get("run_s") is not None]
    per_traj = [sum(c["t_destroy1"] - c["t_create0"] for c in r["calls"] if "t_create0" in c and c.get("t_destroy1"))
                for r in train]
    text = log.read_text(errors="replace")
    gen = [float(x) for x in re.findall(r"timing_s/gen:([0-9.]+)", text)]
    step = [float(x) for x in re.findall(r"timing_s/step:([0-9.]+)", text)]
    by_step = defaultdict(list)
    for r in train:
        by_step[r["step"]].append(not any(c["status"] in INFRA for c in r["calls"]))
    valid_per_s = [sum(by_step[s + 1]) / g for s, g in enumerate(gen)]
    return {
        "trajectories": len(train), "calls": len(calls), "status": dict(Counter(c["status"] for c in calls)),
        "invalid_trajectories": sum(not v for vs in by_step.values() for v in vs),
        "calls_per_traj": len(calls) / len(train),
        "create_s_p50": median(create), "create_s_p95": pct(create, 0.95),
        "run_s_p50": median(runs), "call_s_p50": median(whole), "call_s_p95": pct(whole, 0.95),
        "tool_s_per_traj_mean": mean(per_traj), "tool_s_per_traj_p95": pct(per_traj, 0.95),
        "from_pool": sum(bool(c.get("from_pool")) for c in calls),
        "token_wait_s_max": max((c["token_wait_s"] for c in calls if "token_wait_s" in c), default=None),
        "gen_mean": mean(gen), "step_mean": mean(step), "valid_traj_per_gen_s": mean(valid_per_s),
        "tool_share_of_gen": mean(per_traj) / mean(gen),
    }


def paired(a, b, key):
    seeds = sorted(a.keys() & b.keys())
    d = [a[s][key] - b[s][key] for s in seeds]
    if len(d) < 2:
        return {"n": len(d), "diffs": d}
    m, h = mean(d), T95[len(d)] * stdev(d) / len(d) ** 0.5
    return {"n": len(d), "mean": m, "lo": m - h, "hi": m + h, "diffs": d}


def main(root):
    runs = defaultdict(dict)
    for audit in sorted(root.glob("artifacts/d24/d25-*/d25-*-formal-*.audit.json")):
        m = re.match(r"d25-(?:layer|pool)-formal-(\w+)-f(\d+)-s(\d+)\.audit\.json", audit.name)
        arm, rate, seed = m.group(1), int(m.group(2)), int(m.group(3))
        tag = audit.name[: -len(".audit.json")]
        runs[(arm, rate)][seed] = run_stats(root / "artifacts/d3" / tag, audit.with_name(tag + ".log"))
    keys = ("gen_mean", "step_mean", "call_s_p50", "create_s_p50", "tool_s_per_traj_mean", "valid_traj_per_gen_s",
            "invalid_trajectories")
    comparisons = {}
    for rate in (0, 10):
        for x, y in (("layer", "direct"), ("pool", "direct"), ("layer", "pool")):
            if runs.get((x, rate)) and runs.get((y, rate)):
                comparisons[f"{x}-{y}@{rate}%"] = {k: paired(runs[(x, rate)], runs[(y, rate)], k) for k in keys}
    print(json.dumps({"runs": {f"{a}@{r}%": v for (a, r), v in runs.items()}, "paired": comparisons}, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
