"""Compare observed tool invocations and sandbox creation in D24 Qwen3 runs."""

from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean
import sys

from audit_d24_coverage import records


METRICS = ("tool_calls", "create_opportunities", "create_attempts", "multi_call")


def metrics(counts):
    return {name: sum(value * n for value, n in counts[name].items()) / sum(counts[name].values())
            for name in METRICS}


def read_run(path):
    trace = records(path)
    counters = defaultdict(lambda: defaultdict(Counter))
    for row in trace:
        scope, step = row["partition"], row["step"]
        if scope not in {"train", "val"}:
            continue
        calls = row["calls"]
        eligible = [call for call in calls if call.get("t_create0") is not None]
        if scope == "train" and sum("create_assignment" in call for call in calls) != len(eligible):
            raise ValueError(f"Creation records and assignments differ in {path}")
        samples = counters[scope, step]
        samples["tool_calls"][len(calls)] += 1
        samples["create_opportunities"][len(eligible)] += 1
        samples["create_attempts"][len(eligible) + sum(call["retried"] for call in eligible)] += 1
        samples["multi_call"][int(len(calls) >= 2)] += 1
    expected = {("train", s): 64 for s in range(1, 61)}
    expected.update({("val", s): 512 for s in (0, 20, 40, 60)})
    if expected != {key: sum(c["tool_calls"].values()) for key, c in counters.items()}:
        raise ValueError(f"Incomplete rollout trace in {path}")
    return counters


def aggregate(counters, scope, steps):
    selected = [counters[scope, step] for step in steps]
    totals = {}
    for name in METRICS:
        counts = Counter()
        for sample in selected:
            counts.update(sample[name])
        totals[name] = dict(sorted(counts.items()))
    return {"means": metrics(totals), "histograms": totals}


def summarize(root):
    out = root / "artifacts/d24/qwen3-formal"
    runs, groups = {}, defaultdict(list)
    phases = [(1, 20), (21, 40), (41, 60)]
    for line in (out / "plan.tsv").read_text().splitlines():
        tag, policy, rate, seed, _ = line.split()
        counts = read_run(root / "artifacts/d3" / tag / "tq_probe.jsonl")
        run = {
            "tag": tag, "rate": int(rate), "policy": policy, "seed": int(seed),
            "train": {str(step): aggregate(counts, "train", [step]) for step in range(1, 61)},
            "train_phases": {f"{lo}-{hi}": aggregate(counts, "train", range(lo, hi + 1))
                             for lo, hi in phases},
            "val": {str(step): aggregate(counts, "val", [step]) for step in (0, 20, 40, 60)},
        }
        runs[rate, policy, seed] = run
        groups[rate, policy].append(run)

    summaries = []
    for (rate, policy), cohort in sorted(groups.items()):
        summaries.append({"rate": int(rate), "policy": policy, **{
            scope: {step: {name: mean(run[scope][step]["means"][name] for run in cohort)
                           for name in METRICS} for step in cohort[0][scope]}
            for scope in ("train", "train_phases", "val")}})

    pairs = []
    for seed in map(str, range(42, 47)):
        mask, exclude = (runs["20", policy, seed] for policy in ("mask_only", "exclude_min_k"))
        pair = {"seed": int(seed)}
        for scope, start, end in (("train_phases", "1-20", "41-60"), ("val", "0", "60")):
            pair[scope] = {}
            for name in METRICS:
                def value(run, step):
                    return run[scope][step]["means"][name]
                pair[scope][name] = {
                    "start": value(exclude, start) - value(mask, start),
                    "end": value(exclude, end) - value(mask, end),
                    "change_difference": (value(exclude, end) - value(exclude, start)
                                          - value(mask, end) + value(mask, start)),
                }
        pairs.append(pair)
    return {"runs": list(runs.values()), "groups": summaries, "pairs_exclude_minus_mask": pairs}


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2))
