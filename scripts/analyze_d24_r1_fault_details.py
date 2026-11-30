"""Reconstruct D24 R1 scalar advantages and summarize the completed matrix on CPU."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import linear_regression, mean, stdev

import numpy as np
import torch

from agentenv_adv.session_advantage import compute_session_advantages
from agentenv_adv.validity import is_trajectory_valid
from audit_d24_coverage import records
from grade_d24_r1_full import final_answer

ERRORS = ("code_error", "format_error", "executed_but_wrong")
BANDS = ("overall", "low", "mid", "high")
SCOPES = ("all_groups", "fault_groups")
MILESTONES = ("0", "20", "40", "60")


def sample(results, eps=0):
    return {"n": len(results), "mean": mean(results) if results else None,
            "nonzero": sum(abs(x) > eps for x in results)}


def trace_map(run, filename, scope=None):
    rows = [row for row in records(run / filename) if scope is None or row["partition"] == scope]
    index = {(row["step"], row["key"]): row for row in rows}
    assert len(index) == len(rows) == 3840
    return index


def replay(rows, policy):
    group = np.asarray([row["group"] for row in rows])
    rewards = torch.tensor([[row["reward"]] for row in rows], dtype=torch.float32)
    mask = torch.tensor([[int(row["response_tokens"] > 0)] for row in rows], dtype=torch.float32)
    keys = [row["uid"] for row in rows]
    extra = [{"agentenv_tool_calls": row["calls"]} for row in rows]
    args = rewards, mask, group, keys, extra
    actual, _, keep = compute_session_advantages(
        *args, config={"grpo_failure_policy": policy}, return_training_mask=True,
    )
    assert all(row["training_tokens"] == row["response_tokens"] * int(flag)
               for row, flag in zip(rows, keep[:, 0].tolist(), strict=True))
    clean, _ = compute_session_advantages(*args, config={"grpo_failure_policy": "exclude"})
    mask_only, _ = compute_session_advantages(*args, config={"grpo_failure_policy": "mask_only"})
    for row, a, c, m in zip(rows, actual[:, 0], clean[:, 0], mask_only[:, 0], strict=True):
        row.update(actual=a.item(), valid_only=c.item(), mask_only=m.item())


def fault_counts(groups, policy):
    faults = Counter(sum(not r["valid"] for r in group) for group in groups)
    rows = [r for group in groups for r in group]
    singleton_correct = [next(r for r in group if r["valid"]) for group in groups
                         if sum(r["valid"] for r in group) == 1 and sum(r["valid"] and r["reward"] == 1 for r in group) == 1]
    return {
        "groups": len(groups), "fault_groups": len(groups)-faults[0],
        **{f"fault_{n}": faults[n] for n in range(1, 5)},
        "injections": sum("create_fail" in c.get("injected", ()) for r in rows for c in r["calls"]),
        "invalid": sum(not r["valid"] for r in rows), "trajectories": len(rows),
        "invalid_correct": sum(not r["valid"] and r["reward"] == 1 for r in rows),
        "below_k": faults[3]+faults[4],
        "min_k": faults[3]+faults[4] if policy == "exclude_min_k" else 0,
        "sole_correct": len(singleton_correct),
        "sole_correct_actual": sample([r["actual"] for r in singleton_correct]),
        "sole_correct_same_group_mask": sample([r["mask_only"] for r in singleton_correct]),
        "sole_correct_valid_only": sample([r["valid_only"] for r in singleton_correct]),
    }


def metrics(groups):
    rows = [r for group in groups for r in group if r["valid"]]
    wrong = [r for r in rows if not r["reward"]]
    result = {"valid": len(rows), "wrong": len(wrong),
              "count": {k: sum(r[k] for r in rows) for k in ERRORS}}
    for metric in ("actual", "valid_only"):
        result[f"{metric}_abs"] = sample([abs(r[metric]) for r in rows])
        result[f"{metric}_wrong"] = sample([r[metric] for r in wrong])
        result[f"{metric}_negative"] = sample([r[metric] for r in wrong if r[metric] < 0])
    return result


def scoped(groups, bands):
    out = {}
    for scope in SCOPES:
        selected = groups if scope == "all_groups" else [g for g in groups if any(not r["valid"] for r in g)]
        out[scope] = {band: metrics([g for g in selected if band == "overall" or bands[g[0]["category"]] == band])
                      for band in BANDS}
    return out


def analyze_run(run, policy, audit, bands):
    traces = trace_map(run, "tq_probe.jsonl", "train")
    advantages = trace_map(run, "advantages.jsonl")
    assert traces.keys() == advantages.keys()
    groups_by_step = {}
    for step in range(1, 61):
        by_prompt = defaultdict(list)
        seen = set()
        for rollout in records(run / f"rollouts/{step}.jsonl"):
            uid = rollout["uid"]
            assert uid not in seen
            seen.add(uid)
            t, a = traces[step, uid], advantages[step, uid]
            calls = t["calls"]
            valid = is_trajectory_valid(calls)
            assert t["fault_assignment"]["injected"] == (not valid)
            assert rollout["score"] == a["reward"] in (0, 1)
            fmt = bool(final_answer(rollout["output"]))
            assert fmt or not a["reward"]
            prompt_group = uid.rsplit("_", 2)[0]
            by_prompt[prompt_group].append(dict(
                a, uid=uid, group=prompt_group, category=rollout["gts"].rsplit(":", 1)[0],
                prompt_id=rollout["gts"], valid=valid, calls=calls,
                code_error=any(c["status"] == "code_error" for c in calls),
                format_error=not fmt,
                executed_but_wrong=fmt and not a["reward"] and any(c["status"] == "ok" for c in calls),
            ))
        groups = list(by_prompt.values())
        assert len(groups) == 16 and len(seen) == 64
        assert all(len(g) == 4 and len({r["prompt_id"] for r in g}) == 1 for g in groups)
        replay([r for g in groups for r in g], policy)
        counts = fault_counts(groups, policy)
        expected = audit["fault_audit"]["steps"][str(step)]
        assert counts["fault_groups"] == expected["infra_groups"] and counts["below_k"] == expected["below_k"]
        groups_by_step[step] = groups
    all_groups = [g for groups in groups_by_step.values() for g in groups]
    counts = fault_counts(all_groups, policy)
    assert counts["injections"] == audit["fault_audit"]["counts"]["injected_creates"]
    assert counts["invalid"] == audit["fault_audit"]["counts"]["invalid_sessions"]
    return {
        "steps": {i: {"fault": fault_counts(gs, policy), **scoped(gs, bands)}
                  for i, gs in groups_by_step.items()},
        "windows": {f"{i}-{i+4}": scoped([g for s in range(i,i+5) for g in groups_by_step[s]], bands)
                    for i in range(1, 61, 5)},
        "total": {"fault": counts, **scoped(all_groups, bands)},
        "validation": {s: audit["validation"][s]["overall"]["strict_correct"] for s in MILESTONES},
    }


def interval(values):
    critical = {2: 4.30265273, 4: 2.77644511}
    avg = mean(values)
    margin = critical[len(values)-1] * stdev(values) / len(values)**0.5
    return {"n": len(values), "mean": avg, "lo": avg-margin, "hi": avg+margin, "values": values}


def slope(run, scope, band, name):
    points = [(i+3, rate["count"][name] / rate["valid"])
              for i, window in zip(range(0, 60, 5), run["windows"].values(), strict=True)
              if (rate := window[scope][band])["valid"]]
    return 1000 * linear_regression(*zip(*points)).slope if len(points) >= 2 else None


def auc(run):
    y = list(run["validation"].values())
    return 100 * sum((a+b)/2 for a,b in zip(y, y[1:]))/3


def development(cohorts):
    slopes = {}
    for scope in SCOPES:
        slopes[scope] = {}
        for band in BANDS:
            slopes[scope][band] = {}
            for err in ERRORS:
                each = {group: {s: slope(run, scope, band, err) for s,run in seeds.items()}
                        for group,seeds in cohorts.items()}
                pairs = {}
                for a,b in (("exclude20","mask20"),("zero","mask20"),("zero","exclude20")):
                    delta = [each[a][s]-each[b][s] for s in sorted(each[a].keys() & each[b].keys())
                             if each[a][s] is not None and each[b][s] is not None]
                    if len(delta) in (3,5):
                        pairs[f"{a}-{b}"] = interval(delta)
                slopes[scope][band][err] = {"by_seed": each, "paired": pairs}
    costs, aucs, adjusted = {}, {}, {}
    for a,b in (("exclude20","mask20"),("zero","mask20"),("zero","exclude20")):
        pair = f"{a}-{b}"
        rows = [(cohorts[a][s],cohorts[b][s]) for s in sorted(cohorts[a].keys() & cohorts[b].keys())]
        costs[pair] = {s: interval([(l["validation"][s]-r["validation"][s])*100 for l,r in rows]) for s in MILESTONES}
        aucs[pair] = interval([auc(l)-auc(r) for l,r in rows])
        adjusted[pair] = interval([auc(l)-auc(r) - 100*(l["validation"]["0"]-r["validation"]["0"]) for l,r in rows])
    return {"slopes": slopes, "accuracy_deltas": costs, "normalized_auc_delta": aucs, "baseline_adjusted_auc_delta": adjusted,
            "normalized_auc": {g: {s: auc(r) for s,r in seeds.items()} for g,seeds in cohorts.items()}}


def main(root, output):
    torch.set_num_threads(1)
    base = root / "artifacts/d24/r1-formal"
    assert (base / "STATUS").read_text().strip() == "DONE 13/13"
    bands = json.loads((base / "manifest.json").read_text())["accuracy_bands"]
    cohorts = defaultdict(dict)
    for line in (base / "plan.tsv").read_text().splitlines():
        tag, policy, rate, seed, _ = line.split()
        audit = json.loads((base / f"{tag}.audit.json").read_text())
        group = "zero" if rate == "0" else "mask20" if policy == "mask_only" else "exclude20"
        cohorts[group][int(seed)] = analyze_run(root / "artifacts/d3" / tag, policy, audit, bands)
    assert {key: len(c) for key,c in cohorts.items()} == {"zero":3,"mask20":5,"exclude20":5}
    output.write_text(json.dumps({"bands":bands, "cohorts":cohorts, **development(cohorts)},
                                 ensure_ascii=False, separators=(",", ":"))+"\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.root, args.output)
