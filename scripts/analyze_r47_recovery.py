"""relay #47: split R1 20% invalid trajectories by what happened after the last infra_error (CPU only, read-only).

(a) recovered_ok:    some later call has status ok
(b) recovered_error: some later call reached sandbox execution (code_error/timeout/oom) but none ok
(c) not_recovered:   no later call reached execution
Counterfactual: treat only (c) as invalid, recompute advantages with the same rewards.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from agentenv_adv.estimators import compute_grpo_valid_only
from agentenv_adv.validity import is_trajectory_valid

EXECUTED = ("ok", "code_error", "timeout", "oom")
INFRA = ("infra_error", "backpressure")
CLASSES = ("a", "b", "c")
STAGES = ((1, 20), (21, 40), (41, 60))


def jsonl(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def ordered(calls):
    # bad_args calls never create a sandbox and have no t_create0; check the others are already in time order
    ts = [c["t_create0"] for c in calls if "t_create0" in c]
    assert ts == sorted(ts), "calls not in time order"
    return calls


def classify(calls):
    infra = [i for i, c in enumerate(calls) if c["status"] in INFRA]
    if not infra:
        return None
    after = [c["status"] for c in calls[infra[-1] + 1:]]
    if "ok" in after:
        return "a"
    if any(s in EXECUTED for s in after):
        return "b"
    return "c"


def c_kind(calls):
    """For (c): answered right after its only failing call, or kept calling and every call from the first failure on failed."""
    first = next(i for i, c in enumerate(calls) if c["status"] in INFRA)
    tail = calls[first:]
    return "answered_after_error" if len(tail) == 1 else "kept_failing"


def ok_before_first_infra(calls):
    first = next(i for i, c in enumerate(calls) if c["status"] in INFRA)
    n = sum(c["status"] == "ok" for c in calls[:first])
    return "0" if n == 0 else "1" if n == 1 else ">=2"


def load_run(run, bands):
    traces = {(r["step"], r["key"]): r for r in jsonl(run / "tq_probe.jsonl") if r["partition"] == "train"}
    adv = {(r["step"], r["key"]): r for r in jsonl(run / "advantages.jsonl")}
    steps = {}
    for step in range(1, 61):
        rows = []
        for ro in jsonl(run / f"rollouts/{step}.jsonl"):
            t, a = traces[step, ro["uid"]], adv[step, ro["uid"]]
            calls = ordered(t["calls"])
            valid = is_trajectory_valid(calls)
            assert ro["score"] == a["reward"] in (0, 1)
            cat = ro["gts"].rsplit(":", 1)[0]
            rows.append(dict(group=ro["uid"].rsplit("_", 2)[0], reward=a["reward"], adv=a.get("advantage"),  # only the unmasked runs logged it
                             tokens=a["response_tokens"], valid=valid, band=bands[cat], step=step,
                             cls=None if valid else classify(calls),
                             ckind=None if valid or classify(calls) != "c" else c_kind(calls),
                             okb=None if valid else ok_before_first_infra(calls)))
        assert len(rows) == 64
        assert all(r["valid"] or r["cls"] for r in rows), "invalid trajectory without infra call"
        steps[step] = rows
    return steps


def recompute(rows, policy, valid):
    groups = np.asarray([r["group"] for r in rows])
    rewards = torch.tensor([[float(r["reward"])] for r in rows])
    mask = torch.ones_like(rewards)
    metrics = {}
    adv, _ = compute_grpo_valid_only(rewards, mask, groups, config={"grpo_failure_policy": policy},
                                     trajectory_valid=valid, metrics=metrics)
    return adv[:, 0].tolist(), metrics


def group_stats(rows, valid, adv):
    """below_k groups (valid<2) and mask_only groups whose nonzero advantages come only from invalid rows."""
    by = defaultdict(list)
    for r, v, a in zip(rows, valid, adv):
        by[r["group"]].append((r, v, a))
    below_k = sum(sum(v for _, v, _ in g) < 2 for g in by.values())
    fault_only, fault_only_tokens, nonzero_tokens = 0, 0, 0
    for g in by.values():
        for r, v, a in g:
            if v and abs(a) > 1e-6:
                nonzero_tokens += r["tokens"]
        vr = {r["reward"] for r, v, _ in g if v}
        allr = {r["reward"] for r, _, _ in g}
        if len(vr) == 1 and len(allr) == 2 and any(not v for _, v, _ in g):
            fault_only += 1
            fault_only_tokens += sum(r["tokens"] for r, v, a in g if v and abs(a) > 1e-6)
    return below_k, fault_only, fault_only_tokens, nonzero_tokens


def rate(rows):
    return {"n": len(rows), "strict_correct": (sum(r["reward"] for r in rows) / len(rows)) if rows else None}


def summarize(all_rows):
    inv = [r for r in all_rows if not r["valid"]]
    val = [r for r in all_rows if r["valid"]]
    out = {"trajectories": len(all_rows), "invalid": len(inv), "valid": rate(val),
           "classes": {c: {**rate([r for r in inv if r["cls"] == c]),
                           "share_of_invalid": sum(r["cls"] == c for r in inv) / len(inv)} for c in CLASSES}}
    for lo, hi in STAGES:
        sel = [r for r in all_rows if lo <= r["step"] <= hi]
        out[f"steps_{lo}-{hi}"] = {"valid": rate([r for r in sel if r["valid"]]),
                                   **{c: rate([r for r in sel if r["cls"] == c]) for c in CLASSES}}
    for band in ("low", "mid", "high"):
        sel = [r for r in all_rows if r["band"] == band]
        out[f"band_{band}"] = {"valid": rate([r for r in sel if r["valid"]]),
                               **{c: rate([r for r in sel if r["cls"] == c]) for c in CLASSES}}
    out["c_kind"] = dict(Counter(r["ckind"] for r in inv if r["cls"] == "c"))
    out["ok_before_first_infra"] = dict(Counter(r["okb"] for r in inv))
    return out


def adv_signs(rows):
    res = {}
    for c in CLASSES:
        a = [r["adv"] for r in rows if r["cls"] == c]
        pos, neg = [x for x in a if x > 1e-6], [x for x in a if x < -1e-6]
        res[c] = {"n": len(a), "pos": len(pos), "neg": len(neg), "zero": len(a) - len(pos) - len(neg),
                  "pos_mean": float(np.mean(pos)) if pos else None, "neg_mean": float(np.mean(neg)) if neg else None}
    return res


def main(root, out):
    torch.set_num_threads(1)
    bands = json.loads((root / "artifacts/d24/r1-formal/manifest.json").read_text())["accuracy_bands"]
    result = {}
    for policy in ("unmasked", "mask_only", "exclude_min_k"):
        runs = {s: load_run(root / f"artifacts/d3/d24-r1-formal-{policy}-r20-s{s}", bands) for s in range(42, 47)}
        flat = [r for steps in runs.values() for rows in steps.values() for r in rows]
        res = {"summary": summarize(flat)}
        if policy == "unmasked":
            res["advantage_signs"] = adv_signs(flat)
        cf = Counter()
        per_step_nonzero = {"current": [], "only_c_invalid": []}
        for steps in runs.values():
            for rows in steps.values():
                for name, valid in (("current", [r["valid"] for r in rows]),
                                    ("only_c_invalid", [r["valid"] or r["cls"] != "c" for r in rows])):
                    adv, _ = recompute(rows, policy, valid)
                    if name == "current" and policy == "unmasked":  # replay must reproduce the logged advantages
                        assert all(abs(a - r["adv"]) < 1e-4 for a, r in zip(adv, rows)), "replay mismatch"
                    bk, fo, fot, nzt = group_stats(rows, valid, recompute(rows, "mask_only", valid)[0])
                    cf[f"{name}_below_k"] += bk
                    cf[f"{name}_mask_only_fault_only_groups"] += fo
                    cf[f"{name}_mask_only_fault_only_tokens"] += fot
                    cf[f"{name}_mask_only_nonzero_tokens"] += nzt
                    per_step_nonzero[name].append(sum(abs(a) > 1e-6 for a in adv))
        for name in ("current", "only_c_invalid"):
            cf[f"{name}_mask_only_fault_only_token_share"] = (
                cf[f"{name}_mask_only_fault_only_tokens"] / cf[f"{name}_mask_only_nonzero_tokens"])
            cf[f"{name}_nonzero_traj_per_step_mean"] = float(np.mean(per_step_nonzero[name]))
        res["counterfactual"] = dict(cf)
        result[policy] = res
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({p: {"classes": r["summary"]["classes"], "valid": r["summary"]["valid"],
                          "cf": r["counterfactual"]} for p, r in result.items()}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    main(a.root, a.output)
