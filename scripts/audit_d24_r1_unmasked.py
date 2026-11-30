"""Validate the unmasked smoke and summarize the complete paired R1 matrix."""
from collections import Counter
from statistics import mean, stdev
import sys

from audit_d24_coverage import audit, records, step_metric_lines
from audit_d24_r1_formal import OUT, ROOT, STEPS, read_json, write_json
from agentenv_adv.validity import is_trajectory_valid

POLICIES = ("unmasked", "mask_only", "exclude_min_k")
BANDS = ("overall", "low", "mid", "high")


def advantages(run, steps):
    traces = {(r["step"], r["key"]): r for r in records(run / "tq_probe.jsonl") if r["partition"] == "train"}
    values = records(run / "advantages.jsonl")
    assert len(values) == len(traces) == steps * 64
    rows = {}
    for step in range(1, steps+1):
        batch = [r for r in values if r["step"] == step]
        assert len({r["key"] for r in batch}) == len(batch) == 64
        assert all(r["training_tokens"] == r["response_tokens"] > 0 for r in batch)
        valid, failed = [], []
        for row in batch:
            calls = traces[step, row["key"]]["calls"]
            (valid if is_trajectory_valid(calls) else failed).append(row["advantage"])
        rows[step] = {"valid_nonzero": sum(a != 0 for a in valid), "invalid_nonzero": sum(a != 0 for a in failed),
                      "invalid": len(failed), "negative": sum(a < 0 for a in failed), "positive": sum(a > 0 for a in failed),
                      "negative_sum": sum(a for a in failed if a < 0), "positive_sum": sum(a for a in failed if a > 0)}
    return rows


def smoke(tag):
    run = ROOT / "artifacts/d3" / tag
    audit(run, 2, .20, "unmasked", legacy_validation=False)
    _, _, run_id, *_ = (run / "status").read_text().split()
    log = (run / f"gpu-train-{run_id}.log").read_text()
    markers = [l for l in step_metric_lines(log) if "grpo/reference_exact_match:1" in l and "grpo/actor_training_rows:64" in l]
    assert len(markers) == 2 and all(f"step:{n} -" in line for n,line in enumerate(markers,1))
    rows = advantages(run, 2)
    assert all(row["invalid_nonzero"] > 0 for row in rows.values())
    write_json(OUT / "unmasked-smoke.json", {"tag":tag,"native_exact_steps":2,"steps":rows})


def interval(values):
    margin = {3:4.30265273,5:2.77644511}[len(values)] * stdev(values) / len(values)**.5
    avg = mean(values)
    return {"values":values,"mean":avg,"lo":avg-margin,"hi":avg+margin}


def metrics(a, band):
    x = {str(step):100*a["validation"][str(step)][band]["strict_correct"] for step in STEPS}
    x["auc"] = (x["0"]+2*x["20"]+2*x["40"]+x["60"])/6
    x["gain"] = x["60"]-x["0"]
    x["auc_gain"] = x["auc"]-x["0"]
    return x


def tools(run):
    trace = {(r["step"],r["key"]):r["calls"] for r in records(run/"tq_probe.jsonl") if r["partition"]=="train"}
    phases = {"1-20": Counter(), "41-60": Counter(), "all": Counter()}
    for step in range(1,61):
        counts = Counter()
        for row in records(run/f"rollouts/{step}.jsonl"):
            calls = trace[step,row["uid"]]
            creates = [c for c in calls if c.get("t_create0") is not None]
            fault = [i for i,c in enumerate(calls) if c["status"] == "infra_error"]
            counts.update(trajectories=1, calls=len(calls), creates=len(creates),
                          create_attempts=sum(1+int(c["retried"]) for c in creates),
                          calls_in_first_turn=bool(calls) and "<tool_call>" in row["output"].split("\nassistant\n",1)[0],
                          fault_events=len(fault), continued_calls=sum(i+1 < len(calls) for i in fault))
        assert counts["trajectories"] == 64
        phases["all"].update(counts)
        if step <= 20:
            phases["1-20"].update(counts)
        if step >= 41:
            phases["41-60"].update(counts)
    def ratios(c):
        return {k:c[k]/c["trajectories"] for k in ("calls","creates","create_attempts","calls_in_first_turn")} | {
            "call_after_fault":c["continued_calls"]/c["fault_events"] if c["fault_events"] else None,
            "counts":c,
        }
    return {key:ratios(c) for key,c in phases.items()}


def report():
    runs = {}
    for rate,policy,seeds in [(20,p,range(42,47)) for p in POLICIES]+[(0,"mask_only",range(42,45))]:
        name = policy if rate else "zero"
        runs[name] = {}
        for seed in seeds:
            tag = f"d24-r1-formal-{policy}-r{rate}-s{seed}"
            a = read_json(OUT / f"{tag}.audit.json")
            run = ROOT / "artifacts/d3" / tag
            runs[name][seed] = {"accuracy":{band:metrics(a,band) for band in BANDS},"tools":tools(run)}
            if policy == "unmasked":
                rows = advantages(run,60)
                total = {k:sum(row[k] for row in rows.values()) for k in next(iter(rows.values()))}
                runs[name][seed].update({
                    "advantages":rows,"advantage_totals":total,
                    "invalid_negative_rate":total["negative"]/total["invalid"],
                    "invalid_positive_rate":total["positive"]/total["invalid"],
                    "invalid_negative_mean":total["negative_sum"]/total["negative"] if total["negative"] else None,
                    "invalid_positive_mean":total["positive_sum"]/total["positive"] if total["positive"] else None,
                    "fault_pairing":a["pair_schedules"],
                })
    prior = read_json(OUT / "relay40-41-details.json")
    for name, old in (("zero","zero"),("mask_only","mask20"),("exclude_min_k","exclude20")):
        for seed, run in runs[name].items():
            steps = prior["cohorts"][old][str(seed)]["steps"]
            run["advantages"] = {s: {"valid_nonzero":v["all_groups"]["overall"]["actual_abs"]["nonzero"],"invalid_nonzero":0}
                                 for s,v in steps.items()}

    pairs = {}
    for a,b in [("mask_only","unmasked"),("exclude_min_k","mask_only"),("exclude_min_k","unmasked")]+[("zero",x) for x in POLICIES]:
        seeds = sorted(runs[a].keys() & runs[b].keys())
        v = {band:{k:interval([runs[a][s]["accuracy"][band][k]-runs[b][s]["accuracy"][band][k] for s in seeds])
                   for k in ("0","20","40","60","gain","auc","auc_gain")} for band in BANDS}
        tool_delta = {}
        for key in ("calls","creates","create_attempts","calls_in_first_turn","call_after_fault"):
            paired = []
            for seed in seeds:
                av = runs[a][seed]["tools"]
                bv = runs[b][seed]["tools"]
                pts = (av["41-60"][key],av["1-20"][key],bv["41-60"][key],bv["1-20"][key])
                if all(x is not None for x in pts):
                    paired.append(pts[0]-pts[1]-pts[2]+pts[3])
            if len(paired) == len(seeds):
                tool_delta[key] = interval(paired)
        pairs[f"{a}-{b}"] = {"seeds":seeds,"accuracy_pp":v,"tool_change_difference":tool_delta}
    write_json(OUT / "unmasked-summary.json", {"runs":runs,"pairs":pairs,
              "call_after_fault_definition":"later recorded call in the same trajectory after infra_error"})


if __name__ == "__main__":
    {"smoke":smoke,"report":report}[sys.argv[1]](*sys.argv[2:])
