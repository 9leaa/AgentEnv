"""Summarize overall, subset, and per-task curves + 3-policy paired stats for D27 5-task runs."""
from argparse import ArgumentParser
from collections import defaultdict
import json
import math
from pathlib import Path
import re
from statistics import mean, stdev

from summarize_d27_divisor_probe import analyze_training_mechanism, load_jsonl

# Exact two-sided 95% Student-t critical values t_{0.975, df}
T_CRIT_95 = {
    1: 12.706205,
    2: 4.302653,
    3: 3.182446,
    4: 2.776445,
    5: 2.570582,
    6: 2.446912,
    7: 2.364624,
    8: 2.306004,
    9: 2.262157,
    10: 2.228139,
}


def trapz_auc(steps: list[int], values_by_step: dict[str, float]) -> float:
    span = steps[-1] - steps[0]
    area = sum(
        0.5 * (values_by_step[str(a)] + values_by_step[str(b)]) * (b - a)
        for a, b in zip(steps, steps[1:])
    )
    return round(area / span, 2)


def add_auc_and_net(curve: dict[str, float], steps: list[int]) -> dict:
    out = dict(curve)
    if len(steps) >= 2:
        auc = trapz_auc(steps, curve)
        s0 = curve[str(steps[0])]
        out["auc_strict_correct"] = auc
        out["net_auc_strict_correct"] = round(auc - s0, 2)
    return out


def eval_curve_by_task(run_dir: Path) -> dict:
    val_dir = run_dir / "validation"
    steps = sorted(int(p.stem) for p in val_dir.glob("*.jsonl") if p.stem.isdigit())
    overall = {}
    overall_strict = {}
    rg3_strict = {}
    learn4_strict = {}
    per_task = defaultdict(dict)

    for s in steps:
        rows = load_jsonl(val_dir / f"{s}.jsonl")
        overall[str(s)] = {
            metric: round(100 * mean(float(r[metric]) for r in rows if metric in r), 2)
            for metric in ("strict_correct", "has_strict_format", "executed_ok")
            if any(metric in r for r in rows)
        }
        overall_strict[str(s)] = overall[str(s)]["strict_correct"]

        grouped = defaultdict(list)
        rg_rows, learn_rows = [], []
        for r in rows:
            gts = str(r.get("gts") or "")
            src = r.get("data_source") or (gts.split("::", 1)[0] if "::" in gts else "unknown")
            grouped[src].append(r)
            if src.startswith("d27_rg_"):
                rg_rows.append(r)
            if src != "d27_conditional_sum":
                learn_rows.append(r)

        if rg_rows:
            rg3_strict[str(s)] = round(100 * mean(float(r["strict_correct"]) for r in rg_rows), 2)
        if learn_rows:
            learn4_strict[str(s)] = round(100 * mean(float(r["strict_correct"]) for r in learn_rows), 2)
        for src, s_rows in sorted(grouped.items()):
            per_task[src][str(s)] = round(100 * mean(float(r["strict_correct"]) for r in s_rows), 2)

    if len(steps) >= 2:
        overall["auc_strict_correct"] = trapz_auc(steps, overall_strict)
        overall["net_auc_strict_correct"] = round(overall["auc_strict_correct"] - overall_strict[str(steps[0])], 2)
        for src in list(per_task):
            per_task[src] = add_auc_and_net(per_task[src], steps)

    return {
        "overall": overall,
        "public_rg_3task": add_auc_and_net(rg3_strict, steps) if rg3_strict else {},
        "learnable_4task": add_auc_and_net(learn4_strict, steps) if learn4_strict else {},
        "per_task": dict(per_task),
    }


def summarize_paired_series(values: list[float]) -> dict:
    n = len(values)
    if n == 0:
        return {"n": 0}
    mu = mean(values)
    pos = sum(1 for v in values if v > 0)
    neg = sum(1 for v in values if v < 0)
    if n == 1:
        return {"n": 1, "mean": round(mu, 2), "pos_seeds": pos, "neg_seeds": neg, "values": [round(v, 2) for v in values]}
    sd = stdev(values)
    se = sd / math.sqrt(n)
    t_crit = T_CRIT_95.get(n - 1, 1.96)
    half = t_crit * se
    return {
        "n": n,
        "mean": round(mu, 2),
        "sd": round(sd, 2),
        "se": round(se, 2),
        "ci95": [round(mu - half, 2), round(mu + half, 2)],
        "pos_seeds": pos,
        "neg_seeds": neg,
        "values": [round(v, 2) for v in values],
    }


def pair_two_arms(arm_hi: dict, arm_lo: dict, seed: int) -> dict:
    ohi, olo = arm_hi["overall"], arm_lo["overall"]
    steps = sorted((int(k) for k in ohi if k.isdigit() and k in olo))
    s0 = str(steps[0]) if steps else "0"
    overall_step_d = {str(s): round(ohi[str(s)]["strict_correct"] - olo[str(s)]["strict_correct"], 2) for s in steps}
    s0_d = overall_step_d.get(s0, 0.0)
    overall_net_step_d = {k: round(v - s0_d, 2) for k, v in overall_step_d.items()}

    def subset_delta(key: str) -> dict:
        shi, slo = arm_hi.get(key, {}), arm_lo.get(key, {})
        sub_steps = {str(s): round(shi[str(s)] - slo[str(s)], 2) for s in steps if str(s) in shi and str(s) in slo}
        return {
            **sub_steps,
            "auc_delta": round(shi.get("auc_strict_correct", 0) - slo.get("auc_strict_correct", 0), 2),
            "net_auc_delta": round(shi.get("net_auc_strict_correct", 0) - slo.get("net_auc_strict_correct", 0), 2),
        }

    task_deltas = {}
    for src in sorted(arm_hi["per_task"]):
        thi = arm_hi["per_task"].get(src, {})
        tlo = arm_lo["per_task"].get(src, {})
        task_deltas[src] = {
            **{str(s): round(thi[str(s)] - tlo[str(s)], 2) for s in steps if str(s) in thi and str(s) in tlo},
            "auc_delta": round(thi.get("auc_strict_correct", 0) - tlo.get("auc_strict_correct", 0), 2),
            "net_auc_delta": round(thi.get("net_auc_strict_correct", 0) - tlo.get("net_auc_strict_correct", 0), 2),
        }

    return {
        "seed": seed,
        "overall_strict_delta": overall_step_d,
        "overall_net_strict_delta": overall_net_step_d,
        "overall_auc_strict_delta": round(ohi.get("auc_strict_correct", 0) - olo.get("auc_strict_correct", 0), 2),
        "overall_net_auc_strict_delta": round(
            ohi.get("net_auc_strict_correct", 0) - olo.get("net_auc_strict_correct", 0), 2
        ),
        "public_rg_3task_delta": subset_delta("public_rg_3task"),
        "learnable_4task_delta": subset_delta("learnable_4task"),
        "per_task_strict_delta": task_deltas,
    }


def aggregate_pairs(pairs: list[dict]) -> dict:
    if not pairs:
        return {"n_seeds": 0}
    steps = sorted(pairs[0]["overall_strict_delta"].keys(), key=int)
    s_last = steps[-1]
    s_mid = "30" if "30" in steps else steps[len(steps) // 2]
    tasks = sorted(pairs[0]["per_task_strict_delta"].keys())
    return {
        "n_seeds": len(pairs),
        "seeds": [p["seed"] for p in pairs],
        "overall_auc_delta": summarize_paired_series([p["overall_auc_strict_delta"] for p in pairs]),
        "overall_net_auc_delta": summarize_paired_series([p["overall_net_auc_strict_delta"] for p in pairs]),
        f"overall_step_{s_mid}_delta": summarize_paired_series([p["overall_strict_delta"][s_mid] for p in pairs]),
        f"overall_step_{s_last}_delta": summarize_paired_series([p["overall_strict_delta"][s_last] for p in pairs]),
        "public_rg_3task_auc_delta": summarize_paired_series([p["public_rg_3task_delta"]["auc_delta"] for p in pairs]),
        "public_rg_3task_net_auc_delta": summarize_paired_series(
            [p["public_rg_3task_delta"]["net_auc_delta"] for p in pairs]
        ),
        f"public_rg_3task_step_{s_mid}_delta": summarize_paired_series(
            [p["public_rg_3task_delta"][s_mid] for p in pairs]
        ),
        f"public_rg_3task_step_{s_last}_delta": summarize_paired_series(
            [p["public_rg_3task_delta"][s_last] for p in pairs]
        ),
        "learnable_4task_auc_delta": summarize_paired_series([p["learnable_4task_delta"]["auc_delta"] for p in pairs]),
        "per_task_auc_delta": {
            t: summarize_paired_series([p["per_task_strict_delta"][t]["auc_delta"] for p in pairs]) for t in tasks
        },
        f"per_task_step_{s_last}_delta": {
            t: summarize_paired_series([p["per_task_strict_delta"][t][s_last] for p in pairs]) for t in tasks
        },
    }


def verify_seed_fairness(run_dirs: dict[str, Path]) -> dict:
    policies = sorted(run_dirs)
    fault_sigs = {}
    val_inj = {}
    train_counts = {}
    for pol, rdir in sorted(run_dirs.items()):
        rows = load_jsonl(rdir / "tq_probe.jsonl")
        tr = [r for r in rows if r.get("partition") == "train"]
        va = [r for r in rows if r.get("partition") != "train"]
        train_counts[pol] = len(tr)
        val_inj[pol] = sum(1 for r in va for c in r.get("calls", ()) if c.get("injected"))
        by_step = defaultdict(list)
        for r in tr:
            fa = r.get("fault_assignment") or {}
            sig = (fa.get("key"), fa.get("prompt_key"), fa.get("targeted"))
            by_step[int(r["step"])].append(sig)
        fault_sigs[pol] = {s: sorted(v) for s, v in sorted(by_step.items())}
    ref = fault_sigs[policies[0]]
    return {
        "policies": policies,
        "train_rows": train_counts,
        "val_injected": val_inj,
        "prompts_and_fault_buckets_identical": all(fault_sigs[p] == ref for p in policies[1:]),
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--glob", default="d27-5task8x8-*-s*")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    d3 = args.root / "artifacts" / "d3"
    pat = re.compile(
        r"^d27-5task8x8-(?P<policy>mask_only|exclude_min_k|unmasked)-u(?P<u_pct>\d+)-p(?P<p_rew>[0-9.]+)-s(?P<seed>\d+)$"
    )
    by_seed = defaultdict(dict)
    dirs_by_seed = defaultdict(dict)
    for run_dir in sorted(d3.glob(args.glob)):
        if not run_dir.is_dir() or "smoke" in run_dir.name or ".failed-" in run_dir.name or ".stopped-" in run_dir.name:
            continue
        m = pat.match(run_dir.name)
        if not m or not (run_dir / "validation").is_dir() or not (run_dir / "advantages.jsonl").is_file():
            continue
        status_file = run_dir / "status"
        if not status_file.is_file() or not status_file.read_text().startswith("EXIT 0"):
            continue
        policy = m.group("policy")
        seed = int(m.group("seed"))
        ev = eval_curve_by_task(run_dir)
        by_seed[seed][policy] = {
            "tag": run_dir.name,
            **ev,
            "mechanism": analyze_training_mechanism(run_dir, policy),
        }
        dirs_by_seed[seed][policy] = run_dir

    # Backward-compatible paired_exclude_minus_mask + full 3-way comparisons
    legacy_paired = []
    comparisons = {
        "exclude_min_k_minus_mask_only": ("exclude_min_k", "mask_only", []),
        "mask_only_minus_unmasked": ("mask_only", "unmasked", []),
        "exclude_min_k_minus_unmasked": ("exclude_min_k", "unmasked", []),
    }
    fairness = {}
    for seed, arms in sorted(by_seed.items()):
        fairness[str(seed)] = verify_seed_fairness(dirs_by_seed[seed])
        for _, (hi, lo, bucket) in comparisons.items():
            if hi in arms and lo in arms:
                bucket.append(pair_two_arms(arms[hi], arms[lo], seed))
        if "mask_only" in arms and "exclude_min_k" in arms:
            p = pair_two_arms(arms["exclude_min_k"], arms["mask_only"], seed)
            legacy_paired.append({
                "seed": seed,
                "overall_strict_delta_excl_minus_mask": p["overall_strict_delta"],
                "overall_auc_strict_delta": p["overall_auc_strict_delta"],
                "per_task_strict_delta_excl_minus_mask": p["per_task_strict_delta"],
                "mask_wrong_pos_token_pct": arms["mask_only"]["mechanism"]["wrong_valid_pos_adv_token_pct"],
                "excl_wrong_pos_token_pct": arms["exclude_min_k"]["mechanism"]["wrong_valid_pos_adv_token_pct"],
                "excl_groups_below_min_k": arms["exclude_min_k"]["mechanism"]["groups_below_min_k"],
            })

    mechanism_by_policy = {}
    for pol in ("unmasked", "mask_only", "exclude_min_k"):
        m_list = [arms[pol]["mechanism"] for _, arms in sorted(by_seed.items()) if pol in arms]
        if m_list:
            mechanism_by_policy[pol] = {
                "n_seeds": len(m_list),
                "invalid_neg_adv_token_pct_mean": round(mean(m["invalid_neg_adv_token_pct"] for m in m_list), 2),
                "fault_induced_wrong_pos_adv_token_pct_mean": round(
                    mean(m["fault_induced_wrong_pos_adv_token_pct"] for m in m_list), 2
                ),
                "fault_induced_pos_adv_token_pct_mean": round(
                    mean(m["fault_induced_pos_adv_token_pct"] for m in m_list), 2
                ),
                "fault_sign_flip_neg_to_pos_token_pct_mean": round(
                    mean(m["fault_sign_flip_neg_to_pos_token_pct"] for m in m_list), 2
                ),
                "fault_zero_to_pos_token_pct_mean": round(
                    mean(m["fault_zero_to_pos_token_pct"] for m in m_list), 2
                ),
                "wrong_valid_pos_adv_token_pct_mean": round(mean(m["wrong_valid_pos_adv_token_pct"] for m in m_list), 2),
                "groups_below_min_k_total": sum(m["groups_below_min_k"] for m in m_list),
                "groups_total": sum(m["groups"] for m in m_list),
            }

    summary = {
        "fairness_by_seed": fairness,
        "mechanism_by_policy": mechanism_by_policy,
        "aggregate_comparisons": {
            name: aggregate_pairs(bucket) for name, (_, _, bucket) in comparisons.items()
        },
        "per_seed_comparisons": {
            name: bucket for name, (_, _, bucket) in comparisons.items()
        },
        "by_seed": {str(k): v for k, v in sorted(by_seed.items())},
        "paired_exclude_minus_mask": legacy_paired,
    }
    text = json.dumps(summary, indent=2, ensure_ascii=False)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
