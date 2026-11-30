"""Summarize D27 divisor_count probe / multi-seed runs and verify sign-flip mechanism."""
from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
import re
from statistics import mean, stdev

from agentenv_adv.validity import is_trajectory_valid

EPS = 1e-6


def load_jsonl(path: Path):
    with path.open() as fh:
        return [json.loads(line) for line in fh]


def grpo_adv(scores: list[float]) -> list[float]:
    if len(scores) == 0:
        return []
    if len(scores) == 1:
        return [scores[0] / (1.0 + EPS)]
    mu = mean(scores)
    sd = stdev(scores)
    return [(s - mu) / (sd + EPS) for s in scores]


def analyze_training_mechanism(run_dir: Path, policy: str) -> dict:
    probes = {
        (r["step"], r["key"]): r
        for r in load_jsonl(run_dir / "tq_probe.jsonl")
        if r.get("partition") == "train"
    }
    advs = {(r["step"], r["key"]): r for r in load_jsonl(run_dir / "advantages.jsonl")}
    by_step_group = defaultdict(list)
    for (step, key), a_row in advs.items():
        p_row = probes[(step, key)]
        uid = key.rsplit("_", 2)[0]
        by_step_group[(step, uid)].append({
            "reward": float(a_row["reward"]),
            "valid": is_trajectory_valid(p_row["calls"]),
            "tokens": int(a_row.get("response_tokens", 1)),
            "train_tokens": int(a_row.get("training_tokens", 0)),
        })

    below_k = 0
    nz_trajs = wrong_pos_trajs = wrong_pos_tokens = nz_tokens = 0
    fault_pos_trajs = fault_pos_tokens = flip_neg_to_pos_tokens = zero_to_pos_tokens = 0
    fault_wrong_pos_trajs = fault_wrong_pos_tokens = 0
    active_nz_trajs = active_nz_tokens = inv_neg_trajs = inv_neg_tokens = 0
    for (_, _), grp in by_step_group.items():
        scores = [x["reward"] for x in grp]
        v_idx = [i for i, x in enumerate(grp) if x["valid"]]
        if len(v_idx) < 2:
            below_k += 1
        clean_eff = [0.0] * len(grp)
        if len(v_idx) >= 2:
            for idx, val in zip(v_idx, grpo_adv([scores[i] for i in v_idx]), strict=True):
                clean_eff[idx] = val

        if policy == "mask_only":
            raw = grpo_adv(scores)
            eff = [a if x["valid"] else 0.0 for a, x in zip(raw, grp, strict=True)]
        elif policy == "exclude_min_k":
            eff = list(clean_eff)
        else:
            eff = grpo_adv(scores)

        for x, a, a_clean in zip(grp, eff, clean_eff, strict=True):
            toks = x["train_tokens"] if x["train_tokens"] > 0 else (x["tokens"] if x["valid"] else 0)
            if abs(a) > 1e-6 and toks > 0:
                active_nz_trajs += 1
                active_nz_tokens += toks
                if not x["valid"] and a < -1e-6:
                    inv_neg_trajs += 1
                    inv_neg_tokens += toks
            if not x["valid"]:
                continue
            if abs(a) > 1e-6:
                nz_trajs += 1
                nz_tokens += x["tokens"]
            # Counterfactual 2nd-order pollution: valid trajectory gets a > 0 ONLY because invalid rows stayed in group stats
            if a > 1e-6 and a_clean <= 1e-6:
                fault_pos_trajs += 1
                fault_pos_tokens += x["tokens"]
                if x["reward"] < 0.99:
                    fault_wrong_pos_trajs += 1
                    fault_wrong_pos_tokens += x["tokens"]
                if a_clean < -1e-6:
                    flip_neg_to_pos_tokens += x["tokens"]
                else:
                    zero_to_pos_tokens += x["tokens"]
            # Legacy gross count (includes intended 0.5 > 0.0_code_error process signal)
            if x["reward"] < 0.99 and a > 1e-6:
                wrong_pos_trajs += 1
                wrong_pos_tokens += x["tokens"]

    return {
        "groups": len(by_step_group),
        "groups_below_min_k": below_k,
        "active_nonzero_trajs": active_nz_trajs,
        "invalid_neg_adv_trajs": inv_neg_trajs,
        "invalid_neg_adv_token_pct": round(100 * inv_neg_tokens / (active_nz_tokens or 1), 2),
        "valid_nonzero_trajs": nz_trajs,
        "fault_induced_wrong_pos_adv_trajs": fault_wrong_pos_trajs,
        "fault_induced_wrong_pos_adv_token_pct": round(100 * fault_wrong_pos_tokens / (nz_tokens or 1), 2),
        "fault_induced_pos_adv_trajs": fault_pos_trajs,
        "fault_induced_pos_adv_token_pct": round(100 * fault_pos_tokens / (nz_tokens or 1), 2),
        "fault_sign_flip_neg_to_pos_token_pct": round(100 * flip_neg_to_pos_tokens / (nz_tokens or 1), 2),
        "fault_zero_to_pos_token_pct": round(100 * zero_to_pos_tokens / (nz_tokens or 1), 2),
        "wrong_valid_pos_adv_trajs": wrong_pos_trajs,
        "wrong_valid_pos_adv_token_pct": round(100 * wrong_pos_tokens / (nz_tokens or 1), 2),
    }


def eval_curve(run_dir: Path) -> dict:
    val_dir = run_dir / "validation"
    steps = sorted(int(p.stem) for p in val_dir.glob("*.jsonl") if p.stem.isdigit())
    out = {}
    for s in steps:
        rows = load_jsonl(val_dir / f"{s}.jsonl")
        out[str(s)] = {
            metric: round(100 * mean(float(r[metric]) for r in rows if metric in r), 2)
            for metric in ("strict_correct", "lenient_correct", "has_strict_format", "executed_ok")
            if any(metric in r for r in rows)
        }
    if len(steps) >= 2:
        span = steps[-1] - steps[0]
        for metric in ("strict_correct", "lenient_correct"):
            area = sum(
                0.5 * (out[str(a)][metric] + out[str(b)][metric]) * (b - a)
                for a, b in zip(steps, steps[1:])
            )
            out[f"auc_{metric}"] = round(area / span, 2)
    return out


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--glob", default="d27-div8x8-*-s*")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    d3 = args.root / "artifacts" / "d3"
    pat = re.compile(r"^d27-div8x8-(?P<policy>mask_only|exclude_min_k|unmasked)-u(?P<u_pct>\d+)-p(?P<p_rew>[0-9.]+)-s(?P<seed>\d+)$")
    by_seed = defaultdict(dict)
    for run_dir in sorted(d3.glob(args.glob)):
        if not run_dir.is_dir() or "smoke" in run_dir.name or ".failed-" in run_dir.name:
            continue
        m = pat.match(run_dir.name)
        if not m or not (run_dir / "validation").is_dir():
            continue
        policy = m.group("policy")
        seed = int(m.group("seed"))
        by_seed[seed][policy] = {
            "tag": run_dir.name,
            "eval": eval_curve(run_dir),
            "mechanism": analyze_training_mechanism(run_dir, policy),
        }

    paired = []
    for seed, arms in sorted(by_seed.items()):
        if "mask_only" in arms and "exclude_min_k" in arms:
            em = arms["mask_only"]["eval"]
            ee = arms["exclude_min_k"]["eval"]
            steps = [k for k in ee if k.isdigit() and k in em]
            paired.append({
                "seed": seed,
                "strict_delta_excl_minus_mask": {s: round(ee[s]["strict_correct"] - em[s]["strict_correct"], 2) for s in steps},
                "lenient_delta_excl_minus_mask": {s: round(ee[s]["lenient_correct"] - em[s]["lenient_correct"], 2) for s in steps},
                "auc_strict_delta": round(ee.get("auc_strict_correct", 0) - em.get("auc_strict_correct", 0), 2),
                "auc_lenient_delta": round(ee.get("auc_lenient_correct", 0) - em.get("auc_lenient_correct", 0), 2),
                "mask_wrong_pos_token_pct": arms["mask_only"]["mechanism"]["wrong_valid_pos_adv_token_pct"],
                "excl_wrong_pos_token_pct": arms["exclude_min_k"]["mechanism"]["wrong_valid_pos_adv_token_pct"],
                "excl_groups_below_min_k": arms["exclude_min_k"]["mechanism"]["groups_below_min_k"],
            })

    summary = {"by_seed": dict(sorted(by_seed.items())), "paired_exclude_minus_mask": paired}
    text = json.dumps(summary, indent=2, ensure_ascii=False)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
