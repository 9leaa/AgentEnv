"""Free CPU offline pre-check for D27 shaped reward (1.0 / fmt / 0.0) on completed A1 logs.

Reads the 12 completed A1 runs (unrecoverable 30% faults on R1 pool, seeds 42-47) on 406,
re-scores each trajectory with three-tier Format + Accuracy rewards (fmt in {0.2, 0.3, 0.4}),
and measures how often `mask_only` assigns POSITIVE advantage to WRONG valid trajectories
(gradient sign flip / reward hacking) compared to `exclude_min_k`.

Also estimates G=8 group-drop rate and sign-flip rate by pairing adjacent groups with similar
difficulty or exact per-group replay.

Usage (on 406):
    PYTHONPATH=. third_party/verl/.venv/bin/python scripts/precheck_d27_shaped_signflip.py \
        --root ~/AgentEnv --out artifacts/d24/d27-shaped-precheck.json
"""
from argparse import ArgumentParser
from collections import defaultdict
import json
from math import comb
from pathlib import Path
from statistics import mean, stdev

from agentenv_adv.validity import is_trajectory_valid

EPS = 1e-6


def load_jsonl(path: Path):
    with path.open() as fh:
        return [json.loads(line) for line in fh]


def grpo_scalar_adv(rewards: list[float]) -> list[float]:
    if len(rewards) == 0:
        return []
    if len(rewards) == 1:
        return [rewards[0] / (1.0 + EPS)]
    mu = mean(rewards)
    sd = stdev(rewards)
    return [(r - mu) / (sd + EPS) for r in rewards]


def eval_group(group: list[dict], fmt_reward: float):
    """Return per-trajectory (mask_only_adv, exclude_min_k_adv, shaped_reward) for one group."""
    shaped = [
        1.0 if row["strict_correct"] else (fmt_reward if row["has_strict_format"] else 0.0)
        for row in group
    ]
    all_adv = grpo_scalar_adv(shaped)
    mask_adv = [a if row["valid"] else 0.0 for a, row in zip(all_adv, group, strict=True)]

    valid_idx = [i for i, row in enumerate(group) if row["valid"]]
    excl_adv = [0.0] * len(group)
    below_k = len(valid_idx) < 2
    if not below_k:
        valid_adv = grpo_scalar_adv([shaped[i] for i in valid_idx])
        for i, a in zip(valid_idx, valid_adv, strict=True):
            excl_adv[i] = a
    return shaped, mask_adv, excl_adv, below_k


def load_run_groups(run_dir: Path) -> list[list[dict]]:
    from scripts.grade_d24_r1_full import final_answer

    probes = {}
    for row in load_jsonl(run_dir / "tq_probe.jsonl"):
        if row.get("partition") == "train":
            probes[(row["step"], row["key"])] = row
    adv_rows = {(row["step"], row["key"]): row for row in load_jsonl(run_dir / "advantages.jsonl")}
    groups = []
    for step in range(1, 61):
        rollout_path = run_dir / "rollouts" / f"{step}.jsonl"
        if not rollout_path.is_file():
            continue
        by_prompt = defaultdict(list)
        for rec in load_jsonl(rollout_path):
            uid = rec["uid"]
            probe = probes[(step, uid)]
            adv = adv_rows[(step, uid)]
            valid = is_trajectory_valid(probe["calls"])
            has_fmt = bool(final_answer(rec["output"]))
            strict_ok = bool(rec["score"] >= 0.99)
            prompt_group = uid.rsplit("_", 2)[0]
            by_prompt[prompt_group].append({
                "uid": uid,
                "valid": valid,
                "strict_correct": strict_ok,
                "has_strict_format": has_fmt,
                "response_tokens": int(adv.get("response_tokens", 1)),
            })
        groups.extend(by_prompt.values())
    return groups


def summarize_groups(groups: list[list[dict]], fmt_reward: float) -> dict:
    total_valid = valid_correct = valid_fmt_wrong = valid_fmt_err = invalid_total = 0
    invalid_has_fmt = 0
    below_k_groups = 0

    # Sign-flip and token-share counters for mask_only vs exclude_min_k
    stats = {
        "mask_only": defaultdict(float),
        "exclude_min_k": defaultdict(float),
    }

    for group in groups:
        shaped, mask_adv, excl_adv, below_k = eval_group(group, fmt_reward)
        if below_k:
            below_k_groups += 1
        for row, r_val, a_m, a_e in zip(group, shaped, mask_adv, excl_adv, strict=True):
            toks = row["response_tokens"]
            if not row["valid"]:
                invalid_total += 1
                if row["has_strict_format"]:
                    invalid_has_fmt += 1
                continue
            total_valid += 1
            if row["strict_correct"]:
                valid_correct += 1
            elif row["has_strict_format"]:
                valid_fmt_wrong += 1
            else:
                valid_fmt_err += 1

            for name, adv_val in (("mask_only", a_m), ("exclude_min_k", a_e)):
                st = stats[name]
                if abs(adv_val) > 1e-6:
                    st["nz_trajs"] += 1
                    st["nz_tokens"] += toks
                    st["abs_adv_sum"] += abs(adv_val)
                    st["abs_adv_tok_sum"] += abs(adv_val) * toks
                if (not row["strict_correct"]) and adv_val > 1e-6:
                    st["wrong_pos_trajs"] += 1
                    st["wrong_pos_tokens"] += toks
                    st["wrong_pos_adv_sum"] += adv_val
                    st["wrong_pos_adv_tok_sum"] += adv_val * toks
                    if row["has_strict_format"]:
                        st["fmt_wrong_pos_trajs"] += 1
                # Pure sign flip: exclude gives <= 0 (0 or negative), mask_only gives > 0
                if name == "mask_only" and (not row["strict_correct"]) and a_m > 1e-6 and a_e <= 1e-6:
                    st["pure_fault_wrong_pos_trajs"] += 1
                    st["pure_fault_wrong_pos_tokens"] += toks
                    st["pure_fault_wrong_pos_adv_tok_sum"] += a_m * toks

    n_traj = total_valid + invalid_total
    p_inv = invalid_total / n_traj if n_traj else 0.0
    g8_below_k_theory = 8 * (p_inv ** 7) * (1 - p_inv) + (p_inv ** 8)

    out = {
        "format_reward": fmt_reward,
        "groups": len(groups),
        "trajectories": n_traj,
        "invalid_rate": round(p_inv, 4),
        "invalid_has_fmt_rate": round(invalid_has_fmt / invalid_total, 4) if invalid_total else 0.0,
        "valid_breakdown": {
            "total": total_valid,
            "strict_correct_pct": round(100 * valid_correct / total_valid, 2) if total_valid else 0.0,
            "fmt_ok_but_wrong_pct": round(100 * valid_fmt_wrong / total_valid, 2) if total_valid else 0.0,
            "fmt_err_pct": round(100 * valid_fmt_err / total_valid, 2) if total_valid else 0.0,
        },
        "g4_below_k_pct": round(100 * below_k_groups / len(groups), 2) if groups else 0.0,
        "g8_below_k_theory_pct": round(100 * g8_below_k_theory, 3),
    }
    for name in ("mask_only", "exclude_min_k"):
        st = stats[name]
        nz_tok = st["nz_tokens"] or 1.0
        abs_tok = st["abs_adv_tok_sum"] or 1.0
        nz_tr = st["nz_trajs"] or 1.0
        entry = {
            "nz_trajs": int(st["nz_trajs"]),
            "wrong_pos_trajs": int(st["wrong_pos_trajs"]),
            "wrong_pos_share_of_nz_trajs_pct": round(100 * st["wrong_pos_trajs"] / nz_tr, 2),
            "wrong_pos_share_of_nz_tokens_pct": round(100 * st["wrong_pos_tokens"] / nz_tok, 2),
            "wrong_pos_share_of_abs_adv_tok_pct": round(100 * st["wrong_pos_adv_tok_sum"] / abs_tok, 2),
            "wrong_pos_mean_adv": round(st["wrong_pos_adv_sum"] / st["wrong_pos_trajs"], 4) if st["wrong_pos_trajs"] else 0.0,
        }
        if name == "mask_only":
            entry["fault_induced_wrong_pos_trajs"] = int(st["pure_fault_wrong_pos_trajs"])
            entry["fault_induced_wrong_pos_token_pct"] = round(100 * st["pure_fault_wrong_pos_tokens"] / nz_tok, 2)
            entry["fault_induced_wrong_pos_adv_tok_pct"] = round(100 * st["pure_fault_wrong_pos_adv_tok_sum"] / abs_tok, 2)
        out[name] = entry

    delta_wrong_pos_tok = (
        out["mask_only"]["wrong_pos_share_of_nz_tokens_pct"]
        - out["exclude_min_k"]["wrong_pos_share_of_nz_tokens_pct"]
    )
    out["excess_wrong_pos_token_pct_mask_minus_excl"] = round(delta_wrong_pos_tok, 2)
    out["gate_recommendation"] = (
        "GO" if out["mask_only"]["fault_induced_wrong_pos_token_pct"] >= 15.0 else "BORDERLINE_OR_NO_GO"
    )
    return out


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--runs-glob", default="d26-skill-*-u30-s*")
    parser.add_argument("--formats", default="0.2,0.3,0.4")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    d3_dir = args.root / "artifacts" / "d3"
    run_dirs = sorted(
        p for p in d3_dir.glob(args.runs_glob)
        if p.is_dir() and ".stopped-" not in p.name and ".failed-" not in p.name and (p / "rollouts").is_dir()
    )
    if not run_dirs:
        raise SystemExit(f"No matching run directories under {d3_dir} for glob {args.runs_glob!r}")

    all_groups = []
    for run_dir in run_dirs:
        all_groups.extend(load_run_groups(run_dir))

    fmt_values = [float(x) for x in args.formats.split(",")]
    results = {
        "runs": [p.name for p in run_dirs],
        "num_runs": len(run_dirs),
        "sweeps": [summarize_groups(all_groups, fmt) for fmt in fmt_values],
    }

    text = json.dumps(results, indent=2, ensure_ascii=False)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
