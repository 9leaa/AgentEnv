"""Freeze and audit the paired 60-step R1 training matrix."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import mean
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from analyze_d24_tool_counts import summarize as legacy_tool_counts
from audit_d24_coverage import audit as audit_faults, compare, records
from audit_d24_qwen3_lora import adapter_at
from compare_d24_qwen3_lr import resolved_config

ROOT = Path(__file__).resolve().parents[1]
D24 = ROOT / "artifacts/d24"
OUT = D24 / "r1-formal"
STEPS = (0, 20, 40, 60)


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temp.replace(path)


def key(row):
    return row["reward_model"]["ground_truth"]


def category(prompt_id):
    return prompt_id.rsplit(":", 1)[0]


def order_hash(ids):
    return sha256(("".join(f"{item}\n" for item in ids)).encode()).hexdigest()


def matrix():
    rows = []
    anchors = {}
    for seed in range(42, 47):
        policies = ("mask_only", "exclude_min_k") if seed % 2 == 0 else ("exclude_min_k", "mask_only")
        for policy in policies:
            tag = f"d24-r1-formal-{policy}-r20-s{seed}"
            rows.append((tag, policy, 20, seed, anchors.setdefault(seed, tag)))
    rows.extend((f"d24-r1-formal-mask_only-r0-s{seed}", "mask_only", 0, seed, anchors[seed])
                for seed in range(42, 45))
    return rows


def preflight():
    reference = D24 / "r1-adaptive"
    assert (reference / "STATUS").read_text().strip() == "DONE_AT_120"
    assert "VERIFIED ALL" in (D24 / "qwen3-calibration/download.log").read_text()
    stage1 = read_json(reference / "stage1-report.json")
    stage2 = reference / "stage2.parquet"
    assert sha256(stage2.read_bytes()).hexdigest() == stage1["stage2"]["sha256"]
    pool = {key(row): row for row in pq.read_table(stage2).to_pylist()}
    initial = {key(row) for row in pq.read_table(reference / "train_pool.parquet").to_pylist()}
    assert len(pool) == 843 and set(pool) == initial | stage1["admitted"].keys()
    assert len({category(item) for item in pool}) == 23
    val = reference / "fixed_validation.parquet"
    assert sha256(val.read_bytes()).hexdigest() == stage1["fixed_validation"]["sha256"]
    heldout = pq.read_table(val).to_pylist()
    assert len(heldout) == len({key(row) for row in heldout}) == 224 and not set(pool).intersection(map(key, heldout))
    train_text = {" ".join(row["prompt"][0]["content"].split()) for row in pool.values()}
    assert len(train_text) == 843 and not train_text.intersection(" ".join(row["prompt"][0]["content"].split()) for row in heldout)

    rng = random.Random(42)
    ordered = sorted(pool)
    rng.shuffle(ordered)
    ordered += rng.sample(ordered, 117)
    assert len(ordered) == 960 and len(set(ordered[843:])) == 117
    screening = read_json(D24 / "r1-full-screen/selection.json")["categories"]
    bands = {task: ("low" if row["strict_correct_rate"] < 0.20 else
                    "high" if row["strict_correct_rate"] > 0.70 else "mid")
             for task, row in screening.items() if "strict_correct_rate" in row}
    assert {category(key(row)) for row in heldout} <= bands.keys()
    path = OUT / "train.parquet"
    manifest = {
        "seed": 42, "questions": len(pool), "slots": len(ordered), "order_sha256": order_hash(ordered),
        "eval_path": str(val), "eval_sha256": stage1["fixed_validation"]["sha256"],
        "prompt_limit": read_json(reference / "manifest.json")["prompt_limit"],
        "accuracy_bands": {task: bands[task] for task in sorted({category(key(row)) for row in heldout})},
    }
    if (OUT / "manifest.json").is_file():
        assert [key(row) for row in pq.read_table(path).to_pylist()] == ordered
        assert read_json(OUT / "manifest.json") == {**manifest, "train_sha256": sha256(path.read_bytes()).hexdigest()}
    else:
        pq.write_table(pa.Table.from_pylist([pool[item] for item in ordered]), path)
        write_json(OUT / "manifest.json", {**manifest, "train_sha256": sha256(path.read_bytes()).hexdigest()})
    (OUT / "plan.tsv").write_text("".join("\t".join(map(str, row)) + "\n" for row in matrix()))
    write_json(OUT / "legacy-tool-counts.json", legacy_tool_counts(ROOT))


def invocation_counts(j):
    calls = j["calls"]
    creates = [call for call in calls if call.get("t_create0") is not None]
    return {"tool_calls": len(calls), "create_opportunities": len(creates),
            "create_attempts": sum(1 + int(call["retried"]) for call in creates)}


def histograms():
    return {name: Counter() for name in ("tool_calls", "create_opportunities", "create_attempts")}


def describe(hist):
    return {"histograms": hist, "means": {name: sum(value*n for value, n in counts.items())/counts.total()
                                         for name, counts in hist.items()}}


def accept(tag):
    if tag.startswith("d24-r1-formal-unmasked-r20-s"):
        seed = int(tag.rsplit("s", 1)[-1])
        assert seed in range(42, 47)
        policy, rate = "unmasked", 20
        anchor = f"d24-r1-formal-mask_only-r20-s{seed}"
    else:
        tag, policy, rate, seed, anchor = next(row for row in matrix() if row[0] == tag)
    run = ROOT / "artifacts/d3" / tag
    ckpt = ROOT / "checkpoints" / f"grpo_d3_{tag}"
    base = ROOT / "checkpoints" / f"grpo_d3_{anchor}"
    retry_base = ROOT / "checkpoints" / f"grpo_d3_{tag}-judge-error"
    if tag == anchor and (retry_base / "global_step_0").is_dir():
        base = retry_base
    manifest = read_json(OUT / "manifest.json")
    path = OUT / "train.parquet"
    val = Path(manifest["eval_path"])
    assert sha256(path.read_bytes()).hexdigest() == manifest["train_sha256"]
    assert sha256(val.read_bytes()).hexdigest() == manifest["eval_sha256"]
    train = pq.read_table(path).to_pylist()
    ordered = [key(row) for row in train]
    assert order_hash(ordered) == manifest["order_sha256"]
    heldout = {key(row): row["prompt"][0]["content"] for row in pq.read_table(val).to_pylist()}
    cfg, lr = resolved_config(run)
    actor = cfg["actor_rollout_ref"]
    model = actor["model"]
    assert lr == 1e-5 and model["path"].endswith("/Qwen3-1.7B-70d244cc")
    assert (model["lora_rank"], model["lora_alpha"]) == (16, 32)
    assert cfg["data"]["seed"] == seed and cfg["data"]["shuffle"] is False
    assert cfg["data"]["apply_chat_template_kwargs"]["enable_thinking"] is False
    assert cfg["trainer"]["total_training_steps"] == 60 and cfg["algorithm"]["grpo_min_k"] == 2
    assert cfg["algorithm"]["grpo_failure_policy"] == policy
    _, init = adapter_at(ckpt, 0)
    _, expected = adapter_at(base, 0)
    assert len(init) == 392 and init.keys() == expected.keys()
    assert all(torch.equal(value, expected[name]) for name, value in init.items())
    for step in STEPS[1:]:
        _, updated = adapter_at(ckpt, step)
        assert updated.keys() == init.keys() and any(not torch.equal(init[name], v) for name, v in updated.items())

    summary = audit_faults(run, 60, rate / 100, policy, legacy_validation=False)
    traces = defaultdict(dict)
    for trace in records(run / "tq_probe.jsonl"):
        traces[trace["partition"], trace["step"]][trace["key"]] = trace
    by_category, by_step_and_category = defaultdict(histograms), defaultdict(lambda: defaultdict(histograms))
    for step in range(1, 61):
        rows = records(run / f"rollouts/{step}.jsonl")
        expected_ids = Counter(ordered[(step - 1)*16:step*16])
        assert Counter(row["gts"] for row in rows) == {k: 4*n for k, n in expected_ids.items()}, step
        t = traces["train", step]
        assert set(t) == {row["uid"] for row in rows} and len(t) == 64
        for row in rows:
            task = category(row["gts"])
            for name, value in invocation_counts(t[row["uid"]]).items():
                by_category[task][name][value] += 1
                by_step_and_category[step][task][name][value] += 1
    validation = {}
    for step in STEPS:
        t = traces["val", step]
        rows = records(run / f"validation/{step}.jsonl")
        assert len(t) == len(rows) == 896 and {row["uid"] for row in rows} == set(t)
        assert Counter(row["gts"] for row in rows) == {k: 4 for k in heldout}
        assert all("fault_assignment" not in row and not any(c.get("injected") for c in row["calls"]) for row in t.values())
        scores = defaultdict(list)
        for row in rows:
            assert heldout[row["gts"]] in row["input"] and row["strict_correct"] in (0, 1)
            score = row["strict_correct"]
            scores["overall"].append(score)
            scores[manifest["accuracy_bands"][category(row["gts"])]].append(score)
        validation[step] = {band: {"strict_correct": mean(values), "rollouts": len(values)} for band, values in scores.items()}
    out = {"tag": tag, "policy": policy, "rate": rate, "seed": seed, "order_sha256": manifest["order_sha256"],
           "initial_adapter": {"source": base.name, "tensors": len(init)}, "validation": validation, "fault_audit": summary,
           "train_tool_by_category": {task: describe(hist) for task, hist in by_category.items()},
           "train_tool_by_step_and_category": {step: {task: describe(hist) for task, hist in by_task.items()}
                                               for step, by_task in by_step_and_category.items()}}
    if policy == "unmasked":
        out["pair_schedules"] = {}
        for peer in ("mask_only", "exclude_min_k"):
            other = f"d24-r1-formal-{peer}-r20-s{seed}"
            assert (OUT / f"{other}.audit.json").is_file()
            matched = compare(ROOT / "artifacts/d3" / other, run)
            assert matched["shared_sessions"] == 3840 and matched["shared_creates"] > 0
            _, checkpoint = adapter_at(ROOT / "checkpoints" / f"grpo_d3_{other}", 0)
            assert checkpoint.keys() == init.keys() and all(torch.equal(v, checkpoint[k]) for k,v in init.items())
            out["pair_schedules"][peer] = {"with": other, **matched}
    elif rate == 20:
        other = next(row[0] for row in matrix() if row[2:4] == (rate, seed) and row[1] != policy)
        if (OUT / f"{other}.audit.json").is_file():
            out["pair_schedule"] = {"with": other, **compare(ROOT / "artifacts/d3" / other, run)}
            assert out["pair_schedule"]["shared_sessions"] == 3840
    write_json(OUT / f"{tag}.audit.json", out)


def report():
    runs = {tag: read_json(OUT / f"{tag}.audit.json") for tag, *_ in matrix()}
    cohorts = defaultdict(list)
    for row in runs.values():
        cohorts[row["rate"], row["policy"]].append(row)
    bands = ("overall", "low", "mid", "high")
    means = [{"rate": rate, "policy": policy, "seeds": len(rows),
              "validation": {s: {band: mean(r["validation"][str(s)][band]["strict_correct"] for r in rows)
                                 for band in bands} for s in STEPS}} for (rate, policy), rows in sorted(cohorts.items())]
    pairs = []
    for seed in range(42, 47):
        a, b = [runs[f"d24-r1-formal-{name}-r20-s{seed}"] for name in ("mask_only", "exclude_min_k")]
        assert a.get("pair_schedule") or b.get("pair_schedule")
        def tool_diff(left, right):
            return {task: {name: metrics["means"][name] - left[task]["means"][name] for name in metrics["means"]}
                    for task, metrics in right.items()}
        pairs.append({"seed": seed, "fault_schedule": a.get("pair_schedule") or b.get("pair_schedule"),
                      "accuracy_delta": {s: {band: b["validation"][str(s)][band]["strict_correct"] -
                                            a["validation"][str(s)][band]["strict_correct"] for band in bands} for s in STEPS},
                      "tool_delta_by_category": tool_diff(a["train_tool_by_category"], b["train_tool_by_category"]),
                      "tool_delta_by_step_and_category": {str(s): tool_diff(a["train_tool_by_step_and_category"][str(s)],
                                                                           b["train_tool_by_step_and_category"][str(s)])
                                                          for s in range(1, 61)}})
    write_json(OUT / "summary.json", {"cohorts": means, "paired_exclude_minus_mask": pairs, "runs": len(runs)})


if __name__ == "__main__":
    {"preflight": preflight, "accept": accept, "report": report}[sys.argv[1]](*sys.argv[2:])
