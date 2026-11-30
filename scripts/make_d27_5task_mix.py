"""Build a balanced, de-duplicated 5-task code-tool dataset (train + held-out test).

Tasks (1:1:1:1:1 stratified interleaving, unified R1 <<<answer>>> prompt format):
  1. d27_divisor_count             (project integer task, calibrated base ~18%)
  2. d27_conditional_sum           (project integer task, calibrated base ~11%)
  3. d27_rg_number_sorting         (Reasoning-Gym public benchmark, calibrated base ~28%)
  4. d27_rg_number_filtering       (Reasoning-Gym public benchmark, calibrated base ~28-56%)
  5. d27_rg_fraction_simplification(Reasoning-Gym public benchmark, calibrated base ~45-62%)

Default sizes:
  - Train: 120 unique questions per task = 600 questions (stratified in blocks of 5 so any prefix of
    5*k prompts has exact 1:1:1:1:1 task balance; e.g. 45 steps x 8 = 360 prompts = 72 per task).
  - Test : 40 unique held-out questions per task = 200 questions (strictly disjoint from train).

Usage on 406:
  PYTHONPATH=.:scripts:artifacts/d24/r1-full-screen/judge-deps \
    third_party/verl/.venv/bin/python scripts/make_d27_5task_mix.py artifacts/d24/d27-5task-data
"""
from hashlib import sha256
import json
from pathlib import Path
import random
import sys

from make_d24_calibration_data import conditional_sum, divisor_count

PREAMBLE = (
    "Solve the question below. If it can be solved with code, prefer to use run_python. "
    "Use only the Python standard library; NumPy is unavailable. Each call takes one complete "
    "Python script that prints its result. You may call run_python up to five times to compute "
    "or verify your answer. "
)
FORMAT = (
    "Give the actual result between <<< and >>> on the last line, with no text after it. "
    "Use the answer shape requested in the question. For example, if the actual result is the "
    "integer 42, the last line is exactly <<<42>>>."
)

RG_SPECS = (
    ("number_sorting", dict(min_numbers=5, max_numbers=10, min_decimals=1, max_decimals=2)),
    ("number_filtering", dict(min_numbers=5, max_numbers=9, min_decimals=1, max_decimals=3)),
    ("fraction_simplification", dict(min_value=20, max_value=1000, min_factor=5, max_factor=100)),
)


def build_integer_pool(gen_fn, source_name: str, total_needed: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    seen = set()
    items = []
    while len(items) < total_needed:
        q_text, ans = gen_fn(rng)
        norm_q = " ".join(q_text.split())
        if norm_q in seen:
            continue
        seen.add(norm_q)
        prompt = f"{PREAMBLE}{FORMAT}\n\nQuestion:\n{q_text}\nReturn only the integer answer inside <<< and >>>."
        items.append({
            "data_source": source_name,
            "question_key": norm_q,
            "prompt": [{"role": "user", "content": prompt}],
            "ability": "code-math",
            "reward_model": {"style": "rule", "ground_truth": f"{source_name}::{ans}"},
            "extra_info": {"task_type": source_name},
        })
    return items


def build_rg_pool(rg_mod, task_name: str, cfg: dict, total_needed: int, seed: int) -> list[dict]:
    source_name = f"d27_rg_{task_name}"
    ds = rg_mod.create_dataset(task_name, seed=seed, size=total_needed * 15, **cfg)
    seen = set()
    items = []
    for idx in range(len(ds)):
        entry = ds[idx]
        norm_q = " ".join(entry["question"].split())
        if norm_q in seen:
            continue
        assert ds.score_answer(entry["answer"], entry) == 1.0, f"Self-check failed for {task_name}"
        seen.add(norm_q)
        prompt = f"{PREAMBLE}{FORMAT}\n\nQuestion:\n{entry['question']}"
        items.append({
            "data_source": source_name,
            "question_key": norm_q,
            "prompt": [{"role": "user", "content": prompt}],
            "ability": "code-reasoning",
            "reward_model": {"style": "rule", "ground_truth": f"{source_name}::{entry['answer']}"},
            "extra_info": {
                "task_type": source_name,
                "rg_task": task_name,
                "rg_entry": json.dumps(entry, ensure_ascii=False, default=str),
            },
        })
        if len(items) == total_needed:
            break
    if len(items) < total_needed:
        raise RuntimeError(f"Only generated {len(items)}/{total_needed} unique items for {task_name}")
    return items


def to_verl_row(item: dict, idx: int, split: str) -> dict:
    extra = dict(item["extra_info"], index=idx, split=split)
    return {
        "data_source": item["data_source"],
        "prompt": item["prompt"],
        "ability": item["ability"],
        "reward_model": item["reward_model"],
        "extra_info": extra,
    }


def main(out_dir: Path, train_per_task: int = 120, test_per_task: int = 40):
    import pyarrow as pa
    import pyarrow.parquet as pq
    import reasoning_gym as rg

    total = train_per_task + test_per_task
    pools = {
        "d27_divisor_count": build_integer_pool(divisor_count, "d27_divisor_count", total, 2026112701),
        "d27_conditional_sum": build_integer_pool(conditional_sum, "d27_conditional_sum", total, 2026112702),
    }
    for offset, (rg_name, cfg) in enumerate(RG_SPECS, start=3):
        key = f"d27_rg_{rg_name}"
        pools[key] = build_rg_pool(rg, rg_name, cfg, total, 2026112700 + offset)

    task_names = list(pools.keys())
    train_by_task = {}
    test_rows = []
    train_q_keys = set()

    for t_name in task_names:
        items = pools[t_name]
        train_part = items[:train_per_task]
        test_part = items[train_per_task:train_per_task + test_per_task]
        for x in train_part:
            train_q_keys.add((t_name, x["question_key"]))
        for x in test_part:
            assert (t_name, x["question_key"]) not in train_q_keys, f"Overlap detected in {t_name}"
            test_rows.append(x)
        train_by_task[t_name] = train_part

    # Stratified interleaving: round i picks item i from each of the 5 tasks in shuffled order
    rng = random.Random(2026112799)
    train_interleaved = []
    for round_idx in range(train_per_task):
        block = [train_by_task[t][round_idx] for t in task_names]
        rng.shuffle(block)
        train_interleaved.extend(block)

    train_final = [to_verl_row(x, i, "train") for i, x in enumerate(train_interleaved)]
    test_final = [to_verl_row(x, i, "test") for i, x in enumerate(test_rows)]

    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train_5task_600.parquet"
    test_path = out_dir / "test_5task_200.parquet"
    pq.write_table(pa.Table.from_pylist(train_final), train_path)
    pq.write_table(pa.Table.from_pylist(test_final), test_path)

    manifest = {
        "tasks": task_names,
        "train_per_task": train_per_task,
        "test_per_task": test_per_task,
        "train_total": len(train_final),
        "test_total": len(test_final),
        "train_path": train_path.name,
        "train_sha256": sha256(train_path.read_bytes()).hexdigest(),
        "test_path": test_path.name,
        "test_sha256": sha256(test_path.read_bytes()).hexdigest(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    out = Path(sys.argv[1]).resolve()
    main(out)
