"""Prepare disjoint R1 training, adaptive admissions, and fixed evaluation prompts."""
from collections import defaultdict
from contextlib import chdir
from dataclasses import asdict
import hashlib
import json
import random
import re

import pyarrow.parquet as pq
import pyarrow as pa
from transformers import AutoTokenizer
import yaml

from rewards.r1_adaptive import ARTIFACTS, DATA, ROOT, SCREEN, author_rules
from stage_d24_r1_full import INSTRUCTIONS

SEED = 42
HOLDOUT = 8
PROBE = 16
PROMPTS_PER_STAGE = 60 * 16


def load_json(path):
    return json.loads(path.read_text())


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def write_parquet(name, rows):
    path = DATA / f"{name}.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    return {"prompts": len(rows), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def stream_schedule(pool):
    rng = random.Random(SEED)
    first = list(pool)
    second = list(pool)
    rng.shuffle(first)
    rng.shuffle(second)
    return (first + second)[:PROMPTS_PER_STAGE]


def stage():
    screen = load_json(SCREEN / "selection.json")["categories"]
    prior = load_json(ARTIFACTS / "r1-screen/summary.json")["by_task"]
    high_tool = {k: v for k, v in screen.items() if v["tool_call_rate"] >= 0.90}
    initial = {k for k, v in high_tool.items() if (
        prior[k]["groups_with_reward_variation"] if k in prior else v["mixed_reward_rate"]
    )}
    assert len(high_tool) == 28 and len(initial) == 20
    tasks = defaultdict(list)
    labels = {}
    rules = author_rules()
    upstream, = (SCREEN / "upstream").glob("R1-*/Search-R1")
    with chdir(upstream):
        sources = {task: rules["load_task_dataset"](task, "") for task in high_tool}

    original = ARTIFACTS / "r1-source/train_symbench_4_simple50.parquet"
    for row in pq.read_table(original).to_pylist():
        task = row["data_source"]
        if task not in high_tool:
            continue
        raw = row["reward_model"]["ground_truth"]
        i = int(raw["index"])
        key = f"{task}:{i}"
        solutions, questions, targets, puzzles, solution_data, *_ = sources[task]
        question = row["prompt"][0]["content"].split("question: ", 1)[1].strip()
        assert questions[i].strip() == question and key not in labels, key
        item = {"question": question}
        if solutions:
            item["solution"] = solutions[i]
        if targets:
            item["target"] = targets[i]
        if solution_data:
            item["solution_data"] = solution_data[i]
        if task == "combinatorial_calculation":
            item["puzzle"] = asdict(puzzles[i])
        if task in ("reasoning_gym_basic_arithmetic", "reasoning_gym_simple_geometry"):
            number = json.loads(solutions[i])["answer"]
            assert re.fullmatch(r"[+-]?\d+", str(number)), (task, number)
            item["integer"] = str(number)
        labels[key] = item
        tasks[task].append({"data_source": task, "prompt": [{"role": "user", "content":
            f"{INSTRUCTIONS}\n\nQuestion:\n{question}"}], "ability": row["ability"],
            "reward_model": {"ground_truth": key, "style": "rule"},
            "extra_info": {"index": row["extra_info"]["index"], "author_task_index": i}})
    assert len(labels) == 1400 and set(map(len, tasks.values())) == {50}

    rng = random.Random(SEED)
    seen_questions = set()
    duplicate_ids = []
    train, holdout, probe = [], [], []
    for task, rows in sorted(tasks.items()):
        unique = []
        for row in rows:
            key = row["reward_model"]["ground_truth"]
            question = " ".join(labels[key]["question"].split())
            if question in seen_questions:
                duplicate_ids.append(key)
                continue
            seen_questions.add(question)
            unique.append(row)
        rows = unique
        assert len(rows) >= HOLDOUT + PROBE, task
        rows.sort(key=lambda row: row["extra_info"]["author_task_index"])
        rng.shuffle(rows)
        holdout.extend(rows[:HOLDOUT])
        (train if task in initial else probe).extend(rows[HOLDOUT:] if task in initial else rows[HOLDOUT:HOLDOUT + PROBE])
    def ids(rows):
        return {r["reward_model"]["ground_truth"] for r in rows}
    assert not (ids(train) & ids(holdout) or ids(probe) & ids(holdout) or ids(probe) & ids(train))
    assert len({labels[key]["question"] for key in ids(holdout) | ids(train) | ids(probe)}) == len(holdout) + len(train) + len(probe)
    val = holdout + probe
    rng.shuffle(val)

    tokenizer = AutoTokenizer.from_pretrained(ROOT / "models/Qwen3-1.7B-70d244cc", local_files_only=True)
    tools = [item["tool_schema"] for item in yaml.safe_load((ROOT / "configs/tools/opensandbox_code_tool.yaml").read_text())["tools"]]
    lengths = [len(tokenizer.apply_chat_template(row["prompt"], tools=tools, tokenize=True,
                return_dict=False, add_generation_prompt=True, enable_thinking=False)) for row in train + val]
    DATA.mkdir(parents=True, exist_ok=True)
    write_json(DATA / "labels.json", labels)
    write_json(DATA / "manifest.json", {
        "initial_categories": sorted(initial), "probe_categories": sorted(set(high_tool) - initial),
        "seed": SEED, "duplicate_ids": sorted(duplicate_ids), "fixed_eval_ids": sorted(ids(holdout)), "probe_ids": sorted(ids(probe)),
        "prompt_limit": ((max(lengths) + 255) // 256) * 256, "max_prompt_tokens": max(lengths),
        "train_pool": write_parquet("train_pool", train), "stage1": write_parquet("stage1", stream_schedule(train)),
        "probe": write_parquet("probe", probe), "validation": write_parquet("validation", val),
    })


if __name__ == "__main__":
    stage()
