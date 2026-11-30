"""Stage ten author training prompts with deterministic, numeric answer labels."""

import csv
from hashlib import sha256
import json
from pathlib import Path
import random
import re
import sys

import pyarrow as pa
import pyarrow.parquet as pq


QUOTAS = {"count_primes": 3, "gcd": 3, "lcm": 2, "leg_counting": 2}
INSTRUCTIONS = (
    "Solve the question below. If the problem can be solved with code, prefer to write Python "
    "and execute it with the run_python tool. Pass one complete script that prints its result. "
    "Read the tool result and revise or verify your solution as needed. You may call run_python "
    "at most five times. End your response with <<<answer>>>."
)
REVISED_INSTRUCTIONS = (
    "Solve the question below. If it can be solved with code, prefer to use run_python. "
    "Use only Python's standard library, such as math; NumPy is unavailable. "
    "Each tool call takes one complete script that prints its result. You may call run_python "
    "up to five times to compute or verify your result. After the last tool result, put the "
    "actual integer on the last line, enclosed in triple angle brackets. "
    "For example, if your result is 42, the last line is exactly <<<42>>>. "
    "Replace 42 with your result. Do not write any text after that line."
)


def stage(source, out):
    author = pq.read_table(source / "calibration-train-categories.parquet").to_pylist()
    rows = []
    for task, quota in QUOTAS.items():
        with (out / f"{task}.csv").open(newline="") as stream:
            labels = {row["ID"]: row for row in csv.DictReader(stream)}
        candidates = [row for row in author if row["data_source"] == f"reasoning_gym_{task}"]
        for row in candidates[:quota]:
            index = row["reward_model"]["ground_truth"]["index"]
            label = labels[index]
            question = row["prompt"][0]["content"].split("question: ", 1)[1].strip()
            answer = str(json.loads(label["full_data"])["answer"]).strip()
            if question != label["question"].strip() or not re.fullmatch(r"-?\d+", answer):
                raise ValueError(f"Missing integer label or question mismatch for {task}:{index}")
            row["prompt"][0]["content"] = f"{INSTRUCTIONS}\n\nQuestion:\n{question}"
            row["reward_model"]["ground_truth"] = answer
            row["extra_info"]["author_task_index"] = int(index)
            rows.append(row)
    if len(rows) != 10 or len({row["prompt"][0]["content"] for row in rows}) != 10:
        raise ValueError("Expected ten distinct author prompts")
    path = out / "pilot.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    (out / "manifest.json").write_text(json.dumps(
        {"sha256": sha256(path.read_bytes()).hexdigest(), "counts_by_task": QUOTAS,
         "samples": [{"task": row["data_source"], "index": row["extra_info"]["author_task_index"],
                      "answer": row["reward_model"]["ground_truth"]} for row in rows]}, indent=2) + "\n")


def revise(row, question):
    for suffix in ("Output final answer with the format <<<answer>>>.",
                   "Give only the GCD enclosed in triple angle brackets as your final answer, like <<<GCD>>>."):
        question = question.removesuffix(suffix).rstrip()
    row["prompt"][0]["content"] = f"{REVISED_INSTRUCTIONS}\n\nQuestion:\n{question}"
    return row


def stage_followup(source, baseline, out):
    def question(row, delimiter):
        return row["prompt"][0]["content"].split(delimiter, 1)[1].strip()

    previous = pq.read_table(baseline / "pilot.parquet").to_pylist()
    previous_ids = {(row["data_source"], row["extra_info"]["author_task_index"]) for row in previous}
    revised = [revise(row, question(row, "\n\nQuestion:\n")) for row in previous]
    author = pq.read_table(source / "train_symbench_4_simple50.parquet").to_pylist()
    fresh = []
    for task in QUOTAS:
        category = f"reasoning_gym_{task}"
        with (baseline / f"{task}.csv").open(newline="") as stream:
            labels = {row["ID"]: row for row in csv.DictReader(stream)}
        candidates = []
        for row in author:
            if row["data_source"] != category:
                continue
            index = row["reward_model"]["ground_truth"]["index"]
            if (category, int(index)) not in previous_ids:
                candidates.append((int(index), row))
        selected = random.Random(f"42:{task}:pilot100").sample(sorted(candidates), 25)
        for index, row in selected:
            text = question(row, "question: ")
            label = labels[str(index)]
            answer = str(json.loads(label["full_data"])["answer"]).strip()
            if text != label["question"].strip() or not re.fullmatch(r"-?\d+", answer):
                raise ValueError(f"Missing integer label or question mismatch for {task}:{index}")
            row["reward_model"]["ground_truth"] = answer
            row["extra_info"]["author_task_index"] = index
            fresh.append(revise(row, text))
    if len(previous_ids) != 10 or len(set(row["prompt"][0]["content"] for row in revised + fresh)) != 110:
        raise ValueError("Expected 10 retest prompts and 100 disjoint additional prompts")
    for name, rows in (("retest10", revised), ("pilot100", fresh)):
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), folder / "pilot.parquet")


if __name__ == "__main__":
    paths = tuple(Path(value) for value in sys.argv[1:])
    if len(paths) == 3:
        stage_followup(*paths)
    else:
        stage(*paths)
