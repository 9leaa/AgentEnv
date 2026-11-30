"""Validate the author's split and stage a prompt-preserving calibration sample."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import sys

import pyarrow as pa
import pyarrow.parquet as pq


SOURCE_HASHES = {
    "train": "bc8e50d77a5799441a8f50db096a3fc6d96eca1ab6ad7e1c586fedcd14de46b5",
    "test": "15f7f61ef4ea4e0c7b19a55d954408b04c6a98034cf8fb1b4cab0cea04fd4609",
}
CALIBRATION_SEED = 42
ITEMS_PER_TASK = 16


def content(row):
    return row["prompt"][0]["content"].strip()


def read_split(folder, split, expected_tasks):
    path = folder / f"{split}_symbench_4_simple50.parquet"
    if sha256(path.read_bytes()).hexdigest() != SOURCE_HASHES[split]:
        raise ValueError(f"{path}: upstream checksum mismatch")
    table = pq.read_table(path)
    by_task = defaultdict(list)
    indices = set()
    for row in table.to_pylist():
        label = row["reward_model"]["ground_truth"]
        name, index = label["task_name"], int(label["index"])
        index_id = (name, index)
        if (index_id in indices or row["data_source"] != name or row["extra_info"]["split"] != split
                or row["reward_model"]["style"] != "rule"
                or len(row["prompt"]) != 1 or row["prompt"][0]["role"] != "user"):
            raise ValueError(f"{path}: unexpected row {index_id}")
        indices.add(index_id)
        by_task[name].append(row)
    if len(by_task) != expected_tasks or any(
        {int(row["reward_model"]["ground_truth"]["index"]) for row in rows} != set(range(50))
        for rows in by_task.values()
    ):
        raise ValueError(f"{path}: incomplete author split")
    return table, by_task


def stage(root):
    train, train_tasks = read_split(root, "train", 107)
    test, test_tasks = read_split(root, "test", 37)
    train_prompts = {content(row) for row in train.to_pylist()}
    test_prompts = {content(row) for row in test.to_pylist()}
    if train_tasks.keys() & test_tasks.keys() or train_prompts & test_prompts:
        raise ValueError("The author splits overlap")

    rows = []
    for name, source_rows in sorted(train_tasks.items()):
        ordered = sorted(source_rows, key=lambda row: int(row["reward_model"]["ground_truth"]["index"]))
        unique = {}
        for row in ordered:
            unique.setdefault(content(row), row)
        if len(unique) < ITEMS_PER_TASK:
            raise ValueError(f"{name}: too few unique prompts for calibration")
        for row in random.Random(f"{CALIBRATION_SEED}:{name}").sample(list(unique.values()), ITEMS_PER_TASK):
            row["extra_info"]["split"] = "calibration"
            rows.append(row)

    path = root / "calibration-train-categories.parquet"
    pq.write_table(pa.Table.from_pylist(rows, schema=train.schema), path)
    return {
        "train": {"tasks": len(train_tasks), "rows": len(train), "unique_prompt_texts": len(train_prompts),
                  "sha256": SOURCE_HASHES["train"]},
        "test_ood": {"tasks": len(test_tasks), "rows": len(test), "unique_prompt_texts": len(test_prompts),
                     "sha256": SOURCE_HASHES["test"]},
        "calibration": {"rows": len(rows), "rows_per_task": ITEMS_PER_TASK, "samples_per_prompt": 4,
                        "sampling_seed": CALIBRATION_SEED, "from_split": "author_train",
                        "sha256": sha256(path.read_bytes()).hexdigest(),
                        "counts_by_task": dict(sorted(Counter(row["data_source"] for row in rows).items()))},
    }


if __name__ == "__main__":
    print(json.dumps(stage(Path(sys.argv[1])), indent=2))
