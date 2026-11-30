"""Stage new R1 categories whose published labels are integers."""

from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer
import yaml

from stage_d24_r1_pilot import QUOTAS, revise

PROMPT_LIMIT = 2048


def stage(root, out):
    source = root / "artifacts/d24/r1-source/calibration-train-categories.parquet"
    by_category = defaultdict(list)
    for row in pq.read_table(source).to_pylist():
        by_category[row["data_source"]].append(row)

    schema = yaml.safe_load((root / "configs/tools/opensandbox_code_tool.yaml").read_text())
    tools = [tool["tool_schema"] for tool in schema["tools"]]
    tokenizer = AutoTokenizer.from_pretrained(root / "models/Qwen3-1.7B-70d244cc", local_files_only=True)
    rows = []
    selected, skipped = {}, {}
    for path in sorted((out / "labels").glob("*.csv")):
        task = path.stem
        category = f"reasoning_gym_{task}"
        if task in QUOTAS or category not in by_category:
            continue
        with path.open(newline="") as stream:
            labels = {row["ID"]: row for row in csv.DictReader(stream)}
        candidates = []
        for row in by_category[category]:
            index = row["reward_model"]["ground_truth"]["index"]
            question = row["prompt"][0]["content"].split("question: ", 1)[1].strip()
            label = labels.get(index)
            if label is None or label["question"].strip() != question:
                skipped[category] = "author label missing or question mismatch"
                break
            answer = str(json.loads(label["full_data"])["answer"]).strip()
            if not re.fullmatch(r"-?\d+", answer):
                skipped[category] = "requires a non-integer verifier"
                break
            row["reward_model"]["ground_truth"] = answer
            row["extra_info"]["author_task_index"] = int(index)
            row = revise(row, question)
            ids = tokenizer.apply_chat_template(row["prompt"], tools=tools, tokenize=True, return_dict=False,
                                                add_generation_prompt=True, enable_thinking=False)
            if len(ids) > PROMPT_LIMIT:
                skipped[category] = f"prompt exceeds the {PROMPT_LIMIT}-token budget"
                break
            candidates.append(row)
        if category not in skipped:
            selected[category] = len(candidates)
            rows.extend(candidates)
    if not selected or set(selected.values()) != {16}:
        raise ValueError("Expected 16 prompts in each selected category")
    if len({row["prompt"][0]["content"] for row in rows}) != len(rows):
        raise ValueError("Duplicate calibration prompts")

    path = out / "pilot.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    manifest = {"selected_for_evaluation": selected, "skipped": skipped, "prompts": len(rows),
                "responses": 4 * len(rows), "prompt_limit": PROMPT_LIMIT,
                "sha256": sha256(path.read_bytes()).hexdigest()}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    stage(*(Path(arg).resolve() for arg in sys.argv[1:]))
