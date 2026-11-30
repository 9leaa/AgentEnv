"""Stage all author training categories not already covered by the prior R1 batches."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer
import yaml


INSTRUCTIONS = (
    "Solve the question below. If it can be solved with code, prefer to use run_python. "
    "Use only the Python standard library; NumPy is unavailable. Each call takes one "
    "complete Python script that prints its result. You may call run_python up to five "
    "times to compute or verify your answer. Give the actual result between <<< and >>> "
    "on the last line, with no text after it. Use the answer shape requested in the question. "
    "For example, if the actual result is the integer 42, the last line is exactly <<<42>>>."
)
CATEGORIES_PER_BATCH = 12


def stage(root, out):
    data = root / "artifacts/d24"
    prior = json.loads((data / "r1-followup/pilot100/summary.json").read_text())["by_task"]
    active = json.loads((data / "r1-screen/manifest.json").read_text())["selected_for_evaluation"]
    assert len(prior) == len(active) == 4 and not (prior.keys() & active.keys())
    rows = pq.read_table(data / "r1-source/calibration-train-categories.parquet").to_pylist()
    all_categories = {row["data_source"] for row in rows}
    remaining = sorted(all_categories - prior.keys() - active.keys())
    assert len(all_categories) == 107 and len(remaining) == 99

    tokenizer = AutoTokenizer.from_pretrained(root / "models/Qwen3-1.7B-70d244cc", local_files_only=True)
    schema = yaml.safe_load((root / "configs/tools/opensandbox_code_tool.yaml").read_text())
    tools = [tool["tool_schema"] for tool in schema["tools"]]
    selected = defaultdict(list)
    lengths = {}
    for row in rows:
        category = row["data_source"]
        if category not in remaining:
            continue
        label = row["reward_model"]["ground_truth"]
        index = int(label["index"])
        question = row["prompt"][0]["content"].split("question: ", 1)[1].strip()
        row["prompt"][0]["content"] = f"{INSTRUCTIONS}\n\nQuestion:\n{question}"
        row["reward_model"]["ground_truth"] = f"{category}:{index}"
        row["extra_info"]["author_task_index"] = index
        ids = tokenizer.apply_chat_template(row["prompt"], tools=tools, tokenize=True,
                                           return_dict=False, add_generation_prompt=True, enable_thinking=False)
        lengths[label["task_name"]] = max(lengths.get(category, 0), len(ids))
        selected[category].append(row)

    assert set(selected) == set(remaining) and {len(group) for group in selected.values()} == {16}
    batches = []
    for offset in range(0, len(remaining), CATEGORIES_PER_BATCH):
        categories = remaining[offset:offset + CATEGORIES_PER_BATCH]
        batch = [row for category in categories for row in selected[category]]
        max_prompt = max(lengths[category] for category in categories)
        prompt_limit = max(512, ((max_prompt + 255) // 256) * 256)
        number = 1 + offset // CATEGORIES_PER_BATCH
        path = out / f"batch-{number:02d}.parquet"
        pq.write_table(pa.Table.from_pylist(batch), path)
        batches.append({"batch": number, "path": path.name, "categories": categories,
                        "prompts": len(batch), "responses": 4 * len(batch),
                        "max_actual_prompt_tokens": max_prompt, "prompt_limit": prompt_limit,
                        "sha256": sha256(path.read_bytes()).hexdigest()})
    manifest = {"previously_evaluated": sorted(prior), "included_from_running_job": sorted(active),
                "new_categories": remaining, "batches": batches, "prompts": sum(b["prompts"] for b in batches),
                "responses": sum(b["responses"] for b in batches)}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    stage(*(Path(arg).resolve() for arg in sys.argv[1:]))
