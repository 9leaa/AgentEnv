"""Generate deterministic arithmetic requests that require execution to verify."""

from pathlib import Path
import random
import sys

import pyarrow as pa
import pyarrow.parquet as pq


target = Path(sys.argv[1])
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 20241124
count = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
training_file = Path(sys.argv[4]) if len(sys.argv) > 4 else None
rng = random.Random(seed)
rows = []
for index in range(count):
    base = rng.randrange(10**8, 10**9)
    exponent = rng.randrange(10**5, 10**6)
    expression = f"print(pow({base}, {exponent}, 1000000007))"
    prompt = (
        "Use the run_python tool to execute the exact line below. Call the tool now, rather than printing the code "
        "as your answer or trying to calculate this by hand. If the tool returns an environment error, retry once. "
        "When the tool returns an integer, write it as your final answer in the format #### INTEGER.\n"
        f"{expression}"
    )
    rows.append({
        "data_source": "d24_modular_tool", "prompt": [{"role": "user", "content": prompt}],
        "ability": "math", "reward_model": {"style": "rule", "ground_truth": str(pow(base, exponent, 1000000007))},
        "extra_info": {"index": index, "split": "test" if training_file else "train"},
    })
table = pa.Table.from_pylist(rows)
if training_file:
    training_prompts = {row[0]["content"] for row in pq.read_table(training_file, columns=["prompt"])["prompt"].to_pylist()}
    evaluation_prompts = {row["prompt"][0]["content"] for row in rows}
    if len(evaluation_prompts) != count or training_prompts & evaluation_prompts:
        raise ValueError("Evaluation prompts must be unique and disjoint from training")
if target.exists():
    if not pq.read_table(target).equals(table):
        raise ValueError(f"Existing dataset differs: {target}")
else:
    target.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, target)
print(f"{target}: {len(table)} prompts")
