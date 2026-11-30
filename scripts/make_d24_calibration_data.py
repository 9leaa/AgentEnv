"""Create deterministic, disjoint tool-task splits for difficulty calibration."""

import hashlib
import json
from pathlib import Path
import random
import sys

import pyarrow as pa
import pyarrow.parquet as pq


def conditional_sum(rng):
    limit, a, b, divisor = (rng.randrange(lo, hi) for lo, hi in (
        (6000, 12000), (4, 10), (11, 20), (4, 9),
    ))
    remainder = rng.randrange(divisor)
    prompt = (f"Consider the integers from 1 through {limit}, inclusive. Keep an integer if it is divisible "
              f"by exactly one of {a} and {b}, and the sum of its decimal digits leaves remainder {remainder} "
              f"when divided by {divisor}. What is the sum of all kept integers?")
    answer = sum(i for i in range(1, limit + 1)
                 if (i % a == 0) != (i % b == 0) and sum(map(int, str(i))) % divisor == remainder)
    return prompt, answer


def divisor_count(rng):
    start = rng.randrange(1000, 4000)
    end = start + rng.randrange(250, 550)
    target = rng.choice([3, 4, 5, 6])
    prompt = (f"How many integers n from {start} through {end}, inclusive, have exactly {target} "
              "positive even divisors? Count each divisor once. Include n itself when it is even.")
    counts = [0] * (end + 1)
    for divisor in range(2, end + 1, 2):
        first = ((start + divisor - 1) // divisor) * divisor
        for multiple in range(first, end + 1, divisor):
            counts[multiple] += 1
    return prompt, counts[start:].count(target)


def reservoir(rng):
    initial, cap, steps, seed = rng.randrange(10, 31), rng.randrange(35, 61), rng.randrange(150, 381), rng.randrange(1, 2000)
    prompt = (f"A tank starts with {initial} units and holds at most {cap}. Set x = {seed}. "
              f"Repeat the following for days 1 through {steps}, inclusive. First set x = (37*x + 17) % 997. "
              "Add x % 13 units and discard any amount above capacity. Then remove (x // 13) % 11 units, "
              "stopping at zero if necessary. Finally, if the day is divisible by 7, remove another 5 units, "
              "again stopping at zero. What is the total number of units discarded due to capacity?")
    x, level, total = seed, initial, 0
    for day in range(1, steps + 1):
        x = (37 * x + 17) % 997
        level += x % 13
        total += max(level - cap, 0)
        level = max(min(level, cap) - (x // 13) % 11, 0)
        if day % 7 == 0:
            level = max(level - 5, 0)
    return prompt, total


def window_count(rng):
    seed, size, width, threshold = rng.randrange(1, 2000), rng.randrange(320, 650), rng.randrange(5, 14), rng.randrange(40, 59)
    prompt = (f"Set x = {seed}. Generate {size} values by setting x = (53*x + 29) % 2003 and then "
              "appending x % 11, once per iteration. "
              f"How many contiguous windows of exactly {width} values have at least two zeros and "
              f"a sum strictly less than {threshold}? Count overlapping windows separately.")
    x, values = seed, []
    for _ in range(size):
        x = (53 * x + 29) % 2003
        values.append(x % 11)
    windows = (values[start:start + width] for start in range(size - width + 1))
    return prompt, sum(window.count(0) >= 2 and sum(window) < threshold for window in windows)


def write_split(root, name, rows):
    path = root / f"{name}.parquet"
    table = pa.Table.from_pylist(rows)
    if path.exists() and not pq.read_table(path).equals(table):
        raise ValueError(f"Existing split differs: {path}")
    if not path.exists():
        pq.write_table(table, path)
    return {"path": path.name, "rows": len(rows), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main(root):
    root.mkdir(parents=True, exist_ok=True)
    manifest, combined = {}, []
    for index, generate in enumerate((conditional_sum, divisor_count, reservoir, window_count), 1):
        name = generate.__name__
        seen = set()
        manifest[name] = {}
        for split, size, seed in (("train", 1024, 2024112700 + index), ("test", 128, 2024112800 + index)):
            rng, rows = random.Random(seed), []
            while len(rows) < size:
                task, answer = generate(rng)
                if task in seen:
                    continue
                seen.add(task)
                prompt = ("Write and execute a Python program using the run_python tool to solve this task. "
                          "If the tool returns an environment error, retry once. "
                          "When you have the answer, give it in the format #### INTEGER.\n\n" + task)
                rows.append({
                    "data_source": f"d24_{name}", "prompt": [{"role": "user", "content": prompt}],
                    "ability": "math", "reward_model": {"style": "rule", "ground_truth": str(answer)},
                    "extra_info": {"index": len(rows), "split": split},
                })
            manifest[name][split] = {"seed": seed, **write_split(root, f"{name}_{split}", rows)}
            if split == "test":
                combined.extend(rows)
    manifest["combined"] = write_split(root, "calibration_test", combined)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
