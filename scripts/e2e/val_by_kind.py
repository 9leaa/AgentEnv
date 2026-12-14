"""Per-kind validation accuracy from verl's validation dump (end-to-end calibration and runs).

Usage: python val_by_kind.py RUN_DIR [STEP]   (reads RUN_DIR/validation/STEP.jsonl, default the latest)
For each kind: samples, mean accuracy, tasks, and the share of tasks whose samples are neither all right
nor all wrong; only those give GRPO a non-zero advantage.
"""
import collections
import json
from pathlib import Path
import sys

MARKERS = (("data.txt", "file"), ("sales.csv", "csv"), ("items.json", "json"), ("events.log", "log"),
           ("build nums", "list"), ("compute primes", "primes"))


def kind(text):
    return next((k for marker, k in MARKERS if marker in text), "other")


def main(run, step=None):
    files = sorted((Path(run) / "validation").glob("*.jsonl"), key=lambda p: int(p.stem))
    path = files[-1] if step is None else Path(run) / "validation" / f"{step}.jsonl"
    tasks = collections.defaultdict(list)
    for line in path.open():
        row = json.loads(line)
        tasks[(kind(row["input"]), row["input"])].append(float(row["score"]))
    by_kind = collections.defaultdict(list)
    for (k, _), scores in tasks.items():
        by_kind[k].append(scores)
    out = {"path": str(path)}  # not "file": that is also a kind
    for k in sorted(by_kind):
        groups = by_kind[k]
        samples = [s for g in groups for s in g]
        mixed = sum(0 < sum(g) < len(g) for g in groups)
        out[k] = {"tasks": len(groups), "samples": len(samples), "acc": round(sum(samples) / len(samples), 3),
                  "mixed_tasks": mixed, "mixed_share": round(mixed / len(groups), 2)}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
