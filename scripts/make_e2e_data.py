"""Train / validation parquet for the end-to-end run (docs/2026-12-09-端到端方案.md §4).

Multi-step tasks from scripts/e2e_tasks.py, split-only (each step in its own run_python call). Each row
carries its isolation requirement in extra_info.tools_kwargs.run_python.create_kwargs.requirement, which
StatefulCodeTool turns into the scheduler's Requirement: file tasks go to the gVisor pool, value tasks to
runc, and every --microvm-every'th row to the microVM (Kata) pool. Train and validation use disjoint seeds.

Usage: python -I scripts/make_e2e_data.py OUT_DIR [--train-seeds 400] [--val-seeds 40]
       [--kinds file,csv,json,log,list,primes] [--microvm-every 10]
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2e_tasks import tasks  # noqa: E402

FILE_KINDS = {"file", "csv", "json", "log"}
VAL_FIRST, TRAIN_FIRST = 1, 1001  # validation = the calibration seeds; training seeds never overlap


def tier(kind, position, microvm_every):
    if microvm_every and position % microvm_every == microvm_every - 1:
        return "microvm"
    return "gvisor" if kind in FILE_KINDS else ""  # "" = default runc pool


def rows(first, seeds, kinds, microvm_every):
    picked = [t for t in tasks(seeds, first, e2e=True) if t["split"] and t["kind"] in kinds]
    by_kind = {k: [t for t in picked if t["kind"] == k] for k in kinds}
    ordered = [t for group in zip(*by_kind.values()) for t in group]  # interleave kinds, every batch sees all
    out = []
    for i, t in enumerate(ordered):
        req = tier(t["kind"], i, microvm_every)
        out.append({
            "data_source": "e2e_state",
            "prompt": [{"role": "user", "content": t["prompt"]}],
            "ability": "multi-step-tool",
            "reward_model": {"ground_truth": str(t["answer"]), "style": "rule"},
            "extra_info": {"index": i, "task_id": t["id"], "kind": t["kind"], "requirement": req,
                           "tools_kwargs": {"run_python": {"create_kwargs": {"requirement": req}}}},
        })
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("--train-seeds", type=int, default=400)
    parser.add_argument("--val-seeds", type=int, default=40)
    parser.add_argument("--kinds", default="file,csv,json,log,list,primes")
    parser.add_argument("--microvm-every", type=int, default=10)
    args = parser.parse_args()
    import pyarrow as pa
    import pyarrow.parquet as pq

    kinds = args.kinds.split(",")
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {"kinds": kinds, "microvm_every": args.microvm_every}
    for name, first, seeds in (("train", TRAIN_FIRST, args.train_seeds), ("val", VAL_FIRST, args.val_seeds)):
        data = rows(first, seeds, kinds, args.microvm_every)
        path = args.out / f"{name}.parquet"
        pq.write_table(pa.Table.from_pylist(data), path)
        tiers = {}
        for r in data:
            tiers[r["extra_info"]["requirement"] or "runc"] = tiers.get(r["extra_info"]["requirement"] or "runc", 0) + 1
        manifest[name] = {"rows": len(data), "first_seed": first, "seeds": seeds, "tiers": tiers,
                          "sha256": sha256(path.read_bytes()).hexdigest()}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
