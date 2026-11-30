"""Training pool for the exploratory highlight-② pilot (2026-11-25, CPU): ransom_note, the only generated type where
tool access clearly helps (a_T 0.78-0.84) while no-tool accuracy is mid (0.49-0.55, near the 50% chance level).
L1 and L2 settings as in make_d25_rg_data.py, alternating, a different seed, and no question shared with the
calibration set. R1 wording. Usage: python -I scripts/make_d25_ransom_train.py <judge-deps> <calib r1.parquet> <out>
"""
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_d25_rg_data import FORMAT, LEVELS, R1_PREAMBLE  # noqa: E402

SEED, PER_LEVEL = 20261126, 320


def main(deps, calib, out):
    sys.path.insert(0, str(deps))
    import pyarrow as pa
    import pyarrow.parquet as pq
    import reasoning_gym as rg

    used = {json.loads(r["extra_info"]["rg_entry"])["question"] for r in pq.read_table(calib).to_pylist()}
    per_level = {}
    for l, (level, cfg) in enumerate(LEVELS["ransom_note"].items()):
        ds = rg.create_dataset("ransom_note", seed=SEED + l, size=20 * PER_LEVEL, **cfg)
        kept = []
        for j in range(len(ds)):
            e = ds[j]
            if e["question"] in used:
                continue
            used.add(e["question"])
            kept.append(e)
            if len(kept) == PER_LEVEL:
                break
        assert len(kept) == PER_LEVEL, (level, len(kept))
        per_level[level] = kept
    rows = []
    for i in range(PER_LEVEL):                      # alternate L1 / L2 so every training step sees both
        for level in per_level:
            e = per_level[level][i]
            rows.append({
                "data_source": "d25_rg_ransom_note",
                "prompt": [{"role": "user", "content": R1_PREAMBLE + FORMAT + "\n\nQuestion:\n" + e["question"]}],
                "ability": "fact-reasoning",
                "reward_model": {"ground_truth": f"d25_rg_ransom_note:{level}:{i}", "style": "rule"},
                "extra_info": {"index": len(rows), "d25_level": level, "d25_prompt_variant": "r1",
                               "rg_entry": json.dumps(e, ensure_ascii=False, default=str)},
            })
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), out)
    true_share = sum(json.loads(r["extra_info"]["rg_entry"])["answer"] == "True" for r in rows) / len(rows)
    print(json.dumps({"rows": len(rows), "true_share": true_share, "sha256": sha256(out.read_bytes()).hexdigest()}))


if __name__ == "__main__":
    main(*(Path(a).resolve() for a in sys.argv[1:4]))
