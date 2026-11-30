"""Generate easier versions of the four question types where the tool clearly helped in the 2026-11-25 calibration
(CPU only). Goal: no-tool accuracy a_N in 25-60% while tool access still helps. Uses reasoning_gym 0.1.21 generators
(the judge-deps copy) with smaller difficulty settings; the default settings are the "screen" level.

Each row keeps the full reasoning_gym entry in extra_info.rg_entry (JSON), so grading is the generator's own
score_answer with a strict 1.0 threshold. Prompts use the R1 preamble (the wording chosen by the calibration rule)
or the no-tool preamble.
Usage: python -I scripts/make_d25_rg_data.py <judge-deps dir> <out dir> [questions per level, default 32]
"""
from hashlib import sha256
import json
from pathlib import Path
import sys

R1_PREAMBLE = ("Solve the question below. If it can be solved with code, prefer to use run_python. Use only the Python "
               "standard library; NumPy is unavailable. Each call takes one complete Python script that prints its "
               "result. You may call run_python up to five times to compute or verify your answer. ")
FORMAT = ("Give the actual result between <<< and >>> on the last line, with no text after it. Use the answer shape "
          "requested in the question. For example, if the actual result is the integer 42, the last line is exactly "
          "<<<42>>>.")
NOTOOL_PREAMBLE = "Solve the question below. "

# level name -> generator settings (reasoning_gym defaults are the screen level and are listed for reference)
LEVELS = {
    "fraction_simplification": {   # default value 1-1000, factor 1-100
        "L1": dict(max_value=20, max_factor=5), "L2": dict(max_value=50, max_factor=10),
        "L3": dict(max_value=200, max_factor=20)},
    "number_filtering": {          # default 3-10 numbers, 0-4 decimals
        "L1": dict(max_numbers=4, max_decimals=0), "L2": dict(max_numbers=6, max_decimals=1),
        "L3": dict(max_numbers=8, max_decimals=2)},
    "number_sorting": {            # default 3-10 numbers, 0-2 decimals
        "L1": dict(max_numbers=4, max_decimals=0), "L2": dict(max_numbers=6, max_decimals=1),
        "L3": dict(max_numbers=8, max_decimals=2)},
    "ransom_note": {               # default note 1-10, magazine 2-30; binary answer, chance level is 50%
        "L1": dict(max_note_length=5, max_magazine_length=15), "L2": dict()},
}
SEED = 20261125


def main(deps, out, per_level):
    sys.path.insert(0, str(deps))
    import pyarrow as pa
    import pyarrow.parquet as pq
    import reasoning_gym as rg

    rows, seen = [], set()
    for t, (task, levels) in enumerate(LEVELS.items()):
        for l, (level, cfg) in enumerate(levels.items()):
            # small settings repeat questions, so draw from a larger pool and keep the first unique ones in order
            ds = rg.create_dataset(task, seed=SEED + 100 * t + l, size=20 * per_level, **cfg)
            kept = 0
            for j in range(len(ds)):
                entry = ds[j]
                if entry["question"] in seen:
                    continue
                assert ds.score_answer(entry["answer"], entry) == 1.0
                seen.add(entry["question"])
                rows.append({"task": task, "level": level, "i": kept, "settings": cfg, "entry": entry})
                kept += 1
                if kept == per_level:
                    break
            assert kept == per_level, f"{task} {level}: only {kept} unique questions"
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"seed": SEED, "levels": LEVELS, "per_level": per_level, "questions": len(rows), "variants": {}}
    for variant, preamble in (("r1", R1_PREAMBLE), ("notool", NOTOOL_PREAMBLE)):
        table = []
        for r in rows:
            source = f"d25_rg_{r['task']}"
            table.append({
                "data_source": source,
                "prompt": [{"role": "user", "content": preamble + FORMAT + "\n\nQuestion:\n" + r["entry"]["question"]}],
                "ability": "fact-reasoning",
                "reward_model": {"ground_truth": f"{source}:{r['level']}:{r['i']}", "style": "rule"},
                "extra_info": {"index": len(table), "d25_level": r["level"], "d25_prompt_variant": variant,
                               "rg_entry": json.dumps(r["entry"], ensure_ascii=False, default=str)},
            })
        path = out / f"{variant}.parquet"
        pq.write_table(pa.Table.from_pylist(table), path)
        manifest["variants"][variant] = {"path": path.name, "sha256": sha256(path.read_bytes()).hexdigest()}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), int(sys.argv[3]) if len(sys.argv) > 3 else 32)
