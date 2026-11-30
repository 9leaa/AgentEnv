"""Build the 2026-11-25 calibration sets: the same questions under three prompt wordings (CPU only).

  r1      : the R1 preamble unchanged ("prefer to use run_python")
  neutral : only that sentence replaced with "You may use run_python if it helps."
  notool  : every tool sentence removed (run with an empty tool list, see run_d24_tool_eval.sh AGENTENV_EVAL_NO_TOOLS)
Questions are taken verbatim from the graded r1-full-screen batches (16 per type, ground truth unchanged), so
grade_d24_r1_full's checks (question text == upstream source) still hold.
Usage: python scripts/make_d25_calibration.py <AgentEnv root> <out dir>
"""
from hashlib import sha256
import json
from pathlib import Path
import sys

import pyarrow as pa
import pyarrow.parquet as pq

# 12 mid-call types (screen call 0.30-0.90, acc >= 0.15), 4 R1 high-call types, 2 low-call controls
TYPES = [
    "big_bench_hard:logical_deduction_three_objects", "big_bench_hard:navigate", "reasoning_gym_ransom_note",
    "reasoning_gym_largest_island", "big_bench_hard:logical_deduction_seven_objects", "reasoning_gym_group_anagrams",
    "reasoning_gym_list_functions", "math_geometry", "big_bench_hard:logical_deduction_five_objects",
    "permutations_and_combinations", "reasoning_gym_advanced_geometry", "reasoning_gym_zebra_puzzles",
    "gsm", "reasoning_gym_number_sorting", "reasoning_gym_fraction_simplification", "reasoning_gym_number_filtering",
    "big_bench_hard:object_counting", "reasoning_gym_syllogism",
]
PREFER = "If it can be solved with code, prefer to use run_python. "
NEUTRAL = "You may use run_python if it helps. "
TOOL_SENTENCES = (PREFER + "Use only the Python standard library; NumPy is unavailable. Each call takes one complete "
                  "Python script that prints its result. You may call run_python up to five times to compute or "
                  "verify your answer. ")
R1_PREAMBLE = "Solve the question below. " + TOOL_SENTENCES


def variant(row, name):
    row = json.loads(json.dumps(row))
    text = row["prompt"][0]["content"]
    # some questions contain "Question:" themselves; the grader splits on the first separator only
    assert text.startswith(R1_PREAMBLE) and "\n\nQuestion:\n" in text, row["reward_model"]
    if name == "neutral":
        text = text.replace(PREFER, NEUTRAL, 1)
    elif name == "notool":
        text = text.replace(TOOL_SENTENCES, "", 1)
        assert "run_python" not in text.split("\n\nQuestion:\n")[0]
    row["prompt"][0]["content"] = text
    row["extra_info"]["d25_prompt_variant"] = name
    return row


def main(root, out):
    rows = []
    for path in sorted((root / "artifacts/d24/r1-full-screen").glob("batch-*.parquet")):
        rows += [r for r in pq.read_table(path).to_pylist() if r["data_source"] in TYPES]
    by_type = {t: sum(r["data_source"] == t for r in rows) for t in TYPES}
    assert set(by_type.values()) == {16}, by_type
    rows.sort(key=lambda r: (TYPES.index(r["data_source"]), r["reward_model"]["ground_truth"]))
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"types": TYPES, "prompts_per_type": 16, "responses_per_prompt": 4, "variants": {}}
    for name in ("r1", "neutral", "notool"):
        path = out / f"{name}.parquet"
        pq.write_table(pa.Table.from_pylist([variant(r, name) for r in rows]), path)
        manifest["variants"][name] = {"path": path.name, "prompts": len(rows),
                                      "sha256": sha256(path.read_bytes()).hexdigest()}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
