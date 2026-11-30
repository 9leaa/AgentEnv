"""Per-response grading for the generated reasoning_gym sets (2026-11-25, CPU). Strict: the generator's own
score_answer must return 1.0 for the text between the last <<< and >>> of the final assistant turn.
Output rows have the same shape as grade_d25_calibration.py; task = "<rg task>:<level>".
Usage: python -I scripts/grade_d25_rg.py <judge-deps dir> <prompt parquet> <run dir> <variant> > rows.json
"""
import json
from pathlib import Path
import sys


def final_answer(text):  # same rule as grade_d24_r1_full.final_answer
    assistant = text.rsplit("\nassistant\n", 1)[-1].rstrip()
    _, marker, answer = assistant.rpartition("<<<")
    if not marker or not answer.endswith(">>>"):
        return ""
    return answer[:-3].strip()


def main(deps, batch, run, variant):
    sys.path.insert(0, str(deps))
    import pyarrow.parquet as pq
    import reasoning_gym as rg

    entries = {r["reward_model"]["ground_truth"]: json.loads(r["extra_info"]["rg_entry"])
               for r in pq.read_table(batch).to_pylist()}
    scorers = {}
    traces = {}
    for line in (run / "tq_probe.jsonl").open():
        row = json.loads(line)
        traces[row["key"]] = row["calls"]
    out, counts = [], {}
    for line in (run / "validation/0.jsonl").open():
        row = json.loads(line)
        key = row["gts"]
        source, level, _ = key.split(":")          # "d25_rg_<task>:<level>:<i>"
        task = source[len("d25_rg_"):]
        entry = entries[key]
        name = entry["metadata"]["source_dataset"]
        if name not in scorers:
            scorers[name] = rg.get_score_answer_fn(name)
        answer = final_answer(row["output"])
        calls = traces[row["uid"]]
        correct = int(bool(answer) and scorers[name](answer, entry) == 1.0)
        out.append(dict(variant=variant, task=f"{task}:{level}", question=key, uid=row["uid"], tool_used=bool(calls),
                        n_calls=len(calls), statuses=[c["status"] for c in calls],
                        tool_call_text=row["output"].count("<tool_call>"), has_format=bool(answer), correct=correct))
        counts[key] = counts.get(key, 0) + 1
    assert len(counts) == len(entries) and set(counts.values()) == {4}, "expected 4 responses per prompt"
    print(json.dumps({"rows": out, "grading_pending": {}}, ensure_ascii=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve(), sys.argv[4])
