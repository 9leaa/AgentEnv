"""Per-response grading for the 2026-11-25 calibration (CPU). Same rules as grade_d24_r1_full.grade_batch, but keeps
one row per response so accuracy can be split by whether that response really called run_python.
Usage (PYTHONPATH=<screen>/judge-deps:scripts):
  python scripts/grade_d25_calibration.py <upstream Search-R1 dir> <prompt parquet> <run dir> <variant> > rows.json
"""
from collections import defaultdict
from copy import deepcopy
from functools import cache
import json
import os
from pathlib import Path
import sys

import pyarrow.parquet as pq

from audit_d24_coverage import records
from grade_d24_r1_full import MATH_TASKS, UnsupportedGrade, final_answer, load_rules, math_value


def grade(rules, batch_path, run, variant):
    items = pq.read_table(batch_path).to_pylist()
    expected = {row["reward_model"]["ground_truth"]: row["prompt"][0]["content"].split("\n\nQuestion:\n", 1)[1]
                for row in items}
    traces = {row["key"]: row["calls"] for row in records(run / "tq_probe.jsonl")}

    @cache
    def source(task):
        data = rules["load_task_dataset"](task, "")
        for k, text in expected.items():  # same consistency check as grade_d24_r1_full
            if k.rsplit(":", 1)[0] == task:
                assert data[1][int(k.rsplit(":", 1)[1])].strip() == text.strip(), k
        return data

    out, pending = [], {}
    for row in records(run / "validation/0.jsonl"):
        task, number = row["gts"].rsplit(":", 1)
        index = int(number)
        calls = traces[row["uid"]]
        answer = final_answer(row["output"])
        rec = dict(variant=variant, task=task, question=row["gts"], uid=row["uid"], tool_used=bool(calls),
                   n_calls=len(calls), statuses=[c["status"] for c in calls],
                   tool_call_text=row["output"].count("<tool_call>"), has_format=bool(answer), correct=None)
        if task in pending:
            out.append(rec)
            continue
        try:
            if not answer:
                rec["correct"] = 0
            else:
                solutions, questions, targets, puzzles, solution_data, constraints, matrices, numbers, words, \
                    letters, _ = source(task)
                if task == "number_multiply":
                    rec["correct"] = int(math_value(solutions[index]) == math_value(answer))
                else:
                    pick = lambda xs: deepcopy(xs[index]) if xs else ""
                    ok, _ = rules["verify_solution_func_gather"](
                        index, task, f"<<<{answer}>>>", questions[index], pick(solutions), pick(targets), puzzles,
                        solution_data, solutions, constraints, matrices, pick(numbers), pick(words), pick(letters))
                    rec["correct"] = int(bool(ok))
        except UnsupportedGrade as error:
            pending[task] = str(error)
        except (ValueError, TypeError, NameError, ImportError, IndexError, KeyError, AttributeError,
                AssertionError) as error:
            pending[task] = f"{type(error).__name__}: {error}"
        out.append(rec)
    counts = defaultdict(int)
    for r in out:
        counts[r["question"]] += 1
    assert len(counts) == len(items) and set(counts.values()) == {4}, "expected 4 responses per prompt"
    for r in out:  # a task that failed to grade part-way is ungraded as a whole
        if r["task"] in pending:
            r["correct"] = None
    return {"rows": out, "grading_pending": pending}


if __name__ == "__main__":
    upstream, batch, run = (Path(v).resolve() for v in sys.argv[1:4])
    rules = load_rules(upstream)
    os.chdir(upstream)
    print(json.dumps(grade(rules, batch, run, sys.argv[4]), ensure_ascii=False))
