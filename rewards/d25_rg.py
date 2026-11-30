"""Strict reward for the generated reasoning_gym sets (2026-11-25).

The full reasoning_gym entry travels in extra_info["rg_entry"] (JSON); the generator's own score_answer must return
1.0 for the text between the last <<< and >>> of the final assistant turn (same extraction as R1).
"""
from functools import cache
import json
from pathlib import Path
import sys

DEPS = Path(__file__).resolve().parents[1] / "artifacts/d24/r1-full-screen/judge-deps"


def final_answer(text):
    assistant = text.rsplit("\nassistant\n", 1)[-1].rstrip()
    _, marker, answer = assistant.rpartition("<<<")
    if not marker or not answer.endswith(">>>"):
        return ""
    return answer[:-3].strip()


@cache
def scorer(name):
    if str(DEPS) not in sys.path:
        sys.path.append(str(DEPS))
    import reasoning_gym as rg
    return rg.get_score_answer_fn(name)


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    entry = json.loads(extra_info["rg_entry"])
    answer = final_answer(solution_str)
    score = float(bool(answer) and scorer(entry["metadata"]["source_dataset"])(answer, entry) == 1.0)
    return {"score": score, "strict_correct": score, "has_strict_format": float(bool(answer))}
