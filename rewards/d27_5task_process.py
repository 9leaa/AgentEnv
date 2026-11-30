"""Unified 3-tier Execution + Exact-Match reward for the 5-task D27 benchmark mix.

Supports:
  - Integer tasks (`d27_divisor_count`, `d27_conditional_sum`)
  - Reasoning-Gym tasks (`d27_rg_number_sorting`, `d27_rg_number_filtering`, `d27_rg_fraction_simplification`)

Scoring:
  - 1.0 : `<<<answer>>>` extracted from the final assistant turn is strictly correct
  - process_reward (default 0.5, via AGENTENV_PROCESS_REWARD): not strictly correct,
    but at least one `run_python` call executed cleanly (`status == "ok"`)
  - 0.0 : unrecoverable `infra_error` truncation, `code_error`, `timeout`, `oom`, or no clean tool run
"""
from functools import cache
import json
import os
from pathlib import Path
import re
import sys

DEPS = Path(__file__).resolve().parents[1] / "artifacts/d24/r1-full-screen/judge-deps"
INT_RE = re.compile(r"^[+-]?\d{1,64}$")


def process_reward_value() -> float:
    raw = os.environ.get("AGENTENV_PROCESS_REWARD", "0.5")
    value = float(raw)
    if not (0.0 <= value < 1.0):
        raise ValueError(f"AGENTENV_PROCESS_REWARD must be in [0, 1), got {raw!r}")
    return value


def extract_angle_answer(text: str) -> str:
    if not isinstance(text, str):
        return ""
    assistant = text.rsplit("\nassistant\n", 1)[-1].rstrip()
    _, marker, answer = assistant.rpartition("<<<")
    if not marker or not answer.endswith(">>>"):
        return ""
    return answer[:-3].strip()


@cache
def rg_scorer(task_name: str):
    if str(DEPS) not in sys.path:
        sys.path.append(str(DEPS))
    import reasoning_gym as rg

    return rg.get_score_answer_fn(task_name)


def is_answer_correct(data_source: str, answer: str, ground_truth: str, extra_info: dict) -> bool:
    if not answer:
        return False
    raw_gt = ground_truth.split("::", 1)[1] if "::" in ground_truth else ground_truth
    if data_source in ("d27_divisor_count", "d27_conditional_sum"):
        cleaned = answer.replace(",", "").strip()
        return bool(INT_RE.match(cleaned)) and int(cleaned) == int(str(raw_gt).strip())
    if data_source.startswith("d27_rg_"):
        entry = json.loads(extra_info["rg_entry"])
        task_name = extra_info.get("rg_task") or entry["metadata"]["source_dataset"]
        return bool(rg_scorer(task_name)(answer, entry) == 1.0)
    raise ValueError(f"Unsupported data_source in d27_5task_process: {data_source!r}")


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    info = extra_info if isinstance(extra_info, dict) else {}
    answer = extract_angle_answer(solution_str)
    has_fmt = bool(answer)
    strict_ok = is_answer_correct(str(data_source), answer, str(ground_truth), info)

    calls = info.get("agentenv_tool_calls", ()) or ()
    executed_ok = any(isinstance(c, dict) and c.get("status") == "ok" for c in calls)

    if strict_ok:
        score = 1.0
    elif executed_ok:
        score = process_reward_value()
    else:
        score = 0.0

    return {
        "score": score,
        "strict_correct": float(strict_ok),
        "has_strict_format": float(has_fmt),
        "executed_ok": float(executed_ok),
    }
