"""Process-shaped Code RL reward for D27 divisor_count probe & formal experiments.

Three-tier Execution + Exact-Match reward:
  - 1.0 : strict format (`#### INTEGER`) matches ground truth
  - process_reward (default 0.5, via AGENTENV_PROCESS_REWARD): tool ran cleanly (`status == "ok"`)
    without achieving strict exact match (e.g. wrong divisor logic or non-strict format)
  - 0.0 : no clean tool execution (`infra_error` unrecoverable truncation, `code_error`, `timeout`, `oom`, or no tool call)

Evaluation still tracks `strict_correct`, `lenient_correct`, `has_strict_format`, and `executed_ok`.
"""
import os

from rewards.gsm8k_lenient import _norm, extract_lenient, extract_strict


def process_reward_value() -> float:
    raw = os.environ.get("AGENTENV_PROCESS_REWARD", "0.5")
    value = float(raw)
    if not (0.0 <= value < 1.0):
        raise ValueError(f"AGENTENV_PROCESS_REWARD must be in [0, 1), got {raw!r}")
    return value


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    gt = _norm(str(ground_truth))
    strict = extract_strict(solution_str)
    strict_ok = strict is not None and strict == gt
    lenient = extract_lenient(solution_str)
    lenient_ok = strict_ok or (lenient is not None and lenient == gt)
    has_fmt = strict is not None

    calls = (extra_info or {}).get("agentenv_tool_calls", ()) if isinstance(extra_info, dict) else ()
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
        "lenient_correct": float(lenient_ok),
        "has_strict_format": float(has_fmt),
        "executed_ok": float(executed_ok),
    }
