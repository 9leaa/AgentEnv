"""Shaped (Format + Accuracy) reward for D27 highlight-② exclude_min_k vs mask_only experiments.

Three-tier RLVR reward:
  - 1.0 : strict format (`<<<answer>>>`) AND correct answer
  - format_reward (default 0.3, via AGENTENV_FORMAT_REWARD): strict format present, wrong answer
  - 0.0 : missing strict format (including trajectories terminated early by unrecoverable infra faults)

Evaluation still reads `strict_correct` as the primary accuracy metric, and `has_strict_format`
lets us track whether `mask_only` over-optimizes format-only wrong answers (reward hacking).
"""
import os

from rewards.r1_adaptive import author_rules, judge


def format_reward_value() -> float:
    raw = os.environ.get("AGENTENV_FORMAT_REWARD", "0.3")
    value = float(raw)
    if not (0.0 <= value < 1.0):
        raise ValueError(f"AGENTENV_FORMAT_REWARD must be in [0, 1), got {raw!r}")
    return value


def score_from_flags(strict_correct: bool, has_strict_format: bool, fmt_reward: float | None = None) -> float:
    if strict_correct:
        return 1.0
    if has_strict_format:
        return format_reward_value() if fmt_reward is None else float(fmt_reward)
    return 0.0


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    author_rules()
    from grade_d24_r1_full import final_answer

    answer = final_answer(solution_str)
    has_fmt = bool(answer)
    correct = bool(has_fmt and judge(data_source, answer, ground_truth))
    score = score_from_flags(correct, has_fmt)
    return {
        "score": score,
        "strict_correct": float(correct),
        "has_strict_format": float(has_fmt),
    }
