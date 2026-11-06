"""GSM8K reward, plan A (D3): strict `#### N` correct = 1.0, correct answer in another format = 0.5.

Loaded by verl via reward.custom_reward_function.path/name; verl source is untouched.
Returns a dict so the per-sample fields land in reward_extra_info / rollout dumps.
"""

import re

_TAIL_CHARS = 300  # same clip as verl/utils/reward_score/gsm8k.py
_NUM = r"-?[0-9][0-9,]*(?:\.[0-9]+)?"


def _norm(s):
    if s is None:
        return None
    s = s.replace(",", "").replace("$", "").rstrip(".")
    try:
        v = float(s)
    except ValueError:
        return None
    return int(v) if v.is_integer() else v


def extract_strict(text):
    hits = re.findall(r"#### \$?(" + _NUM + ")", text[-_TAIL_CHARS:])
    return _norm(hits[-1]) if hits else None


def extract_lenient(text):
    """\\boxed{N} > 'answer is N' > last number in the tail."""
    tail = text[-_TAIL_CHARS:]
    for pat in (r"\\boxed\{\s*\$?(" + _NUM + r")", r"answer\s*(?:is|:)\s*\**\s*\$?(" + _NUM + ")", "(" + _NUM + ")"):
        hits = re.findall(pat, tail, flags=re.IGNORECASE)
        if hits:
            return _norm(hits[-1])
    return None


def compute_score(data_source, solution_str, ground_truth, extra_info=None, strict_score=1.0, lenient_score=0.5):
    gt = _norm(str(ground_truth))
    strict = extract_strict(solution_str)
    if strict is not None and strict == gt:
        return {"score": strict_score, "strict_correct": 1.0, "lenient_correct": 1.0, "has_strict_format": 1.0}
    lenient = extract_lenient(solution_str)
    ok = lenient is not None and lenient == gt
    return {
        "score": lenient_score if ok else 0.0,
        "strict_correct": 0.0,
        "lenient_correct": float(ok),
        "has_strict_format": float(strict is not None),
    }
