"""Score strict terminal integer answers on the ten-prompt R1 pilot."""

import re


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    match = re.search(r"<<<\s*([+-]?\d{1,64})\s*>>>\s*$", solution_str)
    correct = float(match is not None and int(match[1]) == int(ground_truth))
    return {"score": correct, "strict_correct": correct, "has_strict_format": float(match is not None)}
