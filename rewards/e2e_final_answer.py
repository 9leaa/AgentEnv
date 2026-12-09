"""End-to-end run reward: 1 if the last 'Final answer: <integer>' equals the ground truth, else 0."""

import re


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    answers = re.findall(r"Final answer:\s*(-?\d+)", solution_str)
    correct = float(bool(answers) and int(answers[-1]) == int(ground_truth))
    return {"score": correct, "has_answer": float(bool(answers))}
