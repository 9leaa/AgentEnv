"""Neutral reward for collecting rollouts ahead of offline verification."""


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    return {"score": 0.0}
