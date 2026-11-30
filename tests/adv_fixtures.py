"""Fixed-length CPU batches for advantage estimator tests."""
import numpy as np
import torch


def make_adv_batch(group_scores, group_valid, response_length=4):
    """Keep rewards for invalid rows, while masking all their response tokens."""
    if response_length < 1:
        raise ValueError("response_length must be positive")
    if len(group_scores) != len(group_valid):
        raise ValueError("score and validity group counts must match")
    batch_size = sum(len(scores) for scores in group_scores)
    rewards = torch.zeros((batch_size, response_length), dtype=torch.float32)
    mask = torch.zeros((batch_size, response_length), dtype=torch.long)
    index = np.empty(batch_size, dtype=np.int64)
    row = 0
    for uid, (scores, valid) in enumerate(zip(group_scores, group_valid)):
        if len(scores) != len(valid):
            raise ValueError("score and validity counts must match within each group")
        for score, is_valid in zip(scores, valid):
            rewards[row, -1] = score
            mask[row] = int(is_valid)
            index[row] = uid
            row += 1
    return rewards, mask, index
