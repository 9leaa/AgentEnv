from collections import Counter

import numpy as np
import torch
from verl.trainer.ppo.core_algos import (
    compute_grpo_outcome_advantage,
    register_adv_est,
)


@register_adv_est("grpo_valid_only")
@torch.no_grad()
def compute_grpo_valid_only(
    token_level_rewards,
    response_mask,
    index,
    epsilon=1e-6,
    config=None,
    *,
    trajectory_valid=None,
    metrics=None,
    reward_baselines=None,
    return_training_rows=False,
):
    """Compute GRPO advantages with an optional trajectory validity filter.

    Config keys are grpo_failure_policy (default exclude_min_k), grpo_min_k
    (default 2), and norm_adv_by_std_in_grpo. An omitted validity vector means
    all trajectories are valid. Metrics are optional and kept out of the
    (advantages, returns) tuple required by verl. The AgentEnv trainer can
    also request the row selection used to build its training masks.
    """
    config = {} if config is None else config
    policy = config.get("grpo_failure_policy", "exclude_min_k")
    if policy not in ("unmasked", "mask_only", "exclude", "exclude_min_k"):
        raise ValueError(f"Unknown GRPO failure policy: {policy}")

    index = np.asarray(index)
    valid = (
        np.ones(len(token_level_rewards), dtype=bool)
        if trajectory_valid is None
        else np.asarray(torch.as_tensor(trajectory_valid, dtype=torch.bool).cpu())
    )
    if valid.shape != (len(token_level_rewards),):
        raise ValueError("trajectory_valid must contain one flag per trajectory")

    eligible = valid
    groups_below_min_k = 0
    if policy == "exclude_min_k":
        min_k = config.get("grpo_min_k", 2)
        if not isinstance(min_k, int) or isinstance(min_k, bool) or min_k < 1:
            raise ValueError("grpo_min_k must be a positive integer")
        counts = Counter(index[valid])
        undersized = {uid for uid in index if counts[uid] < min_k}
        groups_below_min_k = len(undersized)
        eligible = valid & np.array([uid not in undersized for uid in index], dtype=bool)

    norm_by_std = config.get("norm_adv_by_std_in_grpo", True)
    if metrics is not None:
        metrics["grpo/groups_below_min_k"] = groups_below_min_k
        metrics["grpo/valid_sessions"] = int(valid.sum())
        metrics["grpo/invalid_sessions"] = int(len(valid) - valid.sum())

    if policy in ("unmasked", "mask_only"):
        mask = response_mask
        if policy == "mask_only":
            invalid = torch.as_tensor(~valid, device=response_mask.device)
            mask = response_mask.masked_fill(invalid[:, None], 0)
        result = compute_grpo_outcome_advantage(
            token_level_rewards,
            mask,
            index,
            epsilon=epsilon,
            norm_adv_by_std_in_grpo=norm_by_std,
        )
        if policy == "mask_only" and config.get("grpo_mask_only_zero_loss_mask", False):
            training_rows = valid.copy()
        else:
            training_rows = np.ones_like(valid)
        return (*result, training_rows) if return_training_rows else result

    advantages = torch.zeros_like(
        token_level_rewards,
        dtype=torch.promote_types(token_level_rewards.dtype, response_mask.dtype),
    )
    if eligible.any():
        rows = torch.as_tensor(eligible, device=token_level_rewards.device)
        advantages[rows], _ = compute_grpo_outcome_advantage(
            token_level_rewards[rows],
            response_mask[rows],
            index[eligible],
            epsilon=epsilon,
            norm_adv_by_std_in_grpo=norm_by_std,
        )
    result = (advantages, advantages)
    return (*result, eligible) if return_training_rows else result
