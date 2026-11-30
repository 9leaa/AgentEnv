import numpy as np
import pytest
import torch
from adv_fixtures import make_adv_batch
from omegaconf import OmegaConf
from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage, get_adv_estimator_fn

import agentenv_adv.estimators


@pytest.mark.parametrize("normalize", [True, False])
def test_registered_estimator_matches_original_for_valid_batch(normalize):
    batch = make_adv_batch([[0, 1, 2], [-1, 4]], [[True] * 3, [True] * 2])
    config = OmegaConf.create({"adv_estimator": "grpo_valid_only", "norm_adv_by_std_in_grpo": normalize})
    actual = get_adv_estimator_fn(config.adv_estimator)(*batch, config=config, epsilon=0.01)
    expected = compute_grpo_outcome_advantage(*batch, epsilon=0.01, norm_adv_by_std_in_grpo=normalize)
    assert all(torch.equal(result, reference) for result, reference in zip(actual, expected))


@pytest.mark.parametrize("policy", ["exclude", "exclude_min_k", "mask_only"])
@pytest.mark.parametrize("normalize", [True, False])
def test_partial_failure(policy, normalize):
    scores = list(range(6)) + [10, 12]
    batch = make_adv_batch([scores], [[True] * 8])
    config = {"grpo_failure_policy": policy, "norm_adv_by_std_in_grpo": normalize}
    estimator = agentenv_adv.estimators.compute_grpo_valid_only
    advantages, returns = estimator(*batch, config=config, trajectory_valid=[True] * 6 + [False] * 2)
    reference_scores = scores if policy == "mask_only" else scores[:6]
    reference = make_adv_batch([reference_scores], [[True] * len(reference_scores)])
    expected, _ = compute_grpo_outcome_advantage(*reference, norm_adv_by_std_in_grpo=normalize)
    assert torch.equal(advantages[:6], expected[:6])
    assert torch.count_nonzero(advantages[6:]) == 0
    assert torch.equal(returns, advantages)
    assert torch.all(batch[1] == 1)
    if policy != "mask_only":
        batch[0][-2:, -1] = -100
        changed, _ = estimator(*batch, config=config, trajectory_valid=[True] * 6 + [False] * 2)
        assert torch.equal(changed, advantages)


def test_mixed_groups_preserve_row_order_and_token_mask():
    rewards, mask, _ = make_adv_batch([[1, 5, 0, -2, 7, 10]], [[True] * 6])
    mask[0, 1] = 0
    index = np.array(["good", "small", "none", "good", "small", "none"])
    valid = torch.tensor([True, True, False, True, False, False])
    metrics = {}
    estimator = agentenv_adv.estimators.compute_grpo_valid_only
    advantages, _ = estimator(rewards, mask, index, trajectory_valid=valid, metrics=metrics)
    expected, _ = compute_grpo_outcome_advantage(rewards[[0, 3]], mask[[0, 3]], index[[0, 3]])
    assert torch.equal(advantages[[0, 3]], expected)
    assert torch.count_nonzero(advantages[[1, 2, 4, 5]]) == 0
    assert metrics["grpo/groups_below_min_k"] == 2
    assert torch.count_nonzero(estimator(rewards, mask, index, config={"grpo_min_k": 3}, trajectory_valid=valid)[0]) == 0
    excluded, _ = estimator(rewards, mask, index, config={"grpo_failure_policy": "exclude"}, trajectory_valid=valid)
    torch.testing.assert_close(excluded[1], torch.full((4,), 5 / (1 + 1e-6)))


@pytest.mark.parametrize("policy", ["exclude", "exclude_min_k", "mask_only"])
def test_all_failed_is_zero(policy):
    batch = make_adv_batch([[1, 2], [3]], [[False, False], [False]])
    result = agentenv_adv.estimators.compute_grpo_valid_only(
        *batch, config={"grpo_failure_policy": policy}, trajectory_valid=[False] * 3
    )
    assert all(torch.equal(output, torch.zeros_like(output)) for output in result)


def test_validity_length_must_match_batch():
    batch = make_adv_batch([[1, 2]], [[True, True]])
    with pytest.raises(ValueError, match="one flag per trajectory"):
        agentenv_adv.estimators.compute_grpo_valid_only(*batch, trajectory_valid=[True])
