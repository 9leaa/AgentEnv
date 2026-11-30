"""Exercise the real verl estimator, without replacing its implementation."""
import numpy as np
import pytest
import torch
from adv_fixtures import make_adv_batch
from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage

SCORES = [0, 1, 2, 3, 4, 5, 10, 12]


def estimate(scores, valid, normalize=True):
    rewards, mask, index = make_adv_batch([scores], [valid])
    return compute_grpo_outcome_advantage(
        rewards, mask, index, norm_adv_by_std_in_grpo=normalize
    )[0]


def test_fixture_multiple_groups():
    rewards, mask, index = make_adv_batch([[1, 0], [2]], [[False, True], [True]], 3)
    torch.testing.assert_close(rewards, torch.tensor([[0., 0., 1.], [0., 0., 0.], [0., 0., 2.]]))
    assert mask.tolist() == [[0, 0, 0], [1, 1, 1], [1, 1, 1]]
    np.testing.assert_array_equal(index, [0, 0, 1])


@pytest.mark.parametrize("normalize", [True, False])
def test_all_eight_valid(normalize):
    actual = estimate(SCORES, [True] * 8, normalize)
    scores = torch.tensor(SCORES, dtype=torch.float32)
    expected = scores - scores.mean()
    if normalize:
        expected = expected / (scores.std() + 1e-6)
    torch.testing.assert_close(actual, expected[:, None].expand(-1, 4))


@pytest.mark.parametrize("normalize", [True, False])
def test_mask_only_pollutes_six_valid_rows(normalize):
    actual = estimate(SCORES, [True] * 6 + [False] * 2, normalize)
    reference = estimate(SCORES[:6], [True] * 6, normalize)
    assert not torch.allclose(actual[:6], reference)
    assert torch.count_nonzero(actual[6:]) == 0
    # Clearing failed rewards still leaves two zero-score rows in group statistics.
    cleared = estimate(SCORES[:6] + [0, 0], [True] * 6 + [False] * 2, normalize)
    assert not torch.allclose(cleared[:6], reference)


@pytest.mark.parametrize("normalize", [True, False])
def test_removed_rows_match_six_row_reference(normalize):
    valid = [True] * 6 + [False] * 2
    retained = [score for score, keep in zip(SCORES, valid) if keep]
    actual = estimate(retained, [True] * len(retained), normalize)
    scores = torch.tensor(SCORES[:6], dtype=torch.float32)
    expected = scores - scores.mean()
    if normalize:
        expected = expected / (scores.std() + 1e-6)
    torch.testing.assert_close(actual, expected[:, None].expand(-1, 4))


@pytest.mark.parametrize("normalize", [True, False])
def test_singleton_preserves_score_with_epsilon_tolerance(normalize):
    actual = estimate([3], [True], normalize)
    # Normalized branch divides by 1 + epsilon, so equality is approximate.
    expected = 3 / (1 + 1e-6) if normalize else 3
    torch.testing.assert_close(actual, torch.full((1, 4), expected, dtype=torch.float32))
