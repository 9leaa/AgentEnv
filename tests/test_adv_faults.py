import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from transfer_queue import KVBatchMeta
from verl.trainer.ppo.v1 import get_trainer_cls
from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage
from verl.utils.tensordict_utils import list_of_dict_to_tensordict

from agentenv_adv import trainer
from agentenv_adv.session_advantage import compute_session_advantages


@pytest.mark.parametrize("norm", [False, True])
@pytest.mark.parametrize("statuses", [("ok", "ok", "ok", "ok"),
                                    ("ok", "infra_error", "backpressure", "ok")])
def test_unmasked_matches_native_grpo_and_keeps_mask(norm, statuses):
    rewards = torch.tensor([[0., 1.], [0., 0.], [1., 0.], [0., 0.]])
    mask = torch.tensor([[1, 1], [0, 1], [1, 0], [1, 0]])
    index = np.array(["prompt"] * 4)
    config = {"grpo_failure_policy": "unmasked", "norm_adv_by_std_in_grpo": norm}
    expected, _ = compute_grpo_outcome_advantage(rewards, mask, index, norm_adv_by_std_in_grpo=norm)
    actual, returns, training_mask = compute_session_advantages(
        rewards, mask, index, [f"prompt_{i}_0" for i in range(4)],
        [{"agentenv_tool_calls": [{"status": s}]} for s in statuses],
        config=config, return_training_mask=True,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(returns, expected, rtol=0, atol=0)
    assert torch.equal(training_mask, mask)
    assert actual[1, 1] < 0 and actual[2, 0] > 0


@pytest.mark.parametrize(("status", "expected"), [
    ("infra_error", [-1.0, 1.0, 0.0]),
    ("backpressure", [-1.0, 1.0, 0.0]),
    ("timeout", [-3.0, -1.0, 4.0]),
    ("code_error", [-3.0, -1.0, 4.0]),
    ("oom", [-3.0, -1.0, 4.0]),
])
def test_tool_status_controls_which_rewards_enter_group_statistics(status, expected):
    rewards = torch.tensor([[1.0], [3.0], [8.0]])
    statuses = ["ok", "ok", status]
    fields = [{"agentenv_tool_calls": [{"status": value}]} for value in statuses]
    advantages, returns = compute_session_advantages(
        rewards,
        torch.ones_like(rewards, dtype=torch.long),
        np.array(["prompt"] * len(statuses)),
        [f"prompt_{session}_0" for session in range(len(statuses))],
        fields,
        config={"norm_adv_by_std_in_grpo": False},
    )

    assert advantages[:, 0].tolist() == expected
    torch.testing.assert_close(returns, advantages)


def test_mixed_faults_leave_group_below_minimum_size():
    rewards = torch.tensor([[1.0], [3.0], [8.0]])
    statuses = ["timeout", "infra_error", "backpressure"]
    fields = [{"agentenv_tool_calls": [{"status": status}]} for status in statuses]
    metrics = {}
    advantages, returns, training_mask = compute_session_advantages(
        rewards,
        torch.ones_like(rewards, dtype=torch.long),
        np.array(["prompt"] * len(statuses)),
        [f"prompt_{session}_0" for session in range(len(statuses))],
        fields,
        metrics=metrics,
        return_training_mask=True,
    )

    torch.testing.assert_close(advantages, torch.zeros_like(rewards))
    torch.testing.assert_close(returns, torch.zeros_like(rewards))
    assert not training_mask.any()
    assert metrics["grpo/groups_below_min_k"] == 1


def test_session_faults_follow_keys_and_earlier_outputs():
    keys = ["prompt_2_1", "prompt_0_1", "prompt_2_0", "prompt_1_0", "prompt_0_0"]
    rewards = torch.tensor([[8.0, 0.0], [1.0, 0.0], [50.0, 0.0], [3.0, 0.0], [99.0, 0.0]])
    mask = torch.tensor([[1, 1], [0, 1], [1, 1], [1, 1], [1, 0]])
    calls = ["ok", "ok", "infra_error", "timeout", "ok"]
    fields = [{"agentenv_tool_calls": [{"status": status}]} for status in calls]
    metrics = {}
    advantages, returns = compute_session_advantages(
        rewards,
        mask,
        np.array(["prompt"] * len(keys)),
        keys,
        fields,
        config={"norm_adv_by_std_in_grpo": False},
        metrics=metrics,
    )

    expected = torch.tensor([[0.0, 0.0], [0.0, -1.0], [0.0, 0.0], [1.0, 1.0], [-1.0, 0.0]])
    torch.testing.assert_close(advantages, expected)
    torch.testing.assert_close(returns, expected)
    assert metrics["grpo/groups_below_min_k"] == 0


def test_sync_trainer_reads_tool_fields_and_writes_advantages(monkeypatch):
    algorithm = OmegaConf.create({
        "adv_estimator": "grpo_valid_only", "use_kl_in_reward": False, "norm_adv_by_std_in_grpo": False,
    })
    trainer_cls = get_trainer_cls("agentenv_sync")
    instance = trainer_cls.__new__(trainer_cls)
    instance.config = OmegaConf.create({"algorithm": algorithm})
    keys = ["prompt_2_0", "prompt_1_0", "pad_0_0", "prompt_0_0", "prompt_3_0"]
    tags = [{}, {}, {"is_padding": True}, {}, {}]
    batch = KVBatchMeta(keys=keys, tags=tags, partition_id="train")
    queued = list_of_dict_to_tensordict([
        {"uid": uid, "response_mask": torch.ones(1, dtype=torch.long), "rm_scores": torch.tensor([score]),
         "extra_fields": {"agentenv_tool_calls": [{"status": status}]}}
        for uid, score, status in [
            ("prompt", 8.0, "backpressure"), ("prompt", 3.0, "timeout"),
            ("pad", 0.0, "infra_error"), ("prompt", 1.0, "code_error"), ("prompt", 2.0, "ok"),
        ]
    ])
    queued["response_mask"] = torch.nested.nested_tensor(list(queued["response_mask"].unbind()), layout=torch.jagged)
    queued["rm_scores"] = torch.nested.nested_tensor(list(queued["rm_scores"].unbind()), layout=torch.jagged)

    def get_records(*, keys, partition_id, select_fields):
        assert keys == batch.keys and partition_id == "train"
        assert "extra_fields" in select_fields
        return queued

    def put_advantages(*, keys, partition_id, fields):
        assert keys == batch.keys and partition_id == "train"
        for field in ("advantages", "returns"):
            assert [row.tolist() for row in fields[field].unbind()] == [[0.0], [1.0], [0.0], [-1.0], [0.0]]
        for field in ("response_mask", "loss_mask"):
            assert [row.tolist() for row in fields[field].unbind()] == [[0], [1], [0], [1], [1]]
        return batch

    monkeypatch.setattr(trainer.tq, "kv_batch_get", get_records)
    monkeypatch.setattr(trainer.tq, "kv_batch_put", put_advantages)
    metrics = {}
    assert instance._compute_advantage(batch, metrics) is batch
    assert metrics["grpo/groups_below_min_k"] == 0
    assert metrics["grpo/actor_training_rows"] == 3


def test_actor_skips_batch_without_training_tokens():
    trainer_cls = get_trainer_cls("agentenv_sync")
    instance = trainer_cls.__new__(trainer_cls)
    batch = KVBatchMeta(keys=["prompt_0_0"], tags=[{}], partition_id="train")
    metrics = {"grpo/actor_training_rows": 0}

    assert instance._update_actor(batch, metrics) is batch
    assert metrics["grpo/skipped_empty_actor_update"] == 1
