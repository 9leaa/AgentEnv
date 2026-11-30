from copy import deepcopy
import json

import numpy as np
import torch
import transfer_queue as tq
from tensordict import TensorDict
from verl.protocol import DataProto
from verl.trainer.ppo.ray_trainer import apply_kl_penalty
from verl.trainer.ppo.rollout_corr_helper import compute_rollout_correction_and_add_to_batch
from verl.trainer.ppo.v1 import register_trainer
from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync
from verl.trainer.ppo.v1.utils import compute_advantage_for_multi_trajectories
from verl.workers.utils.padding import response_to_nested

from agentenv_adv.session_advantage import compute_session_advantages


@register_trainer("agentenv_sync")
class AgentEnvTrainerSync(PPOTrainerSync):
    """Synchronous v1 trainer with AgentEnv trajectory validity support."""

    def __init__(self, config):
        sync_config = deepcopy(config)
        sync_config.trainer.v1.trainer_mode = "sync"
        super().__init__(sync_config)

    def on_init_end(self):
        super().on_init_end()
        if self.global_steps == 0 and self.config.trainer.get("agentenv_save_step_zero", False):
            self._save_checkpoint()

    def _compute_advantage(self, batch, metrics):
        """Adapt the advantage step of verl v1 (3c6d9b4)."""
        algorithm = self.config.algorithm
        if algorithm.adv_estimator != "grpo_valid_only":
            return super()._compute_advantage(batch, metrics)

        fields = ["uid", "response_mask", "rm_scores", "rollout_log_probs", "old_log_probs", "ref_log_prob", "values", "extra_fields"]
        queued = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=fields)
        response_mask = queued["response_mask"]
        extra_fields = list(queued.pop("extra_fields"))
        data = DataProto(batch=queued.to_padded_tensor())
        data.batch["token_level_scores"] = data.batch["rm_scores"]
        index = np.asarray(data.batch.pop("uid").tolist(), dtype=object)
        data.non_tensor_batch["uid"] = index

        output_fields = ["advantages", "returns"]
        if algorithm.use_kl_in_reward:
            data, kl_metrics = apply_kl_penalty(data, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=algorithm.kl_penalty)
            metrics.update(kl_metrics)
            output_fields.append("token_level_rewards")
        else:
            data.batch["token_level_rewards"] = data.batch["token_level_scores"]

        correction = algorithm.get("rollout_correction")
        if correction and "rollout_log_probs" in data.batch and not correction.get("bypass_mode", False):
            data, correction_metrics = compute_rollout_correction_and_add_to_batch(data, correction)
            metrics.update(correction_metrics)
            output_fields.append("response_mask")
            if "rollout_is_weights" in data.batch:
                output_fields.append("rollout_is_weights")

        rows = [row for row, tag in enumerate(batch.tags) if not tag.get("is_padding", False)]
        rewards = data.batch["token_level_rewards"]
        mask = data.batch["response_mask"]
        advantages = torch.zeros_like(rewards, dtype=torch.promote_types(rewards.dtype, mask.dtype))
        advantages[rows], _, training_mask = compute_session_advantages(
            rewards[rows], mask[rows], index[rows],
            [batch.keys[row] for row in rows], [extra_fields[row] for row in rows],
            config=algorithm, metrics=metrics, return_training_mask=True,
        )
        if algorithm.get("grpo_verify_reference", False):
            reference = compute_advantage_for_multi_trajectories(
                data, batch_keys=batch.keys, adv_estimator="grpo",
                norm_adv_by_std_in_grpo=algorithm.get("norm_adv_by_std_in_grpo", True), config=algorithm,
            )
            torch.testing.assert_close(advantages[rows], reference.batch["advantages"][rows], rtol=0, atol=0)
            metrics["grpo/reference_exact_match"] = 1
        data.batch["advantages"] = advantages
        data.batch["returns"] = advantages

        output = {field: response_to_nested(data.batch[field], response_mask) for field in output_fields}
        policy = algorithm.get("grpo_failure_policy", "exclude_min_k")
        zero_mask_only = policy == "mask_only" and algorithm.get("grpo_mask_only_zero_loss_mask", False)
        if policy not in ("mask_only", "unmasked") or zero_mask_only:
            full_training_mask = torch.zeros_like(mask)
            full_training_mask[rows] = training_mask
            nested_mask = response_to_nested(full_training_mask, response_mask)
            output.update(response_mask=nested_mask, loss_mask=nested_mask)
            metrics["grpo/actor_training_rows"] = int(full_training_mask.any(dim=1).sum().item())
        trace_path = algorithm.get("grpo_trace_path")
        if policy == "unmasked":
            metrics["grpo/actor_training_rows"] = int(training_mask.any(dim=1).sum().item())
        if trace_path:
            scalar_advantages = None
            if policy == "unmasked":
                first_tokens = training_mask.ne(0).long().argmax(dim=1, keepdim=True)
                scalar_advantages = advantages[rows].gather(1, first_tokens).flatten().tolist()
            with open(trace_path, "a") as trace:
                for trace_index, (row, reward, original_tokens, tokens) in enumerate(zip(
                    rows, rewards[rows].sum(dim=1).tolist(), mask[rows].sum(dim=1).tolist(),
                    training_mask.sum(dim=1).tolist(), strict=True,
                )):
                    record = {
                        "step": self.global_steps, "key": batch.keys[row], "reward": reward,
                        "response_tokens": original_tokens, "training_tokens": tokens,
                    }
                    if scalar_advantages is not None:
                        record["advantage"] = scalar_advantages[trace_index]
                    trace.write(json.dumps(record) + "\n")
        return tq.kv_batch_put(
            keys=batch.keys, partition_id=batch.partition_id, fields=TensorDict(output, batch_size=len(batch))
        )

    def _update_actor(self, batch, metrics):
        training_rows = metrics.get("grpo/actor_training_rows")
        if training_rows == 0:
            metrics["grpo/skipped_empty_actor_update"] = 1
            return batch
        if training_rows is not None:
            mini_batch_size = self.config.actor_rollout_ref.actor.ppo_mini_batch_size
            mini_batch_size *= self.config.actor_rollout_ref.rollout.n
            if len(batch) - training_rows >= mini_batch_size:
                raise ValueError("An actor mini-batch may have zero training tokens. Increase ppo_mini_batch_size.")
        return super()._update_actor(batch, metrics)
