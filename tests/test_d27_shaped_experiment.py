"""Unit tests for D27 shaped reward, mask_only loss_mask alignment, and sign-flip elimination."""
import os
import unittest

from rewards.divisor_process import compute_score as divisor_compute_score
from rewards.r1_shaped import format_reward_value, score_from_flags

try:
    import numpy as np
    import torch
    from agentenv_adv.estimators import compute_grpo_valid_only
    HAS_VERL_TORCH = True
except ImportError:
    HAS_VERL_TORCH = False


class TestD27ShapedReward(unittest.TestCase):
    def test_three_tier_scores(self):
        self.assertEqual(score_from_flags(True, True, 0.3), 1.0)
        self.assertEqual(score_from_flags(False, True, 0.3), 0.3)
        self.assertEqual(score_from_flags(False, False, 0.3), 0.0)

    def test_divisor_process_reward(self):
        # 1.0: strict format + right integer
        r1 = divisor_compute_score("d24_divisor_count", "done\n#### 42", "42", {"agentenv_tool_calls": [{"status": "ok"}]})
        self.assertEqual(r1["score"], 1.0)
        self.assertEqual(r1["strict_correct"], 1.0)
        # 0.5: tool ran ok, but wrong answer or non-strict format
        r2 = divisor_compute_score("d24_divisor_count", "The answer is 41\n#### 41", "42", {"agentenv_tool_calls": [{"status": "ok"}]})
        self.assertEqual(r2["score"], 0.5)
        self.assertEqual(r2["strict_correct"], 0.0)
        self.assertEqual(r2["executed_ok"], 1.0)
        # 0.0: unrecoverable infra_error truncation
        r3 = divisor_compute_score("d24_divisor_count", "工具执行环境异常", "42", {"agentenv_tool_calls": [{"status": "infra_error"}]})
        self.assertEqual(r3["score"], 0.0)
        self.assertEqual(r3["executed_ok"], 0.0)

    def test_env_override_validation(self):
        old = os.environ.get("AGENTENV_FORMAT_REWARD")
        try:
            os.environ["AGENTENV_FORMAT_REWARD"] = "0.25"
            self.assertEqual(format_reward_value(), 0.25)
            os.environ["AGENTENV_FORMAT_REWARD"] = "1.0"
            with self.assertRaises(ValueError):
                format_reward_value()
        finally:
            if old is None:
                os.environ.pop("AGENTENV_FORMAT_REWARD", None)
            else:
                os.environ["AGENTENV_FORMAT_REWARD"] = old


@unittest.skipUnless(HAS_VERL_TORCH, "requires torch + verl venv")
class TestD27SignFlipAndMaskAlignment(unittest.TestCase):
    def test_shaped_all_wrong_group_flips_in_mask_only_but_not_exclude_min_k(self):
        # 2 format-ok wrong valid trajectories (0.3, 0.3) + 2 unrecoverable invalid (0.0, 0.0)
        rewards = torch.tensor([[0.3], [0.3], [0.0], [0.0]], dtype=torch.float32)
        mask = torch.ones_like(rewards)
        index = np.array(["q0"] * 4)
        valid = [True, True, False, False]

        adv_mask, _, rows_mask = compute_grpo_valid_only(
            rewards, mask, index, trajectory_valid=valid,
            config={"grpo_failure_policy": "mask_only", "grpo_mask_only_zero_loss_mask": True},
            return_training_rows=True,
        )
        adv_excl, _, rows_excl = compute_grpo_valid_only(
            rewards, mask, index, trajectory_valid=valid,
            config={"grpo_failure_policy": "exclude_min_k", "grpo_min_k": 2},
            return_training_rows=True,
        )

        # mask_only rewards wrong format-valid answers (> 0); exclude_min_k keeps them at 0
        self.assertGreater(adv_mask[0, 0].item(), 0.8)
        self.assertGreater(adv_mask[1, 0].item(), 0.8)
        self.assertEqual(adv_mask[2, 0].item(), 0.0)
        self.assertEqual(adv_mask[3, 0].item(), 0.0)
        self.assertEqual(rows_mask.tolist(), [True, True, False, False])

        self.assertEqual(adv_excl[:, 0].tolist(), [0.0, 0.0, 0.0, 0.0])
        self.assertEqual(rows_excl.tolist(), [True, True, False, False])

    def test_mask_only_default_preserves_legacy_training_rows(self):
        rewards = torch.tensor([[1.0], [0.3], [0.0], [0.0]], dtype=torch.float32)
        mask = torch.ones_like(rewards)
        index = np.array(["q0"] * 4)
        valid = [True, True, False, False]

        _, _, rows_legacy = compute_grpo_valid_only(
            rewards, mask, index, trajectory_valid=valid,
            config={"grpo_failure_policy": "mask_only"},
            return_training_rows=True,
        )
        self.assertEqual(rows_legacy.tolist(), [True, True, True, True])


class TestD27FormalSummarizerStats(unittest.TestCase):
    def test_paired_t_interval_and_mechanism_channels(self):
        import json
        import sys
        import tempfile
        from pathlib import Path

        scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from summarize_d27_divisor_probe import analyze_training_mechanism
        from summarize_d27_5task import summarize_paired_series

        res = summarize_paired_series([4.0, 5.0, 3.0, 6.0, 2.0])
        self.assertEqual(res["n"], 5)
        self.assertEqual(res["mean"], 4.0)
        self.assertEqual(res["pos_seeds"], 5)
        self.assertGreater(res["ci95"][0], 2.0)

        # Synthetic 1-group batch: [1.0 valid, 0.5 valid, 0.5 valid, 0.0 invalid]
        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp)
            probes = [
                {"step": 1, "partition": "train", "key": "u0_0_0", "calls": [{"status": "ok"}]},
                {"step": 1, "partition": "train", "key": "u0_1_0", "calls": [{"status": "ok"}]},
                {"step": 1, "partition": "train", "key": "u0_2_0", "calls": [{"status": "ok"}]},
                {"step": 1, "partition": "train", "key": "u0_3_0", "calls": [{"status": "infra_error"}]},
            ]
            (rdir / "tq_probe.jsonl").write_text("\n".join(json.dumps(p) for p in probes) + "\n")

            # For unmasked, training_tokens == response_tokens == 100 on all 4 rows
            advs_unm = [
                {"step": 1, "key": "u0_0_0", "reward": 1.0, "response_tokens": 100, "training_tokens": 100},
                {"step": 1, "key": "u0_1_0", "reward": 0.5, "response_tokens": 100, "training_tokens": 100},
                {"step": 1, "key": "u0_2_0", "reward": 0.5, "response_tokens": 100, "training_tokens": 100},
                {"step": 1, "key": "u0_3_0", "reward": 0.0, "response_tokens": 100, "training_tokens": 100},
            ]
            (rdir / "advantages.jsonl").write_text("\n".join(json.dumps(a) for a in advs_unm) + "\n")
            m_unm = analyze_training_mechanism(rdir, "unmasked")
            # mean([1, 0.5, 0.5, 0]) = 0.5 -> 0.0 invalid gets negative advantage (-); 0.5 gets 0!
            self.assertEqual(m_unm["invalid_neg_adv_trajs"], 1)
            self.assertGreater(m_unm["invalid_neg_adv_token_pct"], 40.0)

            # With 2 invalid rows: [1.0, 0.5, 0.0_inv, 0.0_inv] -> mean = 0.375 -> 0.5 gets POSITIVE advantage!
            probes[2]["calls"] = [{"status": "infra_error"}]
            (rdir / "tq_probe.jsonl").write_text("\n".join(json.dumps(p) for p in probes) + "\n")
            advs_2inv = [
                {"step": 1, "key": "u0_0_0", "reward": 1.0, "response_tokens": 100, "training_tokens": 100},
                {"step": 1, "key": "u0_1_0", "reward": 0.5, "response_tokens": 100, "training_tokens": 100},
                {"step": 1, "key": "u0_2_0", "reward": 0.0, "response_tokens": 100, "training_tokens": 0},
                {"step": 1, "key": "u0_3_0", "reward": 0.0, "response_tokens": 100, "training_tokens": 0},
            ]
            (rdir / "advantages.jsonl").write_text("\n".join(json.dumps(a) for a in advs_2inv) + "\n")
            m_mask = analyze_training_mechanism(rdir, "mask_only")
            m_excl = analyze_training_mechanism(rdir, "exclude_min_k")
            self.assertEqual(m_mask["invalid_neg_adv_trajs"], 0)
            self.assertEqual(m_mask["wrong_valid_pos_adv_trajs"], 1)
            self.assertEqual(m_excl["invalid_neg_adv_trajs"], 0)
            self.assertEqual(m_excl["wrong_valid_pos_adv_trajs"], 0)


class TestValidityRecoveryMode(unittest.TestCase):
    def test_strict_vs_unrecovered_modes(self):
        from agentenv_adv.validity import is_trajectory_valid

        # Healthy calls -> valid in both modes
        self.assertTrue(is_trajectory_valid([{"status": "ok"}], mode="strict"))
        self.assertTrue(is_trajectory_valid([{"status": "ok"}], mode="unrecovered"))

        # (a) Infra error followed by ok -> invalid in strict, valid in unrecovered
        seq_a = [{"status": "infra_error"}, {"status": "ok"}]
        self.assertFalse(is_trajectory_valid(seq_a))
        self.assertTrue(is_trajectory_valid(seq_a, mode="unrecovered"))

        # (b) Backpressure followed by code_error/timeout/oom -> reached sandbox execution -> valid in unrecovered
        for st in ("code_error", "timeout", "oom"):
            seq_b = [{"status": "backpressure"}, {"status": st}]
            self.assertFalse(is_trajectory_valid(seq_b, mode="strict"))
            self.assertTrue(is_trajectory_valid(seq_b, mode="unrecovered"))

        # (c) Unrecovered: ends in infra_error, or only followed by bad_args (never reached sandbox)
        for seq_c in (
            [{"status": "infra_error"}],
            [{"status": "ok"}, {"status": "infra_error"}],
            [{"status": "infra_error"}, {"status": "bad_args"}],
        ):
            self.assertFalse(is_trajectory_valid(seq_c, mode="strict"))
            self.assertFalse(is_trajectory_valid(seq_c, mode="unrecovered"))

        with self.assertRaises(ValueError):
            is_trajectory_valid([{"status": "ok"}], mode="unknown")

    @unittest.skipUnless(HAS_VERL_TORCH, "requires torch + verl venv")
    def test_session_advantages_unrecovered_across_multi_turn_outputs(self):
        from agentenv_adv.session_advantage import compute_session_advantages

        # Session 2 had infra_error on output _0, then recovered with ok on output _1 (shuffled batch order)
        keys = ["prompt_2_1", "prompt_0_1", "prompt_2_0", "prompt_1_0", "prompt_0_0"]
        rewards = torch.tensor([[9.0, 0.0], [1.0, 0.0], [50.0, 0.0], [3.0, 0.0], [99.0, 0.0]])
        mask = torch.tensor([[1, 1], [0, 1], [1, 1], [1, 1], [1, 0]])
        calls = ["ok", "ok", "infra_error", "timeout", "ok"]
        fields = [{"agentenv_tool_calls": [{"status": s}]} for s in calls]

        # Under unrecovered mode, all 3 sessions (1.0, 3.0, 9.0 -> mean 4.333...) are valid!
        adv_rec, _ = compute_session_advantages(
            rewards,
            mask,
            np.array(["prompt"] * len(keys)),
            keys,
            fields,
            config={"norm_adv_by_std_in_grpo": False, "grpo_validity_mode": "unrecovered"},
        )
        # prompt_2_1 (score 9.0) gets positive advantage (9 - 13/3 = +14/3 > 0) instead of 0
        self.assertAlmostEqual(adv_rec[0, 0].item(), 9.0 - 13.0 / 3.0, places=5)
        self.assertAlmostEqual(adv_rec[2, 0].item(), 9.0 - 13.0 / 3.0, places=5)


if __name__ == "__main__":
    unittest.main()
