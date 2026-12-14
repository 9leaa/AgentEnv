import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from make_e2e_data import TRAIN_FIRST, VAL_FIRST, rows  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rewards"))
from e2e_final_answer import compute_score  # noqa: E402

KINDS = ["file", "csv", "json", "log", "list", "primes"]


class Data(unittest.TestCase):
    def test_mix_tiers_and_disjoint_seeds(self):
        train, val = rows(TRAIN_FIRST, 400, KINDS, 10), rows(VAL_FIRST, 40, KINDS, 10)
        self.assertEqual((len(train), len(val)), (1200, 120))
        self.assertFalse({r["extra_info"]["task_id"] for r in train} & {r["extra_info"]["task_id"] for r in val})
        reqs = [r["extra_info"]["requirement"] for r in train]
        self.assertEqual(reqs.count("microvm"), 120)
        for r in train:
            ex = r["extra_info"]
            self.assertEqual(ex["tools_kwargs"]["run_python"]["create_kwargs"]["requirement"], ex["requirement"])
            if ex["requirement"] != "microvm":
                self.assertEqual(ex["requirement"], "gvisor" if ex["kind"] in ("file", "csv", "json", "log") else "")
        self.assertEqual([r["extra_info"]["kind"] for r in train[:6]], KINDS)  # interleaved
        self.assertTrue(all("separate run_python call" in r["prompt"][0]["content"] for r in train))

    def test_reward_takes_last_answer(self):
        self.assertEqual(compute_score("e2e_state", "Final answer: 3\nFinal answer: 7", "7")["score"], 1.0)
        self.assertEqual(compute_score("e2e_state", "Final answer: 7\nFinal answer: 3", "7")["score"], 0.0)
        self.assertEqual(compute_score("e2e_state", "no answer", "7"), {"score": 0.0, "has_answer": 0.0})


if __name__ == "__main__":
    unittest.main()
