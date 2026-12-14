from collections import Counter
import unittest

from agentenv_sched.ring import HashRing


class HashRingTests(unittest.TestCase):
    def test_order_is_stable_and_skips_unavailable_backends(self):
        healthy = {"a", "c"}
        left = HashRing(["a", "b", "c"])
        right = HashRing(["c", "b", "a"])
        order = left.order("trajectory", healthy)
        self.assertEqual(order, right.order("trajectory", healthy))
        self.assertEqual(set(order), healthy)
        self.assertIsNone(left.pick("trajectory", {}, set()))

    def test_pick_skips_full_preferred_backend(self):
        healthy = {"a", "b", "c"}
        ring = HashRing(healthy)
        first, second, _ = ring.order("trajectory", healthy)
        self.assertEqual(ring.pick("trajectory", {}, healthy), first)
        self.assertEqual(ring.pick("trajectory", {first: 9}, healthy), second)

    def test_bounded_load_holds_for_sequential_placement(self):
        healthy = {"a", "b", "c"}
        ring = HashRing(healthy, virtual_nodes=1)
        loads = Counter()
        for n in range(100):
            backend = ring.pick(f"trajectory-{n}", loads, healthy)
            self.assertIn(backend, healthy)
            loads[backend] += 1
        self.assertLessEqual(max(loads.values()), 42)

    def test_addition_moves_only_keys_taken_by_new_backend(self):
        original = {"a", "b", "c"}
        expanded = original | {"d"}
        before, after = HashRing(original), HashRing(expanded)
        moves = 0
        for n in range(1000):
            traj = f"trajectory-{n}"
            old, new = before.order(traj, original)[0], after.order(traj, expanded)[0]
            if old != new:
                moves += 1
                self.assertEqual(new, "d")
        self.assertGreater(moves, 0)


if __name__ == "__main__":
    unittest.main()
