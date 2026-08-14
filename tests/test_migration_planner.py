import random
import unittest

from piper.expert_migration import (
    ExpertPlacement,
    build_contiguous_groups,
    group_loads,
    iter_logical_ids,
    max_to_mean_imbalance,
    plan_minimal_rebalance,
)


class MigrationPlannerTests(unittest.TestCase):
    def test_balanced_groups_need_no_swaps(self):
        groups = build_contiguous_groups([4, 6, 5, 5], experts_per_rank=2)
        plan = plan_minimal_rebalance(groups)
        self.assertEqual(plan.swap_count, 0)
        self.assertEqual(plan.initial_group_loads, (10, 10))
        self.assertEqual(plan.final_group_loads, (10, 10))

    def test_selects_best_swap_with_deterministic_tie_break(self):
        groups = build_contiguous_groups([10, 9, 1, 2], experts_per_rank=2)
        plan = plan_minimal_rebalance(groups, max_swaps=1)
        self.assertEqual(plan.swap_count, 1)
        swap = plan.swaps[0]
        self.assertEqual(
            (swap.high_rank, swap.high_slot, swap.low_rank, swap.low_slot),
            (0, 0, 1, 1),
        )
        self.assertEqual(swap.gap_before, 16)
        self.assertEqual(swap.gap_after, 0)
        self.assertEqual(swap.improvement, 16)
        self.assertEqual(plan.final_group_loads, (11, 11))

    def test_input_is_not_mutated(self):
        groups = build_contiguous_groups([10, 9, 1, 2], experts_per_rank=2)
        original = tuple(tuple(group) for group in groups)
        plan_minimal_rebalance(groups)
        self.assertEqual(groups, original)

    def test_limits_are_honored(self):
        groups = build_contiguous_groups(
            [30, 20, 10, 9, 8, 7, 1, 1, 1, 1, 1, 1],
            experts_per_rank=4,
        )
        self.assertEqual(
            plan_minimal_rebalance(groups, max_iterations=0).swap_count,
            0,
        )
        self.assertLessEqual(
            plan_minimal_rebalance(groups, max_swaps=1).swap_count,
            1,
        )

    def test_permuted_placement_tracks_logical_experts(self):
        groups = build_contiguous_groups(
            [8, 7, 2, 1],
            experts_per_rank=2,
            physical_to_logical=[2, 0, 3, 1],
        )
        self.assertEqual(tuple(iter_logical_ids(groups)), (2, 0, 3, 1))
        plan = plan_minimal_rebalance(groups, max_swaps=1)
        self.assertEqual(
            sorted(iter_logical_ids(plan.groups)),
            [0, 1, 2, 3],
        )

    def test_invalid_placement_is_rejected(self):
        with self.assertRaises(ValueError):
            build_contiguous_groups(
                [1, 2, 3, 4],
                experts_per_rank=2,
                physical_to_logical=[0, 0, 2, 3],
            )
        valid = build_contiguous_groups([1, 2, 3, 4], experts_per_rank=2)
        duplicate = ExpertPlacement(0, 3, 1, 1, 4)
        malformed = (valid[0], (valid[1][0], duplicate))
        with self.assertRaises(ValueError):
            plan_minimal_rebalance(malformed)

    def test_imbalance_metric(self):
        self.assertEqual(max_to_mean_imbalance([0, 0]), 0.0)
        self.assertAlmostEqual(max_to_mean_imbalance([15, 5]), 0.5)

    def test_random_plans_preserve_invariants(self):
        rng = random.Random(17)
        for _ in range(100):
            rank_count = rng.randint(2, 8)
            experts_per_rank = rng.randint(1, 6)
            loads = [
                rng.randint(0, 100)
                for _ in range(rank_count * experts_per_rank)
            ]
            groups = build_contiguous_groups(loads, experts_per_rank)
            plan = plan_minimal_rebalance(groups)
            self.assertEqual(
                sorted(iter_logical_ids(plan.groups)),
                list(range(len(loads))),
            )
            self.assertEqual(sum(group_loads(plan.groups)), sum(loads))
            self.assertTrue(
                all(len(group) == experts_per_rank for group in plan.groups)
            )
            self.assertTrue(
                all(swap.improvement > 0 for swap in plan.swaps)
            )


if __name__ == "__main__":
    unittest.main()
