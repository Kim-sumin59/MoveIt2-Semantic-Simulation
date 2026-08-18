import math
import os
from pathlib import Path
import random
import sys
import tempfile
import unittest


VLM_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VLM_DIR))

from q1s1_hard_placement import (  # noqa: E402
    Q1S1_HARD_CANDIDATE_SLOTS,
    Q1S1_HARD_FOOTPRINT_RADIUS_M,
    Q1S1_HARD_MIN_CENTER_X_M,
    Q1S1_HARD_MIN_SURFACE_SPACING_M,
    Q1S1_HARD_OBJECTS,
    Q1S1_HARD_WORKSPACE_BOUNDS,
    Q1S1HardPlacementError,
    generate_q1s1_hard_placement,
)


class Q1S1HardPlacementTest(unittest.TestCase):
    def test_fixed_object_set_and_every_object_once(self):
        result = generate_q1s1_hard_placement(seed=11)
        self.assertEqual(set(result.positions), {"banana", "spam", "mug", "plate"})
        self.assertEqual(len(result.positions), 4)
        self.assertEqual(set(result.object_to_slot), set(Q1S1_HARD_OBJECTS))

    def test_every_object_has_exactly_one_position_and_slot(self):
        result = generate_q1s1_hard_placement(seed=21)
        for object_id in Q1S1_HARD_OBJECTS:
            self.assertIn(object_id, result.positions)
            self.assertIn(object_id, result.object_to_slot)
            self.assertEqual(len(result.positions[object_id]), 2)

    def test_default_production_jitter_is_zero(self):
        result = generate_q1s1_hard_placement(seed=22)
        self.assertTrue(all(slot.jitter_x == 0.0 for slot in result.sampled_slots))
        self.assertTrue(all(slot.jitter_y == 0.0 for slot in result.sampled_slots))
        self.assertTrue(all(
            slot.sampled_x == slot.nominal_x and slot.sampled_y == slot.nominal_y
            for slot in result.sampled_slots
        ))

    def test_exactly_five_candidate_slots(self):
        self.assertEqual(len(Q1S1_HARD_CANDIDATE_SLOTS), 5)
        self.assertEqual(
            {slot.slot_id for slot in Q1S1_HARD_CANDIDATE_SLOTS},
            {"P0", "P1", "P2", "P3", "P4"},
        )

    def test_four_unique_occupied_and_one_empty_slot(self):
        result = generate_q1s1_hard_placement(seed=12)
        self.assertEqual(len(result.occupied_slot_ids), 4)
        self.assertEqual(len(set(result.occupied_slot_ids)), 4)
        self.assertNotIn(result.empty_slot_id, result.occupied_slot_ids)
        self.assertEqual(
            set(result.occupied_slot_ids) | {result.empty_slot_id},
            {"P0", "P1", "P2", "P3", "P4"},
        )

    def test_unique_one_to_one_assignment(self):
        result = generate_q1s1_hard_placement(seed=13)
        self.assertEqual(len(set(result.object_to_slot.values())), 4)

    def test_empty_slot_varies_across_seeds(self):
        empty_slots = {
            generate_q1s1_hard_placement(seed=seed).empty_slot_id
            for seed in range(40)
        }
        self.assertGreater(len(empty_slots), 1)

    def test_object_slot_permutation_varies_across_seeds(self):
        mappings = {
            tuple(sorted(generate_q1s1_hard_placement(seed=seed).object_to_slot.items()))
            for seed in range(40)
        }
        self.assertGreater(len(mappings), 1)

    def test_seed_reproducibility(self):
        first = generate_q1s1_hard_placement(seed=404)
        second = generate_q1s1_hard_placement(seed=404)
        self.assertEqual(first.empty_slot_id, second.empty_slot_id)
        self.assertEqual(first.object_to_slot, second.object_to_slot)
        self.assertEqual(first.positions, second.positions)
        self.assertEqual(first.sampled_slots, second.sampled_slots)

    def test_minimum_spacing_and_plate_extent(self):
        for seed in range(100):
            result = generate_q1s1_hard_placement(seed=seed)
            self.assertGreaterEqual(
                result.minimum_surface_spacing_m + 1e-12,
                Q1S1_HARD_MIN_SURFACE_SPACING_M,
            )
            object_ids = tuple(result.positions)
            for index, first_id in enumerate(object_ids):
                for second_id in object_ids[index + 1:]:
                    center = math.dist(
                        result.positions[first_id], result.positions[second_id]
                    )
                    required = (
                        Q1S1_HARD_FOOTPRINT_RADIUS_M[first_id]
                        + Q1S1_HARD_FOOTPRINT_RADIUS_M[second_id]
                        + Q1S1_HARD_MIN_SURFACE_SPACING_M
                    )
                    self.assertGreaterEqual(center + 1e-12, required)

    def test_all_occupied_footprints_are_inside_workspace(self):
        x_min, x_max = Q1S1_HARD_WORKSPACE_BOUNDS["x"]
        y_min, y_max = Q1S1_HARD_WORKSPACE_BOUNDS["y"]
        for seed in range(100):
            result = generate_q1s1_hard_placement(seed=seed)
            for object_id, (x, y) in result.positions.items():
                radius = Q1S1_HARD_FOOTPRINT_RADIUS_M[object_id]
                self.assertGreaterEqual(x, Q1S1_HARD_MIN_CENTER_X_M)
                self.assertGreaterEqual(x - radius, x_min)
                self.assertLessEqual(x + radius, x_max)
                self.assertGreaterEqual(y - radius, y_min)
                self.assertLessEqual(y + radius, y_max)

    def test_invalid_jitter_is_retried(self):
        retried = None
        for seed in range(200):
            try:
                candidate = generate_q1s1_hard_placement(
                    seed=seed, jitter_m=0.08, max_attempts=200
                )
            except Q1S1HardPlacementError:
                continue
            if candidate.attempt_count > 1:
                retried = candidate
                break
        self.assertIsNotNone(retried)
        self.assertGreater(retried.attempt_count, 1)

    def test_retry_exhaustion_is_explicit(self):
        impossible_radii = dict(Q1S1_HARD_FOOTPRINT_RADIUS_M)
        impossible_radii["plate"] = 0.8
        with self.assertRaisesRegex(Q1S1HardPlacementError, "exhausted 3 attempts"):
            generate_q1s1_hard_placement(
                seed=1,
                max_attempts=3,
                footprint_radii=impossible_radii,
            )

    def test_no_map_manifest_or_run_id_artifact(self):
        original_cwd = Path.cwd()
        with tempfile.TemporaryDirectory() as temp_dir:
            try:
                os.chdir(temp_dir)
                generate_q1s1_hard_placement(seed=5)
                self.assertEqual(list(Path(temp_dir).iterdir()), [])
            finally:
                os.chdir(original_cwd)

    def test_rng_injection_matches_seeded_rng(self):
        first = generate_q1s1_hard_placement(rng=random.Random(99))
        second = generate_q1s1_hard_placement(seed=99)
        self.assertEqual(first, second)

    def test_q1s1_hard_only_integration_guard(self):
        source = (VLM_DIR / "vlm_cfg.py").read_text(encoding="utf-8")
        self.assertIn('if TASK_DIFFICULTY != "HARD":', source)
        self.assertIn("generate_q1s1_hard_placement", source)
        self.assertIn("def __post_init__(self):", source)
        self.assertIn("Preserve the legacy module-level draws", source)
        q1s2_index = source.index("[시나리오 2]")
        self.assertLess(source.index("generate_q1s1_hard_placement(rng=placement_rng)"), q1s2_index)


if __name__ == "__main__":
    unittest.main()
