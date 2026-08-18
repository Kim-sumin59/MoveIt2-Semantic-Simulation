import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


VLM_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VLM_DIR))

from q4_common import (  # noqa: E402
    OBJECT_IDS,
    load_config,
    maximum_unique_overlap_assignment,
)
from q4_capture_scenes import (  # noqa: E402
    _all_layout_assignment_validation,
    _json_safe,
    _metadata_artifact,
    _object_placement_errors,
    _object_visibility_errors,
    _resolve_instance_mapping,
    _save_metadata_artifacts,
)


CONFIG_PATH = VLM_DIR / "configs" / "q4_output_reproducibility.yaml"
CAPTURE_PATH = VLM_DIR / "q4_capture_scenes.py"


def _mapping_fixture(*, direct=False, robot=True):
    target_paths = {
        "mustard": "/World/envs/env_0/Mustard",
        "mug": "/World/envs/env_0/Mug",
        "plate": "/World/envs/env_0/Plate",
        "spam": "/World/envs/env_0/SpamMeatCan",
        "banana": "/World/envs/env_0/Banana",
    }
    dtype = np.dtype([
        ("semanticId", np.uint32), ("x_min", np.int32),
        ("y_min", np.int32), ("x_max", np.int32),
        ("y_max", np.int32), ("occlusionRatio", np.float32),
    ])
    rows = []
    segmentation = np.ones((12, 8), dtype=np.uint32)
    labels = {}
    instance_labels = {"1": {"class": "background"}}
    for index, object_id in enumerate(OBJECT_IDS):
        y1, y2 = index * 2, index * 2 + 2
        rows.append((index, 1, y1, 6, y2, 0.0))
        instance_id = index + 2
        segmentation[y1:y2, 1:6] = instance_id
        labels[str(index)] = {"class": f"q4_object_{object_id}"}
        value = {"class": f"target_{index}"}
        if direct:
            value["primPath"] = target_paths[object_id]
        instance_labels[instance_id if index % 2 else str(instance_id)] = value
    if robot:
        segmentation[10, 7] = 7
        instance_labels["7"] = {
            "class": "robot", "primPath": "/World/envs/env_0/Robot"}
    return {
        "instance": {
            "data": segmentation,
            "info": {
                "idToLabels": instance_labels,
                "idToSemantics": copy.deepcopy(instance_labels),
            },
        },
        "bbox": {
            "data": np.array(rows, dtype=dtype),
            "info": {
                "bboxIds": [100 + index for index in range(5)],
                "idToLabels": labels,
                "primPaths": [target_paths[object_id] for object_id in OBJECT_IDS],
            },
        },
    }, target_paths


class Q4MappingTest(unittest.TestCase):
    def test_bbox_primpath_overlap_global_assignment_with_non_targets(self):
        payloads, target_paths = _mapping_fixture(direct=False, robot=True)
        result = _resolve_instance_mapping(payloads, target_paths)
        self.assertEqual(result["status"], "resolved")
        self.assertEqual(result["target_instance_ids"], [2, 3, 4, 5, 6])
        self.assertEqual(result["unused_instance_ids"], [1, 7])
        self.assertTrue(result["robot_instance_present"])
        self.assertFalse(result["robot_bbox_present"])
        self.assertEqual(result["background_instance_id"], 1)
        self.assertEqual(
            {name: row["segmentation_instance_id"] for name, row in result["objects"].items()},
            dict(zip(OBJECT_IDS, range(2, 7))),
        )
        self.assertTrue(all(
            row["segmentation_mapping_source"] == "bbox_primpath_overlap_assignment"
            and row["bbox_instance_coverage"] == 1.0
            for row in result["objects"].values()))

    def test_direct_exact_metadata_accepts_int_and_string_keys(self):
        payloads, target_paths = _mapping_fixture(direct=True, robot=False)
        result = _resolve_instance_mapping(payloads, target_paths)
        self.assertEqual(result["status"], "resolved")
        self.assertTrue(all(
            row["segmentation_mapping_source"] == "direct_instance_metadata"
            and row["matched_prim_path"] == target_paths[object_id]
            for object_id, row in result["objects"].items()))

    def test_missing_exact_primpaths_is_unresolved_without_alias_guess(self):
        payloads, target_paths = _mapping_fixture(direct=False)
        payloads["bbox"]["info"]["primPaths"] = ["cup", "bottle", "plate", "can", "banana"]
        result = _resolve_instance_mapping(payloads, target_paths)
        self.assertEqual(result["status"], "INSTANCE_MAPPING_UNRESOLVED")
        self.assertEqual(result["reason"], "exact_primpath_metadata_missing")

    def test_assignment_rejects_duplicate_zero_and_ambiguous_inputs(self):
        duplicate = maximum_unique_overlap_assignment(
            ["a", "b"], [1, 2], {"a": {1: 2}, "b": {1: 2}},
            fixed_assignments={"a": 1, "b": 1})
        self.assertEqual(duplicate["status"], "INSTANCE_MAPPING_UNRESOLVED")
        zero = maximum_unique_overlap_assignment(
            ["a", "b"], [1, 2], {"a": {1: 2}, "b": {1: 0, 2: 0}})
        self.assertEqual(zero["status"], "INSTANCE_MAPPING_UNRESOLVED")
        ambiguous = maximum_unique_overlap_assignment(
            ["a", "b"], [1, 2], {"a": {1: 5, 2: 5}, "b": {1: 5, 2: 5}})
        self.assertEqual(ambiguous["status"], "INSTANCE_MAPPING_AMBIGUOUS")

    def test_mapping_failure_and_true_invisibility_remain_distinct(self):
        config = load_config(CONFIG_PATH)
        base = {
            "scene_object_id": "mug", "gt_bbox_area_px": 100,
            "bbox_overlap_ratios": {},
        }
        unresolved = {**base, "visible_fraction": None, "mapping_error": "missing"}
        invisible = {**base, "visible_fraction": 0.0, "mapping_error": None}
        self.assertTrue(_object_visibility_errors([unresolved], config)[0].startswith(
            "INSTANCE_MAPPING_UNRESOLVED"))
        self.assertTrue(_object_visibility_errors([invisible], config)[0].startswith(
            "OBJECT_NOT_VISIBLE"))

    def test_full_metadata_is_json_safe_and_hashed(self):
        payloads, _ = _mapping_fixture()
        payloads["instance"]["info"][9] = {
            b"bytes": np.array([np.int64(3), np.int64(4)])}
        records = []
        converted = _json_safe(payloads["instance"]["info"], key_records=records)
        json.dumps(converted)
        self.assertTrue(any(row["original_type"] == "int" for row in records))
        artifact = _metadata_artifact(payloads["bbox"], include_data_rows=True)
        self.assertEqual(len(artifact["data_rows"]), 5)
        self.assertIn("primPaths", artifact["info"])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result = _save_metadata_artifacts(
                root / "instance.json", root / "bbox.json", payloads)
            self.assertTrue(Path(result["instance_info_path"]).is_file())
            self.assertEqual(len(result["instance_info_sha256"]), 64)
            self.assertIn("idToSemantics", result["instance_info_keys"])
            self.assertIn("bboxIds", result["bbox_info_keys"])


class Q4CollisionValidationDisabledTest(unittest.TestCase):
    def test_aabb_overlap_diagnostics_do_not_affect_scene_validation(self):
        config = load_config(CONFIG_PATH)
        objects = [{
            "scene_object_id": "mustard",
            "world_position": [0.25, 0.0, 0.1],
            "placement_position_error_m": 0.0,
            "snapshot_to_capture_position_delta_m": 0.0,
            "gt_world_aabb_min": [0.0, 0.0, 0.0],
            "gt_world_aabb_max": [1.0, 1.0, 1.0],
        }, {
            "scene_object_id": "plate",
            "world_position": [0.30, 0.0, 0.1],
            "placement_position_error_m": 0.0,
            "snapshot_to_capture_position_delta_m": 0.0,
            "gt_world_aabb_min": [0.0, 0.0, 0.0],
            "gt_world_aabb_max": [1.0, 1.0, 1.0],
        }]
        self.assertEqual(_object_placement_errors(objects, config), [])

    def test_all_five_layouts_validate_only_object_slot_cycle(self):
        config = load_config(CONFIG_PATH)
        positions = [[0.1 + 0.15 * index, -0.5 + 0.2 * index, 0.1]
                     for index in range(5)]
        for slot, position in zip(config["slots"], positions):
            slot["position_xyz"] = position
        result = _all_layout_assignment_validation(config)
        self.assertEqual(result["layout_count"], 5)
        self.assertTrue(result["latin_square_cycle_valid"])
        self.assertTrue(all(layout["slot_ids_unique"] for layout in result["layouts"]))
        self.assertNotIn("pairs", result["layouts"][0])
        self.assertNotIn("collision_count", result["layouts"][0])

    def test_collision_schema_is_explicitly_not_evaluated(self):
        config = load_config(CONFIG_PATH)
        self.assertEqual(config["capture"]["collision_validation_mode"], "not_evaluated")
        self.assertIs(config["capture"]["aabb_validation_enabled"], False)
        self.assertEqual(
            config["capture"]["image_space_overlap_policy"], "diagnostic_only")
        self.assertEqual(
            config["capture"]["plate_connected_geometry_validation_mode"],
            "manual_instance_mask_and_contact_sheet_review")
        self.assertEqual(
            config["capture"]["plate_connected_geometry_failure_code"],
            "PLATE_CONNECTED_GEOMETRY_PERSISTS")
        self.assertNotIn("maximum_bbox_overlap_ratio", config["capture"])
        self.assertNotIn("collision_epsilon_m", config["capture"])
        self.assertNotIn("minimum_slot_xy_separation_m", config["capture"])

    def test_source_contract_has_no_offset_or_orchestrator(self):
        source = CAPTURE_PATH.read_text(encoding="utf-8")
        self.assertNotIn("orchestrator.step", source)
        self.assertNotIn("semantic_id + 2", source)
        self.assertNotIn("_aabb_overlap_xyz", source)
        self.assertNotIn("footprint_collision", source)
        self.assertNotIn("REAL_OBJECT_FOOTPRINT_COLLISION", source)
        self.assertIn("sim.step(render=True)", source)
        self.assertIn("MAX_ANNOTATOR_READINESS_RENDER_FRAMES = 60", source)
        self.assertIn("[Q4 Capture] BODY_COMPLETE", source)


if __name__ == "__main__":
    unittest.main()
