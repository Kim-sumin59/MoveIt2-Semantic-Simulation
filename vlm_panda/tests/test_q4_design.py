import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path


VLM_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VLM_DIR))

from q4_common import (  # noqa: E402
    CONDITION_IDS,
    OBJECT_IDS,
    SLOT_IDS,
    atomic_write_json,
    atomic_write_jsonl,
    build_scene_plan,
    build_trial_plan,
    camera_condition_state,
    design_counts,
    load_config,
    load_jsonl,
    layout_object_position,
    object_to_slot,
    initial_spawn_offset_m,
    initial_spawn_position_m,
    resolve_runtime_slots,
    resolved_slot_center,
    sha256_file,
    validate_config,
)
from q4_capture_scenes import (  # noqa: E402
    _capture_status,
    _object_placement_errors,
    _object_visibility_errors,
    _resume_scene_valid,
)


CONFIG_PATH = VLM_DIR / "configs" / "q4_output_reproducibility.yaml"


class Q4DesignTest(unittest.TestCase):
    def setUp(self):
        self.config = load_config(CONFIG_PATH)

    def test_exact_design_counts_and_ids(self):
        counts = design_counts(self.config)
        self.assertEqual(counts["unique_scenes"], 25)
        self.assertEqual(counts["core_object_trials"], 125)
        self.assertEqual(counts["additional_baseline_trials"], 100)
        self.assertEqual(counts["total_object_trials"], 225)
        self.assertEqual(counts["scheduled_dino_calls"], 25)
        self.assertEqual(counts["scheduled_paligemma_naming_calls"], 225)
        self.assertEqual(counts["scheduled_paligemma_upright_calls"], 225)
        self.assertEqual(counts["scheduled_total_paligemma_generations"], 450)
        self.assertEqual(len(build_scene_plan(self.config)), 25)
        trials = build_trial_plan(self.config)
        self.assertEqual(len(trials), 225)
        self.assertEqual(len({row["trial_id"] for row in trials}), 225)
        baseline = [row for row in trials if row["visual_condition"] == "baseline"]
        self.assertEqual(len(baseline), 125)

    def test_latin_square_covers_every_slot(self):
        placements = {object_id: [] for object_id in OBJECT_IDS}
        for layout in self.config["layouts"]:
            for slot_id, object_id in layout["slot_to_object"].items():
                placements[object_id].append(slot_id)
        for object_id in OBJECT_IDS:
            self.assertEqual(set(placements[object_id]), set(SLOT_IDS))

    def test_runtime_slot_resolution_uses_production_pose_snapshot(self):
        config = copy.deepcopy(self.config)
        xy_positions = [(0.25, -0.40), (0.25, 0.0), (0.25, 0.40),
                        (0.65, -0.25), (0.65, 0.25)]
        poses = {
            object_id: {
                "position": [xy_positions[index][0], xy_positions[index][1], 0.2],
                "orientation": [1.0, 0.0, 0.0, 0.0],
            }
            for index, object_id in enumerate(OBJECT_IDS)
        }
        resolve_runtime_slots(config, poses)
        expected_xy = {
            "P0": [0.30, 0.40], "P1": [0.53, 0.20],
            "P2": [0.30, 0.00], "P3": [0.53, -0.20],
            "P4": [0.30, -0.40],
        }
        for slot, object_id in zip(config["slots"], OBJECT_IDS):
            self.assertEqual(
                slot["position_before_adjustment_xyz"],
                poses[object_id]["position"],
            )
            self.assertEqual(slot["position_xyz"][:2], expected_xy[slot["id"]])
            self.assertEqual(slot["position_xyz"][2], poses[object_id]["position"][2])
            self.assertEqual(slot["final_slot_xy"], expected_xy[slot["id"]])
            self.assertTrue(slot["slot_adjusted"])
            self.assertEqual(
                slot["position_after_adjustment_xyz"], slot["position_xyz"])
            self.assertEqual(
                next(item for item in config["objects"]
                     if item["id"] == object_id)["production_fixed_orientation"],
                poses[object_id]["orientation"],
            )
        expected_center = [
            sum(poses[object_id]["position"][axis] for object_id in OBJECT_IDS) / 5
            for axis in range(3)
        ]
        self.assertEqual(
            resolved_slot_center(
                config, position_field="position_before_adjustment_xyz"),
            expected_center,
        )
        self.assertEqual(
            config["slot_coordinate_policy"]["pre_adjustment_slot_center_xyz"],
            expected_center,
        )
        self.assertEqual(
            layout_object_position([0.9, -0.4, 0.01], [0.1, 0.2, 0.08]),
            [0.9, -0.4, 0.08],
        )

    def test_camera_conditions_are_absolute_and_reversible(self):
        baseline = [0.5, 1.5, 1.0]
        target = [0.0, 0.0, 0.2]
        base = camera_condition_state(baseline, target, "baseline")
        low = camera_condition_state(baseline, target, "low_illumination")
        elevated = camera_condition_state(baseline, target, "elevated_view")
        plus = camera_condition_state(baseline, target, "yaw_plus_10")
        minus = camera_condition_state(baseline, target, "yaw_minus_10")
        self.assertEqual(base["position"], baseline)
        self.assertEqual(low["position"], baseline)
        self.assertEqual(low["light_scale"], 0.60)
        self.assertAlmostEqual(elevated["position"][2], 1.08)
        radius = lambda p: ((p[0] - target[0]) ** 2 + (p[1] - target[1]) ** 2) ** 0.5
        self.assertAlmostEqual(radius(plus["position"]), radius(baseline), places=12)
        self.assertAlmostEqual(radius(minus["position"]), radius(baseline), places=12)

    def test_forbidden_correctness_fields_are_rejected(self):
        bad = copy.deepcopy(self.config)
        bad["expected_object_name"] = "mug"
        with self.assertRaisesRegex(ValueError, "forbidden correctness field"):
            validate_config(bad)

    def test_initial_spawn_offset_config_contract(self):
        self.assertEqual(self.config["experiment"]["schema_version"], 3)
        for object_id in OBJECT_IDS:
            self.assertEqual(
                initial_spawn_offset_m(self.config, object_id), [0.0, 0.0, 0.0])
            self.assertEqual(
                initial_spawn_position_m(
                    self.config, object_id, [0.3, 0.2, 0.04]),
                [0.3, 0.2, 0.04],
            )
        plate = next(item for item in self.config["objects"]
                     if item["id"] == "plate")
        self.assertEqual(
            plate["semantic_prim_path"],
            "/World/envs/env_0/Plate/beaker_500ml/beaker")
        self.assertEqual(
            plate["surrogate_asset_interpretation"],
            "flattened_beaker_plate")

    def test_startup_physics_bootstrap_config_contract(self):
        bootstrap = self.config["startup_physics_bootstrap"]
        self.assertEqual(bootstrap, {
            "enabled": True,
            "mode": "fixed_discarded_steps",
            "discarded_steps": 2,
            "render": True,
            "discard_outputs": True,
            "require_raw_physx_view": True,
            "require_finite_pose": True,
            "require_finite_velocity": True,
        })

    def test_invalid_initial_spawn_offsets_are_rejected(self):
        cases = [
            {"unknown": [0.0, 0.0, 0.1]},
            {"plate": [0.0, 0.1]},
            {"plate": [0.0, 0.0, float("nan")]},
            {"plate": [0.0, 0.0, "0.1"]},
        ]
        for offsets in cases:
            with self.subTest(offsets=offsets):
                bad = copy.deepcopy(self.config)
                bad["stabilization"]["initial_spawn_offsets_m"] = offsets
                with self.assertRaises(ValueError):
                    validate_config(bad)

    def test_duplicate_yaml_keys_are_rejected(self):
        source = CONFIG_PATH.read_text(encoding="utf-8")
        source = source.replace(
            "    plate: [0.0, 0.0, 0.0]",
            "    plate: [0.0, 0.0, 0.0]\n    plate: [0.0, 0.0, 0.20]",
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "duplicate.yaml"
            path.write_text(source, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate YAML key: plate"):
                load_config(path)

    def test_shared_zigzag_slots_are_explicit_and_bounded(self):
        policy = self.config["slot_coordinate_policy"]
        self.assertEqual(policy["mode"], "zigzag_y_spread_v1")
        self.assertEqual(policy["modified_slot_ids"], list(SLOT_IDS))
        self.assertIs(policy["object_specific_slot_override"], False)
        self.assertEqual(policy["slot_x_max_m"], 0.53)
        self.assertEqual(policy["slot_y_min_m"], -0.40)
        self.assertEqual(policy["slot_y_max_m"], 0.40)
        final = policy["final_slot_positions_xy"]
        self.assertEqual(final, {
            "P0": [0.30, 0.40], "P1": [0.53, 0.20],
            "P2": [0.30, 0.00], "P3": [0.53, -0.20],
            "P4": [0.30, -0.40],
        })
        self.assertLessEqual(max(xy[0] for xy in final.values()), 0.53)
        self.assertEqual(min(xy[1] for xy in final.values()), -0.40)
        self.assertEqual(max(xy[1] for xy in final.values()), 0.40)
        self.assertEqual({xy[0] for xy in final.values()}, {0.30, 0.53})
        self.assertEqual(
            policy["slot_adjustment_reason"],
            "reduce_table_edge_interaction_and_image_space_object_crowding")

    def test_every_object_uses_each_shared_slot_once(self):
        visits = {object_id: [] for object_id in OBJECT_IDS}
        for layout in self.config["layouts"]:
            for slot_id, object_id in layout["slot_to_object"].items():
                visits[object_id].append(slot_id)
        for object_id in OBJECT_IDS:
            self.assertEqual(set(visits[object_id]), set(SLOT_IDS))
            self.assertTrue(all(visits[object_id].count(slot_id) == 1
                                for slot_id in SLOT_IDS))

    def test_l00_l01_nominal_xy_comes_only_from_resolved_shared_slots(self):
        config = copy.deepcopy(self.config)
        production_xy = [
            [0.25, -0.40], [0.25, 0.00], [0.25, 0.40],
            [0.65, -0.25], [0.65, 0.25],
        ]
        production_poses = {
            object_id: {
                "position": [*production_xy[index], 0.01 + index * 0.01],
                "orientation": [1.0, 0.0, 0.0, 0.0],
            }
            for index, object_id in enumerate(OBJECT_IDS)
        }
        resolved = resolve_runtime_slots(config, production_poses)
        slots = {item["id"]: item["position_xyz"] for item in resolved["slots"]}
        expected = {
            0: {"mustard": "P0", "mug": "P1", "plate": "P2",
                "spam": "P3", "banana": "P4"},
            1: {"mustard": "P1", "mug": "P2", "plate": "P3",
                "spam": "P4", "banana": "P0"},
        }
        for layout_id, assignment in expected.items():
            self.assertEqual(object_to_slot(resolved, layout_id), assignment)
            for object_id, slot_id in assignment.items():
                nominal = layout_object_position(
                    slots[slot_id], production_poses[object_id]["position"])
                self.assertEqual(nominal[:2], slots[slot_id][:2])
                self.assertNotEqual(
                    nominal[:2], production_poses[object_id]["position"][:2])
                self.assertEqual(
                    nominal[2], production_poses[object_id]["position"][2])

    def test_atomic_jsonl_roundtrip_and_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            json_path = root / "state.json"
            jsonl_path = root / "records.jsonl"
            atomic_write_json(json_path, {"status": "complete"})
            first_hash = sha256_file(json_path)
            atomic_write_json(json_path, {"status": "complete"})
            self.assertEqual(first_hash, sha256_file(json_path))
            atomic_write_jsonl(jsonl_path, [{"id": 1}, {"id": 2}])
            self.assertEqual(load_jsonl(jsonl_path), [{"id": 1}, {"id": 2}])
            leftovers = [p.name for p in root.iterdir() if p.name.startswith(".")]
            self.assertEqual(leftovers, [])

    def test_capture_manifest_resume_visibility_and_light_rejection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rgb = root / "frame.png"
            depth = root / "depth.npy"
            instance_info = root / "instance_info.json"
            bbox_info = root / "bbox_info.json"
            rgb.write_bytes(b"rgb")
            depth.write_bytes(b"depth")
            instance_info.write_text("{}")
            bbox_info.write_text("{}")
            objects = []
            for index, object_id in enumerate(OBJECT_IDS):
                objects.append({
                    "scene_object_id": object_id,
                    "prim_path": f"/World/{object_id}",
                    "semantic_prim_path": f"/World/{object_id}",
                    "slot_id": SLOT_IDS[index],
                    "slot_position_before_adjustment": [index, 0, 0],
                    "slot_position_after_adjustment": [index, 0, 0],
                    "final_slot_xy": [index, 0],
                    "slot_adjusted": False,
                    "world_position": [index, 0, 0],
                    "world_orientation": [1, 0, 0, 0],
                    "desired_world_position": [index, 0, 0],
                    "placement_position_error_m": 0.0,
                    "requested_layout_position": [index, 0, 0],
                    "requested_layout_orientation": [1, 0, 0, 0],
                    "nominal_layout_position": [index, 0, 0],
                    "nominal_layout_orientation": [1, 0, 0, 0],
                    "initial_spawn_offset_m": [0, 0, 0],
                    "initial_spawn_position": [index, 0, 0],
                    "initial_spawn_orientation": [1, 0, 0, 0],
                    "stabilized_position": [index, 0, 0],
                    "stabilized_orientation": [1, 0, 0, 0],
                    "nominal_to_spawn_position_delta_m": 0.0,
                    "spawn_to_stabilized_position_delta_m": 0.0,
                    "spawn_to_stabilized_orientation_delta_deg": 0.0,
                    "nominal_to_stabilized_position_delta_m": 0.0,
                    "nominal_to_stabilized_orientation_delta_deg": 0.0,
                    "requested_to_stabilized_position_delta_m": 0.0,
                    "requested_to_stabilized_orientation_delta_deg": 0.0,
                    "final_stabilization_linear_velocity_mps": [0, 0, 0],
                    "final_stabilization_angular_velocity_radps": [0, 0, 0],
                    "final_linear_velocity_mps": [0, 0, 0],
                    "final_angular_velocity_radps": [0, 0, 0],
                    "stabilization_duration_sec": 3.0,
                    "stabilization_step_count": 180,
                    "snapshot_id": "Q4__L00__STABILIZED__abc",
                    "capture_position": [index, 0, 0],
                    "capture_orientation": [1, 0, 0, 0],
                    "snapshot_to_capture_position_delta_m": 0.0,
                    "snapshot_to_capture_orientation_delta_deg": 0.0,
                    "gt_centroid_world": [index, 0, 0],
                    "gt_bbox_xyxy": [0, 0, 20, 20],
                    "gt_bbox_area_px": 400,
                    "bbox_center_px": [10.0, 10.0],
                    "bbox_width_px": 20.0,
                    "bbox_height_px": 20.0,
                    "bbox_in_frame": True,
                    "bbox_fully_in_image_bounds": True,
                    "bbox_boundary_clipped": False,
                    "visible_fraction": 1.0,
                    "segmentation_instance_id": index + 1,
                    "mask_pixel_count": 400,
                    "segmentation_mapping_source": "bbox_primpath_overlap_assignment",
                    "matched_prim_path": f"/World/{object_id}",
                    "overlap_pixel_count": 400,
                    "bbox_instance_coverage": 1.0,
                    "bbox_overlap_ratios": {},
                })
            record = {
                "scene_id": "Q4__L00__Cbaseline",
                "layout_id": 0,
                "visual_condition": "baseline",
                "capture_status": "valid",
                "right_rgb_path": str(rgb),
                "right_rgb_sha256": sha256_file(rgb),
                "right_depth_path": str(depth),
                "right_depth_sha256": sha256_file(depth),
                "instance_info_path": str(instance_info),
                "instance_info_sha256": sha256_file(instance_info),
                "bbox_info_path": str(bbox_info),
                "bbox_info_sha256": sha256_file(bbox_info),
                "collision_validation_mode": "not_evaluated",
                "aabb_validation_enabled": False,
                "layout_stabilization_snapshot_id": "Q4__L00__STABILIZED__abc",
                "stabilization_duration_sec": 3.0,
                "stabilization_step_count": 180,
                "stabilized_pose_source": "RigidObject.data.root_state_w",
                "requested_to_stabilized_drift_summary": {},
                "snapshot_to_capture_drift_summary": {},
                "stabilization_final_velocity_summary": {},
                "image_space_overlap_diagnostic": {},
                "camera_world_position": [0, 0, 0],
                "camera_world_orientation": [1, 0, 0, 0],
                "camera_intrinsics": {"fx_px": 1},
                "camera_extrinsics": {"position": [0, 0, 0]},
                "objects": objects,
            }
            record["plate_diagnostic_crop_source"] = "diagnostic_gt_bbox_crop"
            for stem in (
                    "plate_bbox_overlay", "plate_instance_overlay", "plate_mask",
                    "plate_gt_bbox_crop", "plate_gt_bbox_crop_annotated",
                    "target_overlap_overlay"):
                path = root / f"{stem}.png"
                path.write_bytes(stem.encode("utf-8"))
                record[f"{stem}_path"] = str(path)
                record[f"{stem}_sha256"] = sha256_file(path)
            self.assertTrue(_resume_scene_valid(record))
            record["objects"][0]["gt_bbox_xyxy"] = None
            self.assertFalse(_resume_scene_valid(record))

            bad_objects = copy.deepcopy(objects)
            bad_objects[0]["gt_bbox_area_px"] = 1
            bad_objects[1]["visible_fraction"] = 0.0
            bad_objects[2]["bbox_overlap_ratios"] = {"mug": 0.9}
            errors = _object_visibility_errors(bad_objects, self.config)
            self.assertEqual(len(errors), 2)
            self.assertFalse(any("overlap" in error.lower() for error in errors))
            self.assertEqual(_capture_status(errors), "OBJECT_VISIBILITY_FAILED")
            overlap_only = copy.deepcopy(objects[2])
            overlap_only["bbox_overlap_ratios"] = {"mustard": 1.0}
            self.assertEqual(
                _object_visibility_errors([overlap_only], self.config), [])
            self.assertEqual(_capture_status([]), "valid")
            self.assertEqual(
                _capture_status([], light_available=False),
                "LIGHT_CONTROL_UNAVAILABLE",
            )
            self.assertEqual(
                _capture_status([], camera_configured=False),
                "CAMERA_CONFIGURATION_FAILED",
            )
            placement_objects = [{
                "scene_object_id": "mug",
                "world_position": [0.0, 0.0, 0.0],
                "placement_position_error_m": 0.0,
                "snapshot_to_capture_position_delta_m": 0.0,
                # Deliberately overlapping legacy diagnostics must be ignored.
                "gt_world_aabb_min": [0.0, 0.0, 0.0],
                "gt_world_aabb_max": [0.1, 0.1, 0.1],
            }, {
                "scene_object_id": "plate",
                "world_position": [0.05, 0.05, 0.0],
                "placement_position_error_m": 0.04,
                "snapshot_to_capture_position_delta_m": 0.04,
                "gt_world_aabb_min": [0.05, 0.05, 0.0],
                "gt_world_aabb_max": [0.2, 0.2, 0.1],
            }]
            placement_errors = _object_placement_errors(
                placement_objects, self.config)
            self.assertTrue(any(error.startswith("OBJECT_SNAPSHOT_DRIFT")
                                for error in placement_errors))
            self.assertFalse(any("COLLISION" in error for error in placement_errors))


if __name__ == "__main__":
    unittest.main()
