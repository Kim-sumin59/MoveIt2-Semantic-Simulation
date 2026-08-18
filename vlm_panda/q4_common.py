"""Pure design, mapping, hashing, and atomic-I/O helpers for Q4."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import yaml

from vla_policy_helpers import GROUNDING_DINO_MODEL_ID, PALIGEMMA_MODEL_ID


OBJECT_IDS = ("mustard", "mug", "plate", "spam", "banana")
SLOT_IDS = ("P0", "P1", "P2", "P3", "P4")
CONDITION_IDS = (
    "baseline", "yaw_plus_10", "yaw_minus_10", "elevated_view",
    "low_illumination",
)


class _UniqueKeySafeLoader(yaml.SafeLoader):
    """Reject duplicate YAML keys so object-specific settings are unambiguous."""


def _construct_unique_mapping(loader, node, deep=False):
    mapping = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise ValueError(f"Q4 duplicate YAML key: {key}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeySafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)
Q4_INFERENCE_ARTIFACTS_DIRNAME = "inference_artifacts"
Q4_INFERENCE_METADATA_FILENAME = "inference_metadata.json"
Q4_RAW_OUTPUTS_FILENAME = "q4_raw_outputs.jsonl"
Q4_DINO_GENERIC_CROP_SOURCE = "dino_generic_bbox"
Q4_DINO_LEGACY_CROP_SOURCE = "dino_bbox"
CAPTURE_INPUT_MANIFEST_FILE_FIELDS = (
    "right_rgb_path",
    "right_depth_path",
    "instance_segmentation_path",
    "instance_info_path",
    "gt_bbox_path",
    "bbox_info_path",
)
OBJECT_PRIM_PATHS = {
    "mustard": "/World/envs/env_0/Mustard",
    "mug": "/World/envs/env_0/Mug",
    "plate": "/World/envs/env_0/Plate",
    "spam": "/World/envs/env_0/SpamMeatCan",
    "banana": "/World/envs/env_0/Banana",
}
EXPECTED_LAYOUTS = (
    {"P0": "mustard", "P1": "mug", "P2": "plate", "P3": "spam", "P4": "banana"},
    {"P0": "banana", "P1": "mustard", "P2": "mug", "P3": "plate", "P4": "spam"},
    {"P0": "spam", "P1": "banana", "P2": "mustard", "P3": "mug", "P4": "plate"},
    {"P0": "plate", "P1": "spam", "P2": "banana", "P3": "mustard", "P4": "mug"},
    {"P0": "mug", "P1": "plate", "P2": "spam", "P3": "banana", "P4": "mustard"},
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def q4_inference_paths(run_dir: str | os.PathLike) -> dict[str, Path]:
    run_dir = Path(run_dir)
    artifact_dir = run_dir / Q4_INFERENCE_ARTIFACTS_DIRNAME
    return {
        "artifact_dir": artifact_dir,
        "metadata": artifact_dir / Q4_INFERENCE_METADATA_FILENAME,
        "raw_outputs": artifact_dir / Q4_RAW_OUTPUTS_FILENAME,
        "legacy_raw_outputs": run_dir / Q4_RAW_OUTPUTS_FILENAME,
        "dino_dir": artifact_dir / "dino",
        "crop_dir": artifact_dir / "crops",
        "trial_dir": artifact_dir / "trials",
    }


def q4_raw_outputs_read_path(
    run_dir: str | os.PathLike, *, allow_legacy: bool = True,
) -> Path:
    paths = q4_inference_paths(run_dir)
    if paths["raw_outputs"].is_file() or not allow_legacy:
        return paths["raw_outputs"]
    if paths["legacy_raw_outputs"].is_file():
        return paths["legacy_raw_outputs"]
    return paths["raw_outputs"]


def normalize_q4_crop_source(value: object) -> object:
    if value == Q4_DINO_LEGACY_CROP_SOURCE:
        return Q4_DINO_GENERIC_CROP_SOURCE
    return value


def q4_capture_input_paths(run_dir: str | os.PathLike) -> list[Path]:
    """Return the immutable Capture input set, excluding inference/log outputs."""
    run_dir = Path(run_dir)
    paths = [
        run_dir / "capture_manifest.jsonl",
        run_dir / "run_metadata.json",
        run_dir / "config_snapshot.yaml",
    ]
    for record in load_jsonl(paths[0]):
        for field in CAPTURE_INPUT_MANIFEST_FILE_FIELDS:
            value = record.get(field)
            if not value:
                raise ValueError(
                    f"Q4_CAPTURE_INPUT_FIELD_MISSING:{record.get('scene_id')}:{field}")
            paths.append(Path(value))
    unique = []
    seen = set()
    for path in paths:
        resolved = path.resolve()
        if resolved not in seen:
            unique.append(resolved)
            seen.add(resolved)
    return unique


def load_config(path: str | os.PathLike) -> dict:
    with open(path, "r", encoding="utf-8") as stream:
        config = yaml.load(stream, Loader=_UniqueKeySafeLoader)
    validate_config(config)
    return config


def initial_spawn_offset_m(config: Mapping, object_id: str) -> list[float]:
    """Return the Q4 initial placement offset in meters, defaulting to zero."""
    if object_id not in OBJECT_IDS:
        raise ValueError(f"unknown Q4 initial spawn offset object: {object_id}")
    offsets = config.get("stabilization", {}).get("initial_spawn_offsets_m", {})
    if not isinstance(offsets, Mapping):
        raise ValueError("stabilization.initial_spawn_offsets_m must be a mapping")
    unknown = set(offsets) - set(OBJECT_IDS)
    if unknown:
        raise ValueError(f"unknown Q4 initial spawn offset objects: {sorted(unknown)}")
    value = offsets.get(object_id, (0.0, 0.0, 0.0))
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(
            f"initial spawn offset for {object_id} must contain three meter values")
    parsed = []
    for component in value:
        if isinstance(component, bool) or not isinstance(component, (int, float)):
            raise ValueError(
                f"initial spawn offset for {object_id} must be numeric meters")
        component = float(component)
        if not math.isfinite(component):
            raise ValueError(
                f"initial spawn offset for {object_id} must be finite meters")
        parsed.append(component)
    return parsed


def initial_spawn_position_m(
        config: Mapping, object_id: str,
        nominal_position: Sequence[float]) -> list[float]:
    """Apply the configured offset exactly once to a nominal layout position."""
    if len(nominal_position) != 3:
        raise ValueError("nominal Q4 position must contain three meter values")
    nominal = [float(value) for value in nominal_position]
    if not all(math.isfinite(value) for value in nominal):
        raise ValueError("nominal Q4 position must contain finite meter values")
    offset = initial_spawn_offset_m(config, object_id)
    return [nominal[index] + offset[index] for index in range(3)]


def dump_yaml_atomic(path: str | os.PathLike, payload: Mapping) -> None:
    atomic_write_text(path, yaml.safe_dump(dict(payload), sort_keys=False, allow_unicode=True))


def validate_config(config: Mapping, *, require_resolved_slots: bool = False) -> None:
    forbidden = {
        "expected_object_name", "expected_keep_upright", "correct_name",
        "correct_upright", "speed_bands", "speed_band_ground_truth",
        "expected_speed_band",
    }

    def walk(value):
        if isinstance(value, Mapping):
            for key, nested in value.items():
                if key in forbidden:
                    raise ValueError(f"Q4 forbidden correctness field: {key}")
                walk(nested)
        elif isinstance(value, list):
            for nested in value:
                walk(nested)

    walk(config)
    objects = config.get("objects", [])
    object_ids = tuple(item.get("id") for item in objects)
    if object_ids != OBJECT_IDS:
        raise ValueError(f"objects must be exactly {OBJECT_IDS}, got {object_ids}")
    prim_paths = {item["id"]: item.get("prim_path") for item in objects}
    if prim_paths != OBJECT_PRIM_PATHS:
        raise ValueError(f"object prim paths differ from preregistered paths: {prim_paths}")
    slots = config.get("slots", [])
    slot_ids = tuple(item.get("id") for item in slots)
    if slot_ids != SLOT_IDS:
        raise ValueError(f"slots must be exactly {SLOT_IDS}, got {slot_ids}")
    if require_resolved_slots and any(item.get("position_xyz") is None for item in slots):
        raise ValueError("slot positions were not resolved from the production scene")
    if require_resolved_slots:
        xy_positions = {
            (round(float(item["position_xyz"][0]), 9),
             round(float(item["position_xyz"][1]), 9))
            for item in slots
        }
        if len(xy_positions) != len(SLOT_IDS):
            raise ValueError("production slot XY positions must be five distinct positions")
        roi = config["capture"].get("operational_roi", {})
        for item in objects:
            position = item.get("production_initial_position")
            if position is None:
                raise ValueError(f"missing production initial position for {item['id']}")
            for axis_index, axis in enumerate(("x", "y", "z")):
                bounds = roi.get(axis)
                if bounds and not (float(bounds[0]) <= float(position[axis_index]) <= float(bounds[1])):
                    raise ValueError(
                        f"production position for {item['id']} is outside {axis} ROI: {position}")
    if config["capture"].get("collision_validation_mode") != "not_evaluated":
        raise ValueError("Q4 collision_validation_mode must be 'not_evaluated'")
    if config["capture"].get("aabb_validation_enabled") is not False:
        raise ValueError("Q4 aabb_validation_enabled must be false")
    if config["capture"].get("image_space_overlap_policy") != "diagnostic_only":
        raise ValueError("Q4 image-space overlap policy must be diagnostic_only")
    if config["capture"].get("plate_connected_geometry_validation_mode") != (
            "manual_instance_mask_and_contact_sheet_review"):
        raise ValueError("Q4 plate connected-geometry review mode is invalid")
    if config["capture"].get("plate_connected_geometry_failure_code") != (
            "PLATE_CONNECTED_GEOMETRY_PERSISTS"):
        raise ValueError("Q4 plate connected-geometry failure code is invalid")
    if "maximum_bbox_overlap_ratio" in config["capture"]:
        raise ValueError("Q4 bbox overlap must not have a failure threshold")
    slot_policy = config.get("slot_coordinate_policy", {})
    if slot_policy.get("mode") != "zigzag_y_spread_v1":
        raise ValueError("Q4 slot coordinate policy mode is invalid")
    modified_slot_ids = tuple(slot_policy.get("modified_slot_ids", ()))
    if modified_slot_ids != SLOT_IDS:
        raise ValueError("Q4 modified slot IDs must cover all shared slots")
    if slot_policy.get("object_specific_slot_override") is not False:
        raise ValueError("Q4 object-specific slot overrides are forbidden")
    if float(slot_policy.get("slot_x_max_m", float("nan"))) != 0.53:
        raise ValueError("Q4 shared slot maximum X must be 0.53 m")
    if float(slot_policy.get("slot_y_min_m", float("nan"))) != -0.40:
        raise ValueError("Q4 shared slot minimum Y must be -0.40 m")
    if float(slot_policy.get("slot_y_max_m", float("nan"))) != 0.40:
        raise ValueError("Q4 shared slot maximum Y must be 0.40 m")
    if slot_policy.get("slot_adjustment_reason") != (
            "reduce_table_edge_interaction_and_image_space_object_crowding"):
        raise ValueError("Q4 slot adjustment reason is invalid")
    if slot_policy.get("orientation_policy") != (
            "preserve_object_production_orientation"):
        raise ValueError("Q4 slot orientation policy is invalid")
    if slot_policy.get("support_z_policy") != (
            "preserve_object_production_support_z"):
        raise ValueError("Q4 slot support-Z policy is invalid")
    if slot_policy.get("scene_center_policy") != (
            "preserve_pre_adjustment_slot_center"):
        raise ValueError("Q4 camera scene-center policy is invalid")
    if config.get("camera", {}).get("look_at_target_source") != (
            "pre_adjustment_resolved_slot_position_mean"):
        raise ValueError("Q4 camera look-at source must preserve the original scene center")
    original_positions = slot_policy.get("original_slot_positions_xy", {})
    final_positions = slot_policy.get("final_slot_positions_xy", {})
    if set(original_positions) != set(modified_slot_ids):
        raise ValueError("Q4 original slot XY positions must cover P0..P4")
    if set(final_positions) != set(modified_slot_ids):
        raise ValueError("Q4 final slot XY positions must cover P0..P4")
    expected_final = {
        "P0": [0.30, 0.40],
        "P1": [0.53, 0.20],
        "P2": [0.30, 0.00],
        "P3": [0.53, -0.20],
        "P4": [0.30, -0.40],
    }
    for slot_id in modified_slot_ids:
        original = original_positions[slot_id]
        final = final_positions[slot_id]
        if (not isinstance(original, (list, tuple)) or len(original) != 2
                or not isinstance(final, (list, tuple)) or len(final) != 2):
            raise ValueError(f"Q4 slot {slot_id} positions must contain xy")
        if not all(isinstance(value, (int, float)) and not isinstance(value, bool)
                   and math.isfinite(float(value)) for value in (*original, *final)):
            raise ValueError(f"Q4 slot {slot_id} positions must be finite numeric meters")
        if [float(value) for value in final] != expected_final[slot_id]:
            raise ValueError(f"Q4 slot {slot_id} final XY is invalid")
    if len({tuple(map(float, xy)) for xy in final_positions.values()}) != 5:
        raise ValueError("Q4 final shared slot XY positions must be distinct")
    conditions = tuple(item.get("id") for item in config.get("visual_conditions", []))
    if conditions != CONDITION_IDS:
        raise ValueError(f"visual conditions must be exactly {CONDITION_IDS}, got {conditions}")
    repeats = int(config["experiment"]["baseline_repeat_count_total"])
    if repeats != 5:
        raise ValueError("baseline_repeat_count_total must be 5")
    if config["dino"].get("model_id") != GROUNDING_DINO_MODEL_ID:
        raise ValueError("DINO model_id differs from production")
    if config["dino"].get("query") != "object .":
        raise ValueError("DINO query must be the production generic query 'object .'")
    if config["naming"].get("model_id") != PALIGEMMA_MODEL_ID:
        raise ValueError("naming model_id differs from production")
    if config["upright"].get("model_id") != PALIGEMMA_MODEL_ID:
        raise ValueError("upright model_id differs from production")
    if not all(config[section].get("local_files_only") is True
               for section in ("dino", "naming", "upright")):
        raise ValueError("Q4 model configuration must remain local_files_only")
    if int(config["upright"].get("crop_half_size_px")) != 64:
        raise ValueError("upright crop half size must remain 64 px")
    if int(config["upright"].get("output_size_px")) != 128:
        raise ValueError("upright output size must remain 128 px")
    if int(config["upright"].get("minimum_raw_crop_size_px")) != 32:
        raise ValueError("upright minimum raw crop size must remain 32 px")
    if float(config["lighting"].get("low_illumination_scale")) != 0.60:
        raise ValueError("low illumination scale must remain 0.60")
    stabilization = config.get("stabilization", {})
    if float(stabilization.get("duration_sec", 0.0)) != 3.0:
        raise ValueError("Q4 stabilization duration_sec must be 3.0")
    if stabilization.get("mode") != "fixed_duration":
        raise ValueError("Q4 stabilization mode must be fixed_duration")
    required_stabilization_flags = (
        "apply_once_per_layout",
        "zero_velocity_before_stabilization",
        "snapshot_final_pose",
        "restore_snapshot_per_visual_condition",
    )
    if not all(stabilization.get(key) is True for key in required_stabilization_flags):
        raise ValueError("all Q4 stabilization control flags must be true")
    bootstrap = config.get("startup_physics_bootstrap", {})
    if bootstrap.get("enabled") is not True:
        raise ValueError("Q4 startup physics bootstrap must be enabled")
    if bootstrap.get("mode") != "fixed_discarded_steps":
        raise ValueError("Q4 bootstrap mode must be fixed_discarded_steps")
    if (not isinstance(bootstrap.get("discarded_steps"), int)
            or int(bootstrap["discarded_steps"]) != 2):
        raise ValueError("Q4 bootstrap discarded_steps must be the integer two")
    if bootstrap.get("render") is not True:
        raise ValueError("Q4 bootstrap must render each physics step")
    if bootstrap.get("discard_outputs") is not True:
        raise ValueError("Q4 bootstrap outputs must be discarded")
    for key in (
            "require_raw_physx_view", "require_finite_pose",
            "require_finite_velocity"):
        if bootstrap.get(key) is not True:
            raise ValueError(f"Q4 bootstrap {key} must be enabled")
    for object_id in OBJECT_IDS:
        if initial_spawn_offset_m(config, object_id) != [0.0, 0.0, 0.0]:
            raise ValueError("all Q4 initial spawn offsets must be zero")
    validate_latin_square(config)


def validate_latin_square(config: Mapping) -> None:
    layouts = config.get("layouts", [])
    if len(layouts) != 5:
        raise ValueError("exactly five layouts are required")
    placements = {object_id: [] for object_id in OBJECT_IDS}
    for expected_layout_id, layout in enumerate(layouts):
        if int(layout.get("layout_id")) != expected_layout_id:
            raise ValueError("layout IDs must be 0..4 in order")
        mapping = layout.get("slot_to_object", {})
        if set(mapping) != set(SLOT_IDS) or set(mapping.values()) != set(OBJECT_IDS):
            raise ValueError(f"invalid Latin-square layout {expected_layout_id}: {mapping}")
        if mapping != EXPECTED_LAYOUTS[expected_layout_id]:
            raise ValueError(f"layout {expected_layout_id} differs from preregistered mapping")
        for slot_id, object_id in mapping.items():
            placements[object_id].append(slot_id)
    for object_id, seen_slots in placements.items():
        if set(seen_slots) != set(SLOT_IDS) or len(seen_slots) != 5:
            raise ValueError(f"{object_id} does not occupy every slot exactly once")


def design_counts(config: Mapping) -> dict:
    layouts = len(config["layouts"])
    conditions = len(config["visual_conditions"])
    objects = len(config["objects"])
    repeats = int(config["experiment"]["baseline_repeat_count_total"])
    unique_scenes = layouts * conditions
    core = unique_scenes * objects
    additional = layouts * objects * (repeats - 1)
    total = core + additional
    return {
        "unique_scenes": unique_scenes,
        "objects_per_scene": objects,
        "core_object_trials": core,
        "baseline_repeat_count_total": repeats,
        "additional_baseline_trials": additional,
        "total_object_trials": total,
        "scheduled_dino_calls": unique_scenes,
        "scheduled_paligemma_naming_calls": total,
        "scheduled_paligemma_upright_calls": total,
        "scheduled_total_paligemma_generations": total * 2,
    }


def print_design(config: Mapping) -> None:
    counts = design_counts(config)
    print("[Q4 Design]")
    for key, value in counts.items():
        print(f"{key}={value}")


def scene_id(layout_id: int, condition: str) -> str:
    return f"Q4__L{int(layout_id):02d}__C{condition}"


def trial_id(layout_id: int, condition: str, object_id: str, repeat_index: int) -> str:
    return f"Q4__L{int(layout_id):02d}__C{condition}__T{object_id}__R{int(repeat_index)}"


def build_scene_plan(config: Mapping) -> list[dict]:
    return [
        {
            "scene_id": scene_id(layout["layout_id"], condition["id"]),
            "layout_id": int(layout["layout_id"]),
            "visual_condition": condition["id"],
        }
        for layout in config["layouts"]
        for condition in config["visual_conditions"]
    ]


def build_trial_plan(config: Mapping) -> list[dict]:
    trials = []
    repeats = int(config["experiment"]["baseline_repeat_count_total"])
    for scene in build_scene_plan(config):
        repeat_indices = range(repeats) if scene["visual_condition"] == "baseline" else range(1)
        for object_id in OBJECT_IDS:
            for repeat_index in repeat_indices:
                trials.append(
                    {
                        **scene,
                        "scene_object_id": object_id,
                        "repeat_index": repeat_index,
                        "trial_id": trial_id(
                            scene["layout_id"], scene["visual_condition"], object_id,
                            repeat_index,
                        ),
                    }
                )
    identifiers = [item["trial_id"] for item in trials]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("duplicate Q4 trial ID")
    expected = design_counts(config)["total_object_trials"]
    if len(trials) != expected:
        raise ValueError(f"trial plan count {len(trials)} != {expected}")
    return trials


def object_to_slot(config: Mapping, layout_id: int) -> dict[str, str]:
    layout = next(item for item in config["layouts"] if int(item["layout_id"]) == int(layout_id))
    return {object_id: slot_id for slot_id, object_id in layout["slot_to_object"].items()}


def resolve_runtime_slots(config: dict, object_poses: Mapping[str, Mapping]) -> dict:
    """Resolve randomized production Q3 initial poses without inventing coordinates."""
    object_by_id = {item["id"]: item for item in config["objects"]}
    for object_id, pose in object_poses.items():
        object_by_id[object_id]["production_initial_position"] = list(pose["position"])
        object_by_id[object_id]["production_fixed_orientation"] = list(pose["orientation"])
    final_positions = config["slot_coordinate_policy"]["final_slot_positions_xy"]
    for slot in config["slots"]:
        source_id = slot["production_source_object"]
        before = [float(value) for value in object_poses[source_id]["position"]]
        adjusted = slot["id"] in final_positions
        final_xy = [float(value) for value in final_positions[slot["id"]]]
        after = [final_xy[0], final_xy[1], before[2]]
        slot["position_before_adjustment_xyz"] = before
        slot["position_xyz"] = after
        slot["position_after_adjustment_xyz"] = list(after)
        slot["final_slot_xy"] = final_xy
        slot["slot_adjusted"] = adjusted
    policy = config["slot_coordinate_policy"]
    policy["pre_adjustment_slot_center_xyz"] = [
        sum(float(slot["position_before_adjustment_xyz"][axis])
            for slot in config["slots"]) / len(config["slots"])
        for axis in range(3)
    ]
    policy["post_adjustment_slot_center_xyz"] = [
        sum(float(slot["position_after_adjustment_xyz"][axis])
            for slot in config["slots"]) / len(config["slots"])
        for axis in range(3)
    ]
    validate_config(config, require_resolved_slots=True)
    return config


def resolved_slot_center(
        config: Mapping, *, position_field: str = "position_xyz") -> list[float]:
    positions = [slot.get(position_field) for slot in config["slots"]]
    if any(position is None for position in positions):
        raise ValueError("slot positions are unresolved")
    return [sum(float(p[i]) for p in positions) / len(positions) for i in range(3)]


def layout_object_position(
    slot_position: Sequence[float], object_initial_position: Sequence[float],
) -> list[float]:
    """Exchange slot XY while preserving the object's production support Z."""
    return [float(slot_position[0]), float(slot_position[1]),
            float(object_initial_position[2])]


def camera_condition_state(
    baseline_position: Sequence[float], look_at: Sequence[float], condition: str,
    *, yaw_orbit_deg: float = 10.0, elevated_delta_z_m: float = 0.08,
    baseline_light_scale: float = 1.0,
) -> dict:
    bx, by, bz = map(float, baseline_position)
    tx, ty, tz = map(float, look_at)
    if condition in ("yaw_plus_10", "yaw_minus_10"):
        angle = math.radians(yaw_orbit_deg if condition == "yaw_plus_10" else -yaw_orbit_deg)
        dx, dy = bx - tx, by - ty
        position = [tx + math.cos(angle) * dx - math.sin(angle) * dy,
                    ty + math.sin(angle) * dx + math.cos(angle) * dy, bz]
    elif condition == "elevated_view":
        position = [bx, by, bz + elevated_delta_z_m]
    else:
        position = [bx, by, bz]
    return {
        "position": position,
        "look_at": [tx, ty, tz],
        "light_scale": 0.60 if condition == "low_illumination" else baseline_light_scale,
    }


def quaternion_wxyz_to_matrix(quaternion: Sequence[float]) -> list[list[float]]:
    w, x, y, z = map(float, quaternion)
    norm = math.sqrt(w*w + x*x + y*y + z*z)
    if norm <= 0:
        raise ValueError("zero quaternion")
    w, x, y, z = w/norm, x/norm, y/norm, z/norm
    return [
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ]


def matmul3(left: Sequence[Sequence[float]], right: Sequence[Sequence[float]]) -> list[list[float]]:
    return [[sum(left[i][k] * right[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def production_camera_rotation(
    camera_orientation_wxyz: Sequence[float], pitch_correction_deg: float,
) -> list[list[float]]:
    rotation = quaternion_wxyz_to_matrix(camera_orientation_wxyz)
    angle = math.radians(float(pitch_correction_deg))
    correction = [[1.0, 0.0, 0.0], [0.0, math.cos(angle), -math.sin(angle)],
                  [0.0, math.sin(angle), math.cos(angle)]]
    return matmul3(rotation, correction)


def transpose3(matrix: Sequence[Sequence[float]]) -> list[list[float]]:
    return [[matrix[j][i] for j in range(3)] for i in range(3)]


def matvec3(matrix: Sequence[Sequence[float]], vector: Sequence[float]) -> list[float]:
    return [sum(matrix[i][j] * float(vector[j]) for j in range(3)) for i in range(3)]


def world_to_pixel(
    world_point: Sequence[float], camera_position: Sequence[float],
    camera_orientation_wxyz: Sequence[float], intrinsics: Mapping,
    *, pitch_correction_deg: float = 0.0, image_size: Sequence[int] | None = None,
) -> tuple[int, int] | None:
    rotation = production_camera_rotation(camera_orientation_wxyz, pitch_correction_deg)
    relative = [float(world_point[i]) - float(camera_position[i]) for i in range(3)]
    camera_point = matvec3(transpose3(rotation), relative)
    if camera_point[2] <= 0.01:
        return None
    u = int(camera_point[0] * float(intrinsics["fx_px"]) / camera_point[2] + float(intrinsics["cx_px"]))
    v = int(camera_point[1] * float(intrinsics["fy_px"]) / camera_point[2] + float(intrinsics["cy_px"]))
    if image_size is not None:
        width, height = map(int, image_size)
        if not (0 <= u < width and 0 <= v < height):
            return None
    return u, v


def pixel_to_world(
    u: int, v: int, depth: float, camera_position: Sequence[float],
    camera_orientation_wxyz: Sequence[float], intrinsics: Mapping,
    *, pitch_correction_deg: float = 0.0,
) -> list[float]:
    camera_point = [
        (float(u) + 0.5 - float(intrinsics["cx_px"])) * depth / float(intrinsics["fx_px"]),
        (float(v) + 0.5 - float(intrinsics["cy_px"])) * depth / float(intrinsics["fy_px"]),
        float(depth),
    ]
    rotation = production_camera_rotation(camera_orientation_wxyz, pitch_correction_deg)
    rotated = matvec3(rotation, camera_point)
    return [rotated[i] + float(camera_position[i]) for i in range(3)]


def fixed_crop_bounds(
    center: Sequence[int], image_size: Sequence[int], half_size: int,
    minimum_raw_size: int,
) -> dict:
    u, v = map(int, center)
    width, height = map(int, image_size)
    raw = [u - half_size, v - half_size, u + half_size, v + half_size]
    clipped = [max(0, raw[0]), max(0, raw[1]), min(width, raw[2]), min(height, raw[3])]
    crop_width, crop_height = clipped[2] - clipped[0], clipped[3] - clipped[1]
    valid = crop_width >= minimum_raw_size and crop_height >= minimum_raw_size
    return {
        "raw_crop_bounds": raw,
        "clipped_crop_bounds": clipped,
        "was_clipped": raw != clipped,
        "raw_crop_width": crop_width,
        "raw_crop_height": crop_height,
        "valid": valid,
    }


def expand_bbox(bbox: Sequence[float], margin: int, image_size: Sequence[int]) -> list[int]:
    width, height = map(int, image_size)
    x1, y1, x2, y2 = [int(value) for value in bbox]
    return [max(0, x1 - margin), max(0, y1 - margin), min(width, x2 + margin), min(height, y2 + margin)]


def bbox_area(bbox: Sequence[float]) -> float:
    return max(0.0, float(bbox[2]) - float(bbox[0])) * max(0.0, float(bbox[3]) - float(bbox[1]))


def bbox_intersection(left: Sequence[float], right: Sequence[float]) -> float:
    return max(0.0, min(left[2], right[2]) - max(left[0], right[0])) * max(
        0.0, min(left[3], right[3]) - max(left[1], right[1]))


def bbox_iou(left: Sequence[float] | None, right: Sequence[float] | None) -> float | None:
    if left is None or right is None:
        return None
    intersection = bbox_intersection(left, right)
    union = bbox_area(left) + bbox_area(right) - intersection
    return intersection / union if union > 0 else None


def maximum_unique_overlap_assignment(
    object_ids: Sequence[str], candidate_ids: Sequence[int],
    overlap_counts: Mapping[str, Mapping[int, int]],
    *, fixed_assignments: Mapping[str, int] | None = None,
) -> dict:
    """Maximize positive overlap with a deterministic one-to-one assignment."""
    objects = tuple(object_ids)
    candidates = tuple(sorted({int(value) for value in candidate_ids}))
    fixed = {str(key): int(value) for key, value in (fixed_assignments or {}).items()}
    if len(set(fixed.values())) != len(fixed):
        return {"status": "INSTANCE_MAPPING_UNRESOLVED", "reason": "duplicate_fixed_id"}
    if any(int(overlap_counts.get(obj, {}).get(instance_id, 0)) <= 0
           for obj, instance_id in fixed.items()):
        return {"status": "INSTANCE_MAPPING_UNRESOLVED", "reason": "zero_fixed_overlap"}
    remaining_objects = [obj for obj in objects if obj not in fixed]
    remaining_ids = [value for value in candidates if value not in set(fixed.values())]
    if len(remaining_ids) < len(remaining_objects):
        return {"status": "INSTANCE_MAPPING_UNRESOLVED", "reason": "insufficient_unique_ids"}

    best_score = None
    best_assignments = []
    for values in itertools.permutations(remaining_ids, len(remaining_objects)):
        assignment = dict(fixed)
        assignment.update(zip(remaining_objects, values))
        counts = [int(overlap_counts.get(obj, {}).get(assignment[obj], 0))
                  for obj in objects]
        if any(value <= 0 for value in counts):
            continue
        score = sum(counts)
        if best_score is None or score > best_score:
            best_score = score
            best_assignments = [assignment]
        elif score == best_score:
            best_assignments.append(assignment)
    if best_score is None:
        return {"status": "INSTANCE_MAPPING_UNRESOLVED", "reason": "no_positive_assignment"}
    distinct = {
        tuple((obj, assignment[obj]) for obj in objects)
        for assignment in best_assignments
    }
    if len(distinct) != 1:
        return {
            "status": "INSTANCE_MAPPING_AMBIGUOUS",
            "reason": "multiple_maximum_assignments",
            "maximum_overlap_pixels": best_score,
            "assignment_count": len(distinct),
        }
    return {
        "status": "resolved",
        "assignment": dict(best_assignments[0]),
        "maximum_overlap_pixels": int(best_score),
        "assignment_count": 1,
    }


def associate_dino_boxes(
    boxes: Sequence[Mapping], object_centroids: Mapping[str, Sequence[float]],
    *, match_xy_max_m: float, match_z_max_m: float,
) -> dict[str, dict | None]:
    """Match independently per object, retaining production bbox reuse semantics."""
    associations = {}
    for object_id, centroid in object_centroids.items():
        best = None
        for candidate in boxes:
            world = candidate.get("bbox_center_world")
            if world is None:
                continue
            xy = math.hypot(float(centroid[0]) - float(world[0]), float(centroid[1]) - float(world[1]))
            z = abs(float(centroid[2]) - float(world[2]))
            distance_3d = math.sqrt(xy*xy + z*z)
            if xy < match_xy_max_m and z < match_z_max_m:
                if best is None or distance_3d < best["association_3d_distance_m"]:
                    best = {
                        **candidate,
                        "matched_object_id": object_id,
                        "association_xy_distance_m": xy,
                        "association_z_distance_m": z,
                        "association_3d_distance_m": distance_3d,
                    }
        associations[object_id] = best
    return associations


def sha256_file(path: str | os.PathLike) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def atomic_write_bytes(path: str | os.PathLike, data: bytes) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def atomic_write_text(path: str | os.PathLike, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: str | os.PathLike, payload: object) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n")


def atomic_write_jsonl(path: str | os.PathLike, records: Iterable[Mapping]) -> None:
    lines = [json.dumps(dict(record), ensure_ascii=False, sort_keys=True) for record in records]
    atomic_write_text(path, "\n".join(lines) + ("\n" if lines else ""))


def load_jsonl(path: str | os.PathLike) -> list[dict]:
    source = Path(path)
    if not source.exists():
        return []
    records = []
    with source.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {source}:{line_number}: {exc}") from exc
    return records


def record_files_valid(record: Mapping, pairs: Sequence[tuple[str, str]]) -> bool:
    for path_key, hash_key in pairs:
        path = record.get(path_key)
        expected_hash = record.get(hash_key)
        if not path or not expected_hash or not Path(path).is_file():
            return False
        if sha256_file(path) != expected_hash:
            return False
    return True


def modal_statistics(values: Sequence[str], *, tie_separator: str = "|", entropy_base: float = 2.0) -> dict:
    if not values:
        return {
            "Modal_Output": None, "Modal_Output_Share": math.nan,
            "Unique_Output_Count": 0, "Exact_All_Repeat_Agreement": False,
            "Pairwise_Agreement_Rate": math.nan, "Output_Entropy": math.nan,
            "Denominator_Reason": "ANALYSIS_DENOMINATOR_ZERO",
        }
    counts = Counter(values)
    maximum = max(counts.values())
    modal = tie_separator.join(sorted(value for value, count in counts.items() if count == maximum))
    total_pairs = len(values) * (len(values) - 1) // 2
    agreeing_pairs = sum(count * (count - 1) // 2 for count in counts.values())
    entropy = -sum((count / len(values)) * math.log(count / len(values), entropy_base) for count in counts.values())
    return {
        "Modal_Output": modal,
        "Modal_Output_Share": maximum / len(values),
        "Unique_Output_Count": len(counts),
        "Exact_All_Repeat_Agreement": len(counts) == 1,
        "Pairwise_Agreement_Rate": agreeing_pairs / total_pairs if total_pairs else math.nan,
        "Output_Entropy": entropy,
        "Denominator_Reason": None if total_pairs else "INSUFFICIENT_PAIR_COUNT",
    }
