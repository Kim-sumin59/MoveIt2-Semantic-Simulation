#!/usr/bin/env python3
"""Capture the 25 static Q4 scenes in Isaac Sim without loading VLM models."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib
import io
import json
import math
import os
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from q4_common import (
    CONDITION_IDS,
    OBJECT_IDS,
    atomic_write_bytes,
    atomic_write_json,
    atomic_write_jsonl,
    bbox_area,
    bbox_intersection,
    build_scene_plan,
    camera_condition_state,
    design_counts,
    dump_yaml_atomic,
    fixed_crop_bounds,
    initial_spawn_offset_m,
    initial_spawn_position_m,
    load_config,
    load_jsonl,
    layout_object_position,
    maximum_unique_overlap_assignment,
    object_to_slot,
    quaternion_wxyz_to_matrix,
    print_design,
    record_files_valid,
    resolve_runtime_slots,
    resolved_slot_center,
    sha256_file,
    sha256_json,
    utc_now_iso,
    world_to_pixel,
)


SCRIPT_DIR = Path(__file__).resolve().parent
_ISAAC_SIM_ROOT_VALUE = os.environ.get(
    "MOVEIT2_SEMANTIC_CONTRACT_ISAAC_SIM_ROOT",
    os.environ.get("ISAACSIM_PATH", os.environ.get("ISAAC_SIM_ROOT", "")),
).strip()
ISAAC_SIM_PATH = (
    Path(_ISAAC_SIM_ROOT_VALUE).expanduser().resolve()
    if _ISAAC_SIM_ROOT_VALUE else None
)
OBJECT_SEMANTIC_PREFIX = "q4_object_"
MAX_CAPTURE_SCENES = 25
MAX_ANNOTATOR_READINESS_RENDER_FRAMES = 60
CAMERA_POSITION_TOLERANCE_M = 1e-4
CAMERA_ORIENTATION_TOLERANCE_DEG = 0.1
CAMERA_LOOK_DIRECTION_TOLERANCE_DEG = 0.1
SLOT_PREPHYSICS_XY_TOLERANCE_M = 1e-6
SLOT_POSTWRITE_XY_TOLERANCE_M = 1e-5
SLOT_POSTWRITE_ORIENTATION_TOLERANCE_DEG = 1e-4
SLOT_FIRST_STEP_REVERSION_DISTANCE_M = 1e-3
PLATE_MASK_MAX_AXIS_ASPECT_RATIO = 2.0
PLATE_MASK_MAX_PCA_ELONGATION_RATIO = 2.0
FRESHNESS_METADATA_KEYS = {
    "frame", "framenumber", "renderproductframe", "timestamp",
    "referencetime", "sequencenumber", "fabricframe", "simulationtime",
}


class AnnotatorDataNotReady(RuntimeError):
    """Raised when bounded render updates do not produce all Q4 payloads."""

    def __init__(self, readiness: dict, summaries: dict, additional_frames: int):
        super().__init__(
            "ANNOTATOR_DATA_NOT_READY:"
            f"additional_readiness_frames={additional_frames}:"
            f"readiness={readiness}"
        )
        self.readiness = readiness
        self.summaries = summaries
        self.additional_frames = additional_frames


class InstanceMappingNotReady(RuntimeError):
    """Raised after bounded frames when exact target mapping remains unresolved."""

    def __init__(self, result: dict, payloads: dict, summaries: dict,
                 additional_frames: int):
        super().__init__(
            "INSTANCE_MAPPING_NOT_READY:"
            f"additional_readiness_frames={additional_frames}:"
            f"mapping_status={result.get('status')}:"
            f"reason={result.get('reason')}"
        )
        self.result = result
        self.payloads = payloads
        self.summaries = summaries
        self.additional_frames = additional_frames


def _save_png_atomic(path: Path, array: np.ndarray) -> None:
    image = Image.fromarray(array.astype(np.uint8), mode="RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    atomic_write_bytes(path, buffer.getvalue())


def _save_npy_atomic(path: Path, array: np.ndarray) -> None:
    buffer = io.BytesIO()
    np.save(buffer, array)
    atomic_write_bytes(path, buffer.getvalue())


def _as_numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _camera_view_tensors(camera, eye, target, torch_module):
    """Build the exact batched tensors required by Camera.set_world_poses_from_view."""
    eyes = torch_module.as_tensor(
        [list(map(float, eye))], dtype=torch_module.float32, device=camera.device)
    targets = torch_module.as_tensor(
        [list(map(float, target))], dtype=torch_module.float32, device=camera.device)
    if tuple(eyes.shape) != (1, 3) or tuple(targets.shape) != (1, 3):
        raise ValueError(
            f"camera view tensors must have shape (1, 3), got {eyes.shape} and {targets.shape}")
    return eyes, targets


def _quaternion_angle_deg(left, right) -> float:
    left_array = np.asarray(left, dtype=float)
    right_array = np.asarray(right, dtype=float)
    left_array /= np.linalg.norm(left_array)
    right_array /= np.linalg.norm(right_array)
    return float(np.degrees(2.0 * np.arccos(np.clip(
        abs(float(np.dot(left_array, right_array))), 0.0, 1.0))))


def _stabilization_step_count(duration_sec: float, physics_dt_sec: float) -> int:
    if duration_sec <= 0.0:
        raise ValueError("stabilization duration_sec must be positive")
    if physics_dt_sec <= 0.0:
        raise ValueError("physics_dt_sec must be positive")
    return int(math.ceil(float(duration_sec) / float(physics_dt_sec)))


def _stabilization_checkpoint_steps(step_count: int, physics_dt_sec: float) -> dict:
    if step_count <= 0 or physics_dt_sec <= 0.0:
        raise ValueError("stabilization checkpoint inputs must be positive")
    return {
        "S1": min(step_count, int(math.ceil(1.0 / physics_dt_sec))),
        "S2": min(step_count, int(math.ceil(2.0 / physics_dt_sec))),
        "S3": step_count,
    }


def _scheduled_stabilization_sequences(scene_plan: list[dict]) -> int:
    return len({int(item["layout_id"]) for item in scene_plan})


def _configure_physx_update_to_usd(sim) -> dict:
    try:
        physics_context = sim.get_physics_context()
        before = tuple(
            physics_context.get_physx_update_transformations_settings())
        physics_context.set_physx_update_transformations_settings(
            update_to_usd=True)
        after = tuple(
            physics_context.get_physx_update_transformations_settings())
        if len(before) < 3 or len(after) < 3 or not bool(after[0]):
            raise RuntimeError(
                f"unexpected PhysX transformation settings before={before} after={after}")
    except Exception as exc:
        raise RuntimeError(
            f"PHYSX_UPDATE_TO_USD_CONFIGURATION_FAILED:{type(exc).__name__}:{exc}"
        ) from exc
    return {
        "physx_update_to_usd_before": bool(before[0]),
        "physx_update_to_usd_after": bool(after[0]),
        "physx_update_velocities_to_usd": bool(after[1]),
        "physx_output_velocities_local_space": bool(after[2]),
    }


def _read_rigid_root_state(rigid) -> dict:
    state = _as_numpy(rigid.data.root_state_w[0]).astype(float)
    if state.shape[0] < 13:
        raise RuntimeError(f"RIGID_ROOT_STATE_UNAVAILABLE:shape={state.shape}")
    return {
        "position_xyz": state[:3].tolist(),
        "orientation_wxyz": state[3:7].tolist(),
        "linear_velocity_xyz": state[7:10].tolist(),
        "angular_velocity_xyz": state[10:13].tolist(),
    }


def _read_raw_physx_state(rigid) -> dict:
    """Read the public PhysX tensor view without consulting IsaacLab caches."""
    try:
        view = rigid.root_physx_view
        transforms = view.get_transforms()
        transform_array = _as_numpy(transforms).astype(float)
    except Exception as exc:
        if "invalid" in str(exc).lower() and "view" in str(exc).lower():
            raise RuntimeError(
                f"PHYSICS_BOOTSTRAP_VIEW_INVALIDATED:{type(exc).__name__}:{exc}"
            ) from exc
        raise RuntimeError(
            f"RAW_PHYSX_TRANSFORM_UNAVAILABLE:{type(exc).__name__}:{exc}"
        ) from exc
    try:
        velocities = view.get_velocities()
        velocity_array = _as_numpy(velocities).astype(float)
    except Exception as exc:
        if "invalid" in str(exc).lower() and "view" in str(exc).lower():
            raise RuntimeError(
                f"PHYSICS_BOOTSTRAP_VIEW_INVALIDATED:{type(exc).__name__}:{exc}"
            ) from exc
        raise RuntimeError(
            f"RAW_PHYSX_VELOCITY_UNAVAILABLE:{type(exc).__name__}:{exc}"
        ) from exc
    if (transform_array.ndim != 2 or transform_array.shape[1] != 7
            or transform_array.shape[0] < 1):
        raise RuntimeError(
            f"RAW_PHYSX_TRANSFORM_UNAVAILABLE:shape={transform_array.shape}")
    if (velocity_array.ndim != 2 or velocity_array.shape[1] != 6
            or velocity_array.shape[0] < 1):
        raise RuntimeError(
            f"RAW_PHYSX_VELOCITY_UNAVAILABLE:shape={velocity_array.shape}")
    if not np.isfinite(transform_array[0]).all() or not np.isfinite(
            velocity_array[0]).all():
        raise RuntimeError("PHYSICS_BOOTSTRAP_NONFINITE_STATE")
    xyzw = transform_array[0, 3:7]
    quaternion_norm = float(np.linalg.norm(xyzw))
    if not math.isfinite(quaternion_norm) or quaternion_norm == 0.0:
        raise RuntimeError(
            f"PHYSICS_BOOTSTRAP_NONFINITE_STATE:quaternion_norm={quaternion_norm}")
    return {
        "source": "RigidObject.root_physx_view.get_transforms",
        "transform_type": (
            f"{type(transforms).__module__}.{type(transforms).__name__}"),
        "transform_shape": list(transform_array.shape),
        "transform_device": str(getattr(transforms, "device", "unknown")),
        "view_count": int(view.count),
        "view_prim_paths": list(map(str, view.prim_paths)),
        "view_index": 0,
        "position_xyz": transform_array[0, :3].tolist(),
        "orientation_xyzw": xyzw.tolist(),
        "orientation_wxyz": [
            float(xyzw[3]), float(xyzw[0]),
            float(xyzw[1]), float(xyzw[2]),
        ],
        "quaternion_order": "xyzw",
        "quaternion_norm": quaternion_norm,
        "linear_velocity_xyz": velocity_array[0, :3].tolist(),
        "angular_velocity_xyz": velocity_array[0, 3:6].tolist(),
        "velocity_type": (
            f"{type(velocities).__module__}.{type(velocities).__name__}"),
        "velocity_shape": list(velocity_array.shape),
        "velocity_device": str(getattr(velocities, "device", "unknown")),
        "transform_valid": True,
        "velocity_valid": True,
        "finite_pose_pass": True,
        "finite_velocity_pass": True,
    }


def _read_usd_world_pose(stage, prim_path: str, *, Usd, UsdGeom, Gf) -> dict:
    try:
        prim = stage.GetPrimAtPath(prim_path)
        if not prim or not prim.IsValid():
            raise RuntimeError(f"invalid prim: {prim_path}")
        matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
            Usd.TimeCode.Default())
        transform = Gf.Transform(matrix)
        translation = transform.GetTranslation()
        quaternion = transform.GetRotation().GetQuat()
        imaginary = quaternion.GetImaginary()
        return {
            "available": True,
            "prim_path": prim_path,
            "position_xyz": [float(value) for value in translation],
            "orientation_wxyz": [
                float(quaternion.GetReal()),
                float(imaginary[0]), float(imaginary[1]), float(imaginary[2]),
            ],
            "quaternion_order": "wxyz",
            "error": None,
        }
    except Exception as exc:
        return {
            "available": False,
            "prim_path": prim_path,
            "position_xyz": None,
            "orientation_wxyz": None,
            "quaternion_order": "wxyz",
            "error": f"{type(exc).__name__}:{exc}",
        }


def _bootstrap_phase_records(
        *, phase: str, scene, object_configs: dict, production_poses: dict,
        previous_raw: dict | None, stage, Usd, UsdGeom, Gf,
) -> tuple[list[dict], dict]:
    records = []
    current_raw = {}
    for object_id in OBJECT_IDS:
        rigid = scene.rigid_objects[object_configs[object_id]["scene_key"]]
        asset = _read_rigid_root_state(rigid)
        raw = _read_raw_physx_state(rigid)
        current_raw[object_id] = raw
        rigid_prim_path = raw["view_prim_paths"][0]
        usd = _read_usd_world_pose(
            stage, rigid_prim_path, Usd=Usd, UsdGeom=UsdGeom, Gf=Gf)
        previous = previous_raw.get(object_id) if previous_raw else None
        step_position_delta = (
            _xy_error_m(raw["position_xyz"], previous["position_xyz"])
            if previous is not None else None)
        step_position_delta_xyz = (
            float(np.linalg.norm(
                np.asarray(raw["position_xyz"], dtype=float)
                - np.asarray(previous["position_xyz"], dtype=float)))
            if previous is not None else None)
        step_orientation_delta = (
            _quaternion_angle_deg(
                raw["orientation_wxyz"], previous["orientation_wxyz"])
            if previous is not None else None)
        production = production_poses[object_id]
        asset_position_delta = float(np.linalg.norm(
            np.asarray(raw["position_xyz"], dtype=float)
            - np.asarray(asset["position_xyz"], dtype=float)))
        usd_position_delta = (
            float(np.linalg.norm(
                np.asarray(raw["position_xyz"], dtype=float)
                - np.asarray(usd["position_xyz"], dtype=float)))
            if usd["position_xyz"] is not None else None)
        record = {
            "phase": phase,
            "object_id": object_id,
            "asset_cache_state": asset,
            "raw_physx_state": raw,
            "usd_world_pose": usd,
            "production_pose": copy.deepcopy(production),
            "raw_physx_vs_production_position_delta_m": float(np.linalg.norm(
                np.asarray(raw["position_xyz"], dtype=float)
                - np.asarray(production["position"], dtype=float))),
            "raw_physx_vs_production_orientation_delta_deg": (
                _quaternion_angle_deg(
                    raw["orientation_wxyz"], production["orientation"])),
            "raw_physx_step_delta_xy_m": step_position_delta,
            "raw_physx_step_delta_position_m": step_position_delta_xyz,
            "raw_physx_step_delta_orientation_deg": step_orientation_delta,
            "raw_physx_vs_asset_position_delta_m": asset_position_delta,
            "raw_physx_vs_usd_position_delta_m": usd_position_delta,
            "raw_transform_valid": raw["transform_valid"],
            "raw_velocity_valid": raw["velocity_valid"],
            "finite_pose_pass": raw["finite_pose_pass"],
            "finite_velocity_pass": raw["finite_velocity_pass"],
            "step_delta_diagnostic_only": True,
        }
        records.append(record)
        print(
            "[Q4 Bootstrap Trace] "
            f"phase={phase} object={object_id} "
            f"asset_xy={asset['position_xyz'][:2]} "
            f"raw_physx_xy={raw['position_xyz'][:2]} "
            f"usd_xy={usd['position_xyz'][:2] if usd['position_xyz'] else None} "
            f"delta_from_previous={step_position_delta_xyz}",
            flush=True,
        )
    return records, current_raw


def _write_bootstrap_trace_artifacts(
        run_dir: Path, records: list[dict], summary: dict) -> None:
    json_path = run_dir / "logs" / "physics_bootstrap_trace.json"
    csv_path = run_dir / "logs" / "physics_bootstrap_trace.csv"
    atomic_write_json(json_path, {"summary": summary, "records": records})
    fields = [
        "phase", "object_id", "raw_physx_position_xyz",
        "raw_physx_orientation_xyzw", "raw_linear_velocity_xyz",
        "raw_angular_velocity_xyz", "asset_cache_position_xyz",
        "usd_position_xyz", "production_position_xyz",
        "raw_physx_step_delta_position_m",
        "raw_physx_step_delta_orientation_deg",
        "raw_physx_vs_asset_position_delta_m",
        "raw_physx_vs_usd_position_delta_m", "raw_transform_valid",
        "raw_velocity_valid", "finite_pose_pass", "finite_velocity_pass",
        "step_delta_diagnostic_only",
        "raw_physx_transform_type", "raw_physx_transform_shape",
        "raw_physx_transform_device", "raw_physx_velocity_type",
        "raw_physx_velocity_shape", "raw_physx_velocity_device",
        "raw_physx_prim_path",
    ]
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for record in records:
        raw = record["raw_physx_state"]
        usd = record["usd_world_pose"]
        writer.writerow({
            "phase": record["phase"],
            "object_id": record["object_id"],
            "raw_physx_position_xyz": json.dumps(raw["position_xyz"]),
            "raw_physx_orientation_xyzw": json.dumps(raw["orientation_xyzw"]),
            "raw_linear_velocity_xyz": json.dumps(raw["linear_velocity_xyz"]),
            "raw_angular_velocity_xyz": json.dumps(raw["angular_velocity_xyz"]),
            "asset_cache_position_xyz": json.dumps(
                record["asset_cache_state"]["position_xyz"]),
            "usd_position_xyz": json.dumps(usd["position_xyz"]),
            "production_position_xyz": json.dumps(
                record["production_pose"]["position"]),
            "raw_physx_step_delta_position_m": record[
                "raw_physx_step_delta_position_m"],
            "raw_physx_step_delta_orientation_deg": record[
                "raw_physx_step_delta_orientation_deg"],
            "raw_physx_vs_asset_position_delta_m": record[
                "raw_physx_vs_asset_position_delta_m"],
            "raw_physx_vs_usd_position_delta_m": record[
                "raw_physx_vs_usd_position_delta_m"],
            "raw_transform_valid": record["raw_transform_valid"],
            "raw_velocity_valid": record["raw_velocity_valid"],
            "finite_pose_pass": record["finite_pose_pass"],
            "finite_velocity_pass": record["finite_velocity_pass"],
            "step_delta_diagnostic_only": True,
            "raw_physx_transform_type": raw["transform_type"],
            "raw_physx_transform_shape": json.dumps(raw["transform_shape"]),
            "raw_physx_transform_device": raw["transform_device"],
            "raw_physx_velocity_type": raw["velocity_type"],
            "raw_physx_velocity_shape": json.dumps(raw["velocity_shape"]),
            "raw_physx_velocity_device": raw["velocity_device"],
            "raw_physx_prim_path": raw["view_prim_paths"][0],
        })
    atomic_write_bytes(csv_path, stream.getvalue().encode("utf-8"))


def _run_startup_physics_bootstrap(
        *, sim, scene, object_configs: dict, production_poses: dict,
        settings: dict, physics_dt_sec: float, run_dir: Path,
        stage, Usd, UsdGeom, Gf) -> dict:
    discarded_steps = int(settings["discarded_steps"])
    records = []
    summary = {
        "startup_physics_bootstrap_enabled": bool(settings["enabled"]),
        "bootstrap_mode": settings["mode"],
        "bootstrap_discarded_steps_requested": discarded_steps,
        "bootstrap_discarded_steps_completed": 0,
        "bootstrap_completed": False,
        "bootstrap_outputs_discarded": bool(settings["discard_outputs"]),
        "bootstrap_raw_physx_required": bool(
            settings["require_raw_physx_view"]),
        "bootstrap_pose_finite_pass": False,
        "bootstrap_velocity_finite_pass": False,
        "bootstrap_completed_before_first_layout_write": False,
        "bootstrap_stability_required": False,
        "bootstrap_step_delta_diagnostic_only": True,
        "bootstrap_raw_physx_source": (
            "RigidObject.root_physx_view.get_transforms"),
        "bootstrap_raw_velocity_source": (
            "RigidObject.root_physx_view.get_velocities"),
        "bootstrap_max_steps": None,
        "bootstrap_stable_consecutive_steps": None,
        "bootstrap_position_tolerance_m": None,
        "bootstrap_orientation_tolerance_deg": None,
        "bootstrap_failure_code": None,
    }
    try:
        phase_records, previous_raw = _bootstrap_phase_records(
            phase="B0", scene=scene, object_configs=object_configs,
            production_poses=production_poses, previous_raw=None,
            stage=stage, Usd=Usd, UsdGeom=UsdGeom, Gf=Gf)
        records.extend(phase_records)
        for step_index in range(1, discarded_steps + 1):
            sim.step(render=True)
            scene.update(physics_dt_sec)
            phase_records, current_raw = _bootstrap_phase_records(
                phase=f"B{step_index}", scene=scene,
                object_configs=object_configs,
                production_poses=production_poses,
                previous_raw=previous_raw, stage=stage,
                Usd=Usd, UsdGeom=UsdGeom, Gf=Gf)
            records.extend(phase_records)
            previous_raw = current_raw
            summary["bootstrap_discarded_steps_completed"] = step_index
        summary["bootstrap_pose_finite_pass"] = all(
            record["finite_pose_pass"] for record in records)
        summary["bootstrap_velocity_finite_pass"] = all(
            record["finite_velocity_pass"] for record in records)
        summary["bootstrap_completed"] = True
        summary["bootstrap_completed_before_first_layout_write"] = True
    except RuntimeError as exc:
        known_codes = (
            "RAW_PHYSX_TRANSFORM_UNAVAILABLE",
            "RAW_PHYSX_VELOCITY_UNAVAILABLE",
            "PHYSICS_BOOTSTRAP_NONFINITE_STATE",
            "PHYSICS_BOOTSTRAP_VIEW_INVALIDATED",
        )
        summary["bootstrap_failure_code"] = next(
            (code for code in known_codes if code in str(exc)),
            f"{type(exc).__name__}:{exc}")
        _write_bootstrap_trace_artifacts(run_dir, records, summary)
        raise
    _write_bootstrap_trace_artifacts(run_dir, records, summary)
    print(
        "[Q4 Physics Bootstrap] COMPLETE\n"
        "mode=fixed_discarded_steps\n"
        f"discarded_steps={summary['bootstrap_discarded_steps_completed']}\n"
        "outputs_discarded=true\n"
        "raw_physx_valid=true\n"
        "finite_pose_velocity=true",
        flush=True,
    )
    return summary


def _state_diagnostic(state: dict, requested_position, s0_state: dict) -> dict:
    position = np.asarray(state["position_xyz"], dtype=float)
    requested = np.asarray(requested_position, dtype=float)
    s0_position = np.asarray(s0_state["position_xyz"], dtype=float)
    return {
        **copy.deepcopy(state),
        "requested_position_distance_m": float(np.linalg.norm(position - requested)),
        "s0_position_displacement_m": float(np.linalg.norm(position - s0_position)),
        "s0_orientation_change_deg": _quaternion_angle_deg(
            state["orientation_wxyz"], s0_state["orientation_wxyz"]),
    }


def _write_rigid_pose_and_zero_velocity(
        rigid, position, orientation, torch_module, *, capture_trace=False) -> dict | None:
    asset_before = _read_rigid_root_state(rigid) if capture_trace else None
    raw_before = _read_raw_physx_state(rigid) if capture_trace else None
    pose = torch_module.tensor(
        [list(map(float, position)) + list(map(float, orientation))],
        dtype=torch_module.float32,
        device=rigid.device,
    )
    velocity = torch_module.zeros(
        (1, 6), dtype=torch_module.float32, device=rigid.device)
    if tuple(pose.shape) != (1, 7) or tuple(velocity.shape) != (1, 6):
        raise RuntimeError(
            f"INVALID_RIGID_STATE_TENSOR_SHAPE:pose={pose.shape}:velocity={velocity.shape}")
    rigid.write_root_pose_to_sim(pose)
    rigid.write_root_velocity_to_sim(velocity)
    if not capture_trace:
        return None
    asset_after = _read_rigid_root_state(rigid)
    raw_after = _read_raw_physx_state(rigid)
    return {
        "pose_tensor_xyz_before_write": _as_numpy(pose[0, :3]).astype(float).tolist(),
        "pose_tensor_quaternion_wxyz": _as_numpy(pose[0, 3:7]).astype(float).tolist(),
        "asset_cache_xyz_immediately_before_write": asset_before["position_xyz"],
        "asset_cache_xyz_immediately_after_write": asset_after["position_xyz"],
        "raw_physx_xyz_immediately_before_write": raw_before["position_xyz"],
        "raw_physx_orientation_wxyz_immediately_before_write": raw_before[
            "orientation_wxyz"],
        "raw_physx_xyz_immediately_after_write": raw_after["position_xyz"],
        "raw_physx_orientation_wxyz_immediately_after_write": raw_after[
            "orientation_wxyz"],
        "raw_physx_linear_velocity_immediately_after_write": raw_after[
            "linear_velocity_xyz"],
        "raw_physx_angular_velocity_immediately_after_write": raw_after[
            "angular_velocity_xyz"],
        "raw_physx_linear_speed_immediately_after_write": float(
            np.linalg.norm(raw_after["linear_velocity_xyz"])),
        "raw_physx_angular_speed_immediately_after_write": float(
            np.linalg.norm(raw_after["angular_velocity_xyz"])),
        "raw_physx_transform_type": raw_after["transform_type"],
        "raw_physx_transform_shape": raw_after["transform_shape"],
        "raw_physx_transform_device": raw_after["transform_device"],
        "raw_physx_prim_path": raw_after["view_prim_paths"][0],
    }


def _advance_stabilization(
        sim, scene, *, layout_id: int, physics_dt_sec: float,
        step_count: int, checkpoint_callback, first_step_callback=None) -> None:
    checkpoint_steps = _stabilization_checkpoint_steps(
        step_count, physics_dt_sec)
    steps_to_labels = {}
    for label, step in checkpoint_steps.items():
        steps_to_labels.setdefault(step, []).append(label)
    for step_index in range(1, step_count + 1):
        sim.step(render=True)
        scene.update(physics_dt_sec)
        if step_index == 1 and first_step_callback is not None:
            first_step_callback()
        if step_index in steps_to_labels:
            for label in steps_to_labels[step_index]:
                checkpoint_callback(label)
            print(
                f"[Q4 Stabilization] PROGRESS layout={layout_id} "
                f"step={step_index}/{step_count}",
                flush=True,
            )


def _sim_time(sim, fallback: float) -> float:
    value = getattr(sim, "current_time", fallback)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(fallback)


def _summary(values: dict[str, float], unit_key: str) -> dict:
    numeric = [float(value) for value in values.values()]
    return {
        "by_object": {key: float(value) for key, value in values.items()},
        f"maximum_{unit_key}": max(numeric) if numeric else None,
        f"mean_{unit_key}": float(np.mean(numeric)) if numeric else None,
    }


def _camera_pose_validation(
        requested_eye, requested_target, actual_position, actual_world_orientation,
        *, requested_world_orientation=None,
        position_tolerance_m: float = CAMERA_POSITION_TOLERANCE_M,
        orientation_tolerance_deg: float = CAMERA_ORIENTATION_TOLERANCE_DEG,
        look_direction_tolerance_deg: float = CAMERA_LOOK_DIRECTION_TOLERANCE_DEG,
) -> dict:
    requested_eye_array = np.asarray(requested_eye, dtype=float)
    actual_position_array = np.asarray(actual_position, dtype=float)
    target_array = np.asarray(requested_target, dtype=float)
    position_error = float(np.linalg.norm(actual_position_array - requested_eye_array))
    requested_direction = target_array - actual_position_array
    requested_direction /= np.linalg.norm(requested_direction)
    rotation = np.asarray(
        quaternion_wxyz_to_matrix(actual_world_orientation), dtype=float)
    actual_forward = rotation[:, 0]
    actual_forward /= np.linalg.norm(actual_forward)
    look_direction_error = float(np.degrees(np.arccos(np.clip(
        float(np.dot(actual_forward, requested_direction)), -1.0, 1.0))))
    orientation_error = (
        _quaternion_angle_deg(requested_world_orientation, actual_world_orientation)
        if requested_world_orientation is not None else None)
    orientation_or_look_pass = (
        orientation_error <= orientation_tolerance_deg
        if orientation_error is not None
        else look_direction_error <= look_direction_tolerance_deg)
    return {
        "requested_eye": requested_eye_array.tolist(),
        "requested_target": target_array.tolist(),
        "actual_world_position": actual_position_array.tolist(),
        "actual_world_orientation": list(map(float, actual_world_orientation)),
        "position_error_m": position_error,
        "orientation_error_deg": orientation_error,
        "look_direction_error_deg": look_direction_error,
        "position_tolerance_m": float(position_tolerance_m),
        "orientation_tolerance_deg": float(orientation_tolerance_deg),
        "look_direction_tolerance_deg": float(look_direction_tolerance_deg),
        "valid": bool(
            position_error <= position_tolerance_m and orientation_or_look_pass),
    }


def _configure_camera(camera, condition: str, condition_state: dict,
                      baseline_orientation_world, torch_module) -> None:
    if condition in ("baseline", "low_illumination"):
        camera.set_world_poses(
            np.asarray([condition_state["position"]], dtype=np.float32),
            np.asarray([baseline_orientation_world], dtype=np.float32),
            convention="world")
        return
    eyes, targets = _camera_view_tensors(
        camera, condition_state["position"], condition_state["look_at"],
        torch_module)
    camera.set_world_poses_from_view(eyes, targets)


def _array_signature(value) -> str | None:
    if value is None:
        return None
    array = np.ascontiguousarray(_as_numpy(value))
    dtype_description = array.dtype.descr if array.dtype.names else str(array.dtype)
    digest = hashlib.sha256()
    digest.update(json.dumps({
        "shape": list(array.shape), "dtype": dtype_description,
    }, sort_keys=True).encode("utf-8"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def _extract_freshness_metadata(payload) -> list[dict]:
    records = []

    def visit(value, path="$"):
        if not isinstance(value, dict):
            return
        for key, nested in value.items():
            key_text = str(key)
            normalized = "".join(character for character in key_text.lower()
                                 if character.isalnum())
            nested_path = f"{path}.{key_text}"
            if normalized in FRESHNESS_METADATA_KEYS:
                records.append({
                    "path": nested_path,
                    "key": key_text,
                    "value": _json_safe(nested),
                })
            visit(nested, nested_path)

    visit(payload)
    return records


def _scene_geometry_signature(layout_id: int, objects: list[dict],
                              camera_position, camera_orientation) -> str:
    def rounded(values):
        return [round(float(value), 6) for value in values]

    return sha256_json({
        "layout_id": int(layout_id),
        "objects": {
            item["scene_object_id"]: {
                "position": rounded(item.get(
                    "stabilized_position", item["world_position"])),
                "orientation": rounded(item.get(
                    "stabilized_orientation", item["world_orientation"])),
            }
            for item in sorted(objects, key=lambda entry: entry["scene_object_id"])
        },
        "camera": {
            "position": rounded(camera_position),
            "orientation": rounded(camera_orientation),
        },
    })


def _payload_freshness_record(payloads: dict, bboxes: dict,
                              instance_mapping: dict) -> dict:
    depth_payload = payloads.get("depth")
    depth_data = depth_payload.get("data") if isinstance(depth_payload, dict) else depth_payload
    instance_payload = payloads.get("instance")
    instance_data = (
        instance_payload.get("data") if isinstance(instance_payload, dict)
        else instance_payload)
    bbox_coordinates = {
        object_id: item.get("gt_bbox_xyxy")
        for object_id, item in sorted(bboxes.items())
    }
    visible_fraction = {
        object_id: observation.get("bbox_instance_coverage")
        for object_id, observation in sorted(
            instance_mapping.get("objects", {}).items())
    }
    geometry_components = {
        "depth_sha256": _array_signature(depth_data),
        "instance_sha256": _array_signature(instance_data),
        "bbox_coordinates": bbox_coordinates,
        "visible_fraction": visible_fraction,
    }
    return {
        "rgb_sha256": _array_signature(payloads.get("rgb")),
        **geometry_components,
        "payload_geometry_signature": sha256_json(geometry_components),
        "metadata": {
            name: _extract_freshness_metadata(payload)
            for name, payload in sorted(payloads.items())
        },
    }


def _freshness_values(metadata: dict) -> dict:
    return {
        f"{annotator}:{item['path']}": item.get("value")
        for annotator, items in metadata.items()
        for item in items
    }


def _compare_scene_freshness(previous: dict | None, current: dict) -> dict:
    if previous is None:
        return {
            "status": "FIRST_SCENE", "errors": [],
            "geometry_changed": None, "lighting_only": False,
            "payload_geometry_changed": None, "rgb_changed": None,
            "metadata_comparisons": [],
        }
    geometry_changed = (
        previous["scene_geometry_signature"] != current["scene_geometry_signature"])
    payload_geometry_changed = (
        previous["payload"]["payload_geometry_signature"]
        != current["payload"]["payload_geometry_signature"])
    rgb_changed = previous["payload"]["rgb_sha256"] != current["payload"]["rgb_sha256"]
    lighting_only = (
        not geometry_changed
        and float(previous["light_scale"]) != float(current["light_scale"]))
    errors = []
    if geometry_changed and not payload_geometry_changed:
        errors.append("ANNOTATOR_PAYLOAD_STALE_ACROSS_SCENES")
    if lighting_only and not rgb_changed:
        errors.append("LIGHTING_RGB_NOT_CHANGED")

    previous_metadata = _freshness_values(previous["payload"]["metadata"])
    current_metadata = _freshness_values(current["payload"]["metadata"])
    metadata_comparisons = []
    for key in sorted(previous_metadata.keys() & current_metadata.keys()):
        before, after = previous_metadata[key], current_metadata[key]
        try:
            advanced = bool(after > before)
        except TypeError:
            advanced = before != after
        metadata_comparisons.append({
            "key": key, "previous": before, "current": after,
            "advanced": advanced,
        })
        if not advanced:
            errors.append(f"ANNOTATOR_FRESHNESS_METADATA_NOT_ADVANCED:{key}")
    return {
        "status": "FAIL" if errors else "PASS",
        "errors": errors,
        "geometry_changed": geometry_changed,
        "lighting_only": lighting_only,
        "payload_geometry_changed": payload_geometry_changed,
        "rgb_changed": rgb_changed,
        "metadata_comparisons": metadata_comparisons,
    }


def _create_annotator_bundle(rep_module, camera_prim_path: str,
                             resolution: tuple[int, int]):
    render_product = rep_module.create.render_product(camera_prim_path, resolution)
    annotators = {
        "rgb": rep_module.AnnotatorRegistry.get_annotator("rgb"),
        "depth": rep_module.AnnotatorRegistry.get_annotator("distance_to_image_plane"),
        "instance": rep_module.AnnotatorRegistry.get_annotator(
            "instance_segmentation_fast", init_params={"colorize": False}),
        "bbox": rep_module.AnnotatorRegistry.get_annotator(
            "bounding_box_2d_tight_fast", init_params={"semanticTypes": ["class"]}),
    }
    for annotator in annotators.values():
        annotator.attach([render_product])
    return render_product, annotators


def _detach_annotator_bundle(annotators: dict, render_product) -> None:
    for annotator in annotators.values():
        # Replicator 1.12 requires a list to retain HydraTexture objects.
        annotator.detach(render_product)


def _reattach_annotator_bundle(annotators: dict, render_product) -> None:
    for annotator in annotators.values():
        annotator.attach([render_product])


def _recreate_annotator_bundle(rep_module, annotators: dict, render_product,
                               camera_prim_path: str, resolution: tuple[int, int]):
    _detach_annotator_bundle(annotators, render_product)
    render_product.destroy()
    return _create_annotator_bundle(rep_module, camera_prim_path, resolution)


def _payload_summary(payload) -> dict:
    data = payload.get("data") if isinstance(payload, dict) else payload
    summary = {
        "payload_type": type(payload).__name__,
        "data_type": type(data).__name__,
        "shape": None,
        "dtype": None,
        "size": None,
    }
    if isinstance(data, np.ndarray):
        summary.update({
            "shape": list(data.shape),
            "dtype": str(data.dtype),
            "size": int(data.size),
        })
    if isinstance(payload, dict):
        info = payload.get("info")
        summary["info_keys"] = sorted(map(str, info)) if isinstance(info, dict) else []
        labels = info.get("idToLabels", {}) if isinstance(info, dict) else {}
        summary["label_mapping_count"] = len(labels) if isinstance(labels, dict) else 0
    return summary


def _json_safe(value, *, path: str = "$", key_records: list | None = None):
    """Convert arbitrary Replicator metadata without silently dropping values."""
    records = key_records if key_records is not None else []
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return [_json_safe(item, path=f"{path}[]", key_records=records)
                for item in value.tolist()]
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8")
        except UnicodeDecodeError:
            return {"type": "bytes", "repr": repr(value)}
    if isinstance(value, dict):
        converted = {}
        for key, nested in value.items():
            key_text = str(key)
            records.append({
                "path": path,
                "string_key": key_text,
                "original_type": type(key).__name__,
                "original_repr": repr(key),
            })
            if key_text in converted:
                key_text = f"{type(key).__name__}:{repr(key)}"
            converted[key_text] = _json_safe(
                nested, path=f"{path}.{key_text}", key_records=records)
        return converted
    if isinstance(value, (list, tuple)):
        return [_json_safe(item, path=f"{path}[{index}]", key_records=records)
                for index, item in enumerate(value)]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return {"type": type(value).__name__, "repr": repr(value)}


def _structured_rows(data) -> list[dict]:
    if not isinstance(data, np.ndarray):
        return []
    if not data.dtype.names:
        return [{"value": _json_safe(value)} for value in data.tolist()]
    return [
        {name: _json_safe(record[name]) for name in data.dtype.names}
        for record in data
    ]


def _metadata_artifact(payload: dict, *, include_data_rows: bool) -> dict:
    key_records = []
    info = payload.get("info", {}) if isinstance(payload, dict) else {}
    data = payload.get("data") if isinstance(payload, dict) else None
    artifact = {
        "payload_type": type(payload).__name__,
        "payload_keys": sorted(map(str, payload)) if isinstance(payload, dict) else [],
        "info": _json_safe(info, path="$.info", key_records=key_records),
        "dict_key_records": key_records,
        "data_summary": _payload_summary(payload),
    }
    if isinstance(data, np.ndarray):
        artifact["unique_ids"] = (
            [int(value) for value in np.unique(data).tolist()]
            if np.issubdtype(data.dtype, np.integer) and not data.dtype.names else None)
        if include_data_rows:
            artifact["data_rows"] = _structured_rows(data)
    return artifact


def _save_metadata_artifacts(
        instance_info_path: Path, bbox_info_path: Path, payloads: dict) -> dict:
    instance_artifact = _metadata_artifact(
        payloads.get("instance", {}), include_data_rows=False)
    bbox_artifact = _metadata_artifact(
        payloads.get("bbox", {}), include_data_rows=True)
    atomic_write_json(instance_info_path, instance_artifact)
    atomic_write_json(bbox_info_path, bbox_artifact)
    instance_info = payloads.get("instance", {}).get("info", {})
    bbox_info = payloads.get("bbox", {}).get("info", {})
    return {
        "instance_info_path": str(instance_info_path),
        "instance_info_sha256": sha256_file(instance_info_path),
        "bbox_info_path": str(bbox_info_path),
        "bbox_info_sha256": sha256_file(bbox_info_path),
        "instance_info_keys": sorted(map(str, instance_info)),
        "bbox_info_keys": sorted(map(str, bbox_info)),
    }


def _strings_in_value(value) -> list[str]:
    strings = []
    if isinstance(value, str):
        strings.append(value)
    elif isinstance(value, bytes):
        try:
            strings.append(value.decode("utf-8"))
        except UnicodeDecodeError:
            pass
    elif isinstance(value, dict):
        for nested in value.values():
            strings.extend(_strings_in_value(nested))
    elif isinstance(value, (list, tuple, np.ndarray)):
        for nested in value:
            strings.extend(_strings_in_value(nested))
    return strings


def _mapping_value(mapping, key):
    if not isinstance(mapping, dict):
        return None
    for candidate, value in mapping.items():
        if candidate == key or str(candidate) == str(key):
            return value
    return None


def _bbox_row_prim_paths(payload: dict) -> tuple[list[list[str]], dict]:
    data = payload.get("data") if isinstance(payload, dict) else None
    info = payload.get("info", {}) if isinstance(payload, dict) else {}
    row_count = len(data) if isinstance(data, np.ndarray) else 0
    prim_paths = info.get("primPaths") if isinstance(info, dict) else None
    bbox_ids = info.get("bboxIds") if isinstance(info, dict) else None
    rows = []
    alignment = "unresolved"
    if isinstance(prim_paths, (list, tuple, np.ndarray)) and len(prim_paths) == row_count:
        rows = [_strings_in_value(value) for value in prim_paths]
        alignment = "row_index"
    elif isinstance(prim_paths, dict) and row_count:
        keys = list(bbox_ids) if isinstance(bbox_ids, (list, tuple, np.ndarray)) else list(range(row_count))
        if len(keys) == row_count:
            values = [_mapping_value(prim_paths, key) for key in keys]
            if all(value is not None for value in values):
                rows = [_strings_in_value(value) for value in values]
                alignment = "bbox_id"
    if len(rows) != row_count:
        rows = [[] for _ in range(row_count)]
    return rows, {
        "row_count": row_count,
        "prim_paths_length": len(prim_paths) if hasattr(prim_paths, "__len__") else None,
        "bbox_ids_length": len(bbox_ids) if hasattr(bbox_ids, "__len__") else None,
        "alignment": alignment,
    }


def _annotator_payload_readiness(
        payloads: dict, target_prim_paths: dict[str, str] | None = None) -> dict:
    rgb = payloads["rgb"]
    depth = payloads["depth"]
    instance = payloads["instance"]
    bbox = payloads["bbox"]
    instance_data = instance.get("data") if isinstance(instance, dict) else None
    bbox_data = bbox.get("data") if isinstance(bbox, dict) else None
    bbox_parsed_count = len(_parse_bbox_annotator(bbox))
    readiness = {
        "rgb": isinstance(rgb, np.ndarray) and rgb.size > 0,
        "depth": isinstance(depth, np.ndarray) and depth.size > 0,
        "instance": (
            isinstance(instance, dict)
            and "data" in instance
            and isinstance(instance_data, np.ndarray)
            and instance_data.size > 0
        ),
        "bbox": (
            isinstance(bbox, dict)
            and "data" in bbox
            and isinstance(bbox_data, np.ndarray)
            and bbox_data.size > 0
            and bbox_parsed_count > 0
        ),
        "bbox_parsed_count": bbox_parsed_count,
    }
    readiness["payloads_ready"] = all(
        readiness[name] for name in ("rgb", "depth", "instance", "bbox"))
    mapping = None
    if readiness["payloads_ready"] and target_prim_paths:
        mapping = _resolve_instance_mapping(payloads, target_prim_paths)
        readiness["instance_mapping"] = mapping.get("status") == "resolved"
        readiness["instance_mapping_status"] = mapping.get("status")
        readiness["instance_mapping_reason"] = mapping.get("reason")
    elif target_prim_paths:
        readiness["instance_mapping"] = False
        readiness["instance_mapping_status"] = "payloads_not_ready"
        readiness["instance_mapping_reason"] = "payloads_not_ready"
    readiness["all_ready"] = readiness["payloads_ready"] and (
        not target_prim_paths or readiness.get("instance_mapping") is True)
    readiness["mapping_result"] = mapping
    return readiness


def _read_annotator_payloads(annotators: dict) -> dict:
    return {name: annotator.get_data() for name, annotator in annotators.items()}


def _wait_for_annotator_payloads(
        sim, annotators: dict,
        target_prim_paths: dict[str, str] | None = None,
        max_additional_render_frames: int = MAX_ANNOTATOR_READINESS_RENDER_FRAMES,
        *, scene=None, physics_dt_sec: float | None = None) -> dict:
    if max_additional_render_frames < 0:
        raise ValueError("max_additional_render_frames must be non-negative")
    additional_frames = 0
    while True:
        payloads = _read_annotator_payloads(annotators)
        readiness = _annotator_payload_readiness(payloads, target_prim_paths)
        summaries = {
            name: _payload_summary(payload) for name, payload in payloads.items()
        }
        if readiness["all_ready"]:
            return {
                "payloads": payloads,
                "readiness": readiness,
                "summaries": summaries,
                "additional_readiness_frames": additional_frames,
                "first_ready_additional_frame": additional_frames,
                "instance_mapping": readiness.get("mapping_result"),
            }
        if additional_frames >= max_additional_render_frames:
            if readiness["payloads_ready"] and target_prim_paths:
                raise InstanceMappingNotReady(
                    readiness.get("mapping_result") or {}, payloads, summaries,
                    additional_frames)
            raise AnnotatorDataNotReady(
                readiness, summaries, additional_frames)
        sim.step(render=True)
        if scene is not None:
            if physics_dt_sec is None:
                raise ValueError("physics_dt_sec is required when scene is provided")
            scene.update(physics_dt_sec)
        additional_frames += 1


def _discover_mutable_lights(stage, selected_paths: list[str]) -> list[dict]:
    selected = set(selected_paths)
    states = []
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if selected and path not in selected:
            continue
        attribute = prim.GetAttribute("inputs:intensity")
        if not attribute or not attribute.IsValid() or not attribute.HasAuthoredValueOpinion():
            continue
        value = attribute.Get()
        if value is None or not attribute.Set(float(value)):
            continue
        states.append({
            "prim_path": path,
            "baseline_intensity": float(value),
            "intensity_attribute": "inputs:intensity",
        })
    return states


def _set_light_scale(stage, light_states: list[dict], scale: float) -> list[dict]:
    applied = []
    for state in light_states:
        attribute = stage.GetPrimAtPath(state["prim_path"]).GetAttribute(
            state["intensity_attribute"])
        requested = state["baseline_intensity"] * float(scale)
        if not attribute or not attribute.IsValid() or not attribute.Set(requested):
            raise RuntimeError(f"LIGHT_CONTROL_UNAVAILABLE:{state['prim_path']}")
        applied.append({
            **state,
            "applied_intensity": float(attribute.Get()),
            "scale": float(scale),
        })
    return applied


def _semantic_label(value) -> str | None:
    if isinstance(value, dict):
        value = value.get("class") or value.get("label") or next(iter(value.values()), None)
    if value is None:
        return None
    text = str(value)
    for object_id in OBJECT_IDS:
        if f"{OBJECT_SEMANTIC_PREFIX}{object_id}" in text:
            return object_id
    return None


def _field(record, *names):
    available = set(record.dtype.names or ())
    for name in names:
        if name in available:
            return record[name].item() if hasattr(record[name], "item") else record[name]
    return None


def _parse_bbox_annotator(
        payload: dict, target_prim_paths: dict[str, str] | None = None) -> dict[str, dict]:
    data = payload.get("data") if isinstance(payload, dict) else None
    info = payload.get("info", {}) if isinstance(payload, dict) else {}
    labels = info.get("idToLabels", {}) or info.get("id_to_labels", {})
    row_prim_paths, alignment = _bbox_row_prim_paths(payload)
    object_by_path = {
        path: object_id for object_id, path in (target_prim_paths or {}).items()
    }
    parsed = {}
    if data is None or getattr(data, "dtype", None) is None:
        return parsed
    for row_index, record in enumerate(data):
        semantic_id = _field(record, "semanticId", "semantic_id")
        exact_paths = [path for path in row_prim_paths[row_index] if path in object_by_path]
        object_id = object_by_path[exact_paths[0]] if len(set(exact_paths)) == 1 else None
        if object_id is None:
            object_id = _semantic_label(
                labels.get(str(semantic_id), labels.get(semantic_id)))
        if object_id is None:
            continue
        coordinates = [
            _field(record, "x_min", "xMin", "xmin"),
            _field(record, "y_min", "yMin", "ymin"),
            _field(record, "x_max", "xMax", "xmax"),
            _field(record, "y_max", "yMax", "ymax"),
        ]
        if any(value is None for value in coordinates):
            continue
        bbox = [int(value) for value in coordinates]
        parsed[object_id] = {
            "gt_bbox_xyxy": bbox,
            "gt_bbox_area_px": bbox_area(bbox),
            "bbox_row_index": row_index,
            "bbox_semantic_id": int(semantic_id),
            "bbox_prim_paths": row_prim_paths[row_index],
            "bbox_matched_prim_path": (
                target_prim_paths.get(object_id) if target_prim_paths else None),
            "bbox_primpath_alignment": alignment["alignment"],
            "annotator_occlusion_ratio": _field(
                record, "occlusionRatio", "occlusion_ratio"),
        }
    return parsed


def _direct_instance_path_mapping(
        info: dict, instance_ids: list[int], target_paths: set[str]) -> dict:
    matches = {instance_id: set() for instance_id in instance_ids}

    def visit(value):
        if isinstance(value, dict):
            for key, nested in value.items():
                for instance_id in instance_ids:
                    if str(key) == str(instance_id):
                        matches[instance_id].update(
                            path for path in _strings_in_value(nested)
                            if path in target_paths)
                visit(nested)
        elif isinstance(value, (list, tuple, np.ndarray)):
            for nested in value:
                if isinstance(nested, dict):
                    id_value = next((nested.get(key) for key in (
                        "instanceId", "instance_id", "id", "semanticId")
                        if key in nested), None)
                    if id_value is not None:
                        for instance_id in instance_ids:
                            if str(id_value) == str(instance_id):
                                matches[instance_id].update(
                                    path for path in _strings_in_value(nested)
                                    if path in target_paths)
                visit(nested)

    visit(info)
    return {
        instance_id: next(iter(paths))
        for instance_id, paths in matches.items() if len(paths) == 1
    }


def _instance_label(info: dict, instance_id: int):
    for name in ("idToLabels", "idToSemantics", "id_to_labels", "id_to_semantics"):
        value = _mapping_value(info.get(name), instance_id) if isinstance(info, dict) else None
        if value is not None:
            return _json_safe(value)
    return None


def _resolve_instance_mapping(payloads: dict, target_prim_paths: dict[str, str]) -> dict:
    instance_payload = payloads.get("instance")
    bbox_payload = payloads.get("bbox")
    if not isinstance(instance_payload, dict) or not isinstance(bbox_payload, dict):
        return {"status": "INSTANCE_MAPPING_UNRESOLVED", "reason": "payload_not_dict"}
    instance_data = instance_payload.get("data")
    if not isinstance(instance_data, np.ndarray) or instance_data.size == 0:
        return {"status": "INSTANCE_MAPPING_UNRESOLVED", "reason": "instance_data_empty"}
    if instance_data.ndim == 3:
        instance_data = instance_data[..., 0]
    bboxes = _parse_bbox_annotator(bbox_payload, target_prim_paths)
    if set(bboxes) != set(target_prim_paths):
        return {
            "status": "INSTANCE_MAPPING_UNRESOLVED",
            "reason": "target_bbox_identity_unresolved",
            "resolved_bbox_objects": sorted(bboxes),
        }
    bbox_row_paths, bbox_alignment = _bbox_row_prim_paths(bbox_payload)
    exact_bbox_paths = {
        object_id: target_prim_paths[object_id] in bboxes[object_id].get(
            "bbox_prim_paths", [])
        for object_id in target_prim_paths
    }
    instance_ids = [int(value) for value in np.unique(instance_data).tolist()]
    info = instance_payload.get("info", {})
    direct_by_id = _direct_instance_path_mapping(
        info, instance_ids, set(target_prim_paths.values()))
    direct_by_object = {}
    for instance_id, path in direct_by_id.items():
        object_id = next((name for name, target in target_prim_paths.items()
                          if target == path), None)
        if object_id is not None:
            if object_id in direct_by_object:
                return {
                    "status": "INSTANCE_MAPPING_AMBIGUOUS",
                    "reason": "multiple_direct_ids_for_target",
                }
            direct_by_object[object_id] = instance_id
    if set(direct_by_object) != set(target_prim_paths) and not all(exact_bbox_paths.values()):
        return {
            "status": "INSTANCE_MAPPING_UNRESOLVED",
            "reason": "exact_primpath_metadata_missing",
            "bbox_alignment": bbox_alignment,
            "bbox_exact_path_objects": sorted(
                object_id for object_id, matched in exact_bbox_paths.items() if matched),
            "direct_objects": sorted(direct_by_object),
        }

    overlap_counts = {}
    for object_id, bbox_meta in bboxes.items():
        x1, y1, x2, y2 = bbox_meta["gt_bbox_xyxy"]
        x1 = max(0, min(instance_data.shape[1], int(x1)))
        x2 = max(0, min(instance_data.shape[1], int(x2)))
        y1 = max(0, min(instance_data.shape[0], int(y1)))
        y2 = max(0, min(instance_data.shape[0], int(y2)))
        values, counts = np.unique(instance_data[y1:y2, x1:x2], return_counts=True)
        overlap_counts[object_id] = {
            int(value): int(count) for value, count in zip(values, counts)
        }
    assignment = maximum_unique_overlap_assignment(
        list(target_prim_paths), instance_ids, overlap_counts,
        fixed_assignments=direct_by_object,
    )
    if assignment.get("status") != "resolved":
        return {
            **assignment,
            "overlap_counts": overlap_counts,
            "bbox_alignment": bbox_alignment,
        }

    observations = {}
    assigned_ids = set(assignment["assignment"].values())
    for object_id, instance_id in assignment["assignment"].items():
        bbox_meta = bboxes[object_id]
        overlap = int(overlap_counts[object_id].get(instance_id, 0))
        alternatives = sorted(
            ((int(count), int(candidate)) for candidate, count
             in overlap_counts[object_id].items() if int(candidate) != instance_id),
            reverse=True,
        )
        second_count, second_id = alternatives[0] if alternatives else (0, None)
        area = float(bbox_meta["gt_bbox_area_px"])
        observations[object_id] = {
            "segmentation_instance_id": int(instance_id),
            "segmentation_mapping_source": (
                "direct_instance_metadata" if object_id in direct_by_object
                else "bbox_primpath_overlap_assignment"),
            "segmentation_mapping_key": str(instance_id),
            "matched_instance_label": _instance_label(info, instance_id),
            "matched_prim_path": target_prim_paths[object_id],
            "bbox_row_index": bbox_meta["bbox_row_index"],
            "bbox_semantic_id": bbox_meta["bbox_semantic_id"],
            "overlap_pixel_count": overlap,
            "bbox_area_px": area,
            "bbox_instance_coverage": overlap / area if area > 0 else None,
            "second_best_instance_id": second_id,
            "second_best_overlap_pixel_count": second_count,
            "mapping_ambiguity": False,
            "mapping_error": None,
        }
    unused_ids = sorted(set(instance_ids) - assigned_ids)
    counts_by_id = {
        int(value): int(count) for value, count in zip(*np.unique(
            instance_data, return_counts=True))
    }
    unused_labels = {
        str(instance_id): _instance_label(info, instance_id)
        for instance_id in unused_ids
    }
    diagnostic_text = json.dumps(unused_labels, ensure_ascii=False).lower()
    background_candidate = max(
        unused_ids, key=lambda value: counts_by_id.get(value, 0), default=None)
    all_bbox_paths = [path for paths in bbox_row_paths for path in paths]
    return {
        "status": "resolved",
        "objects": observations,
        "overlap_counts": overlap_counts,
        "all_instance_ids": instance_ids,
        "target_instance_ids": sorted(assigned_ids),
        "unused_instance_ids": unused_ids,
        "unused_instance_labels": unused_labels,
        "robot_instance_present": any(
            token in diagnostic_text for token in ("robot", "panda", "franka")),
        "robot_bbox_present": any(
            token in path.lower() for path in all_bbox_paths
            for token in ("robot", "panda", "franka")),
        "background_instance_id": background_candidate,
        "bbox_primpath_alignment": bbox_alignment,
        "direct_instance_path_mapping": {
            str(key): value for key, value in direct_by_id.items()},
    }


def _resume_scene_valid(record: dict, expected_config_hash: str | None = None) -> bool:
    required_scene_fields = {
        "scene_id", "layout_id", "visual_condition", "camera_world_position",
        "camera_world_orientation", "camera_intrinsics", "camera_extrinsics",
        "instance_info_path", "instance_info_sha256", "bbox_info_path",
        "bbox_info_sha256", "collision_validation_mode",
        "aabb_validation_enabled", "layout_stabilization_snapshot_id",
        "stabilization_duration_sec", "stabilization_step_count",
        "stabilized_pose_source", "requested_to_stabilized_drift_summary",
        "snapshot_to_capture_drift_summary",
        "stabilization_final_velocity_summary",
        "image_space_overlap_diagnostic",
    }
    required_object_fields = {
        "scene_object_id", "prim_path", "slot_id", "world_position",
        "world_orientation", "gt_centroid_world", "gt_bbox_xyxy",
        "gt_bbox_area_px", "visible_fraction", "segmentation_instance_id",
        "bbox_overlap_ratios", "desired_world_position",
        "placement_position_error_m",
        "segmentation_mapping_source", "matched_prim_path", "overlap_pixel_count",
        "bbox_instance_coverage", "requested_layout_position",
        "requested_layout_orientation", "stabilized_position",
        "stabilized_orientation", "requested_to_stabilized_position_delta_m",
        "requested_to_stabilized_orientation_delta_deg",
        "final_stabilization_linear_velocity_mps",
        "final_stabilization_angular_velocity_radps", "capture_position",
        "capture_orientation", "snapshot_to_capture_position_delta_m",
        "snapshot_to_capture_orientation_delta_deg",
        "semantic_prim_path", "nominal_layout_position",
        "nominal_layout_orientation", "initial_spawn_offset_m",
        "initial_spawn_position", "initial_spawn_orientation",
        "nominal_to_spawn_position_delta_m",
        "spawn_to_stabilized_position_delta_m",
        "spawn_to_stabilized_orientation_delta_deg",
        "nominal_to_stabilized_position_delta_m",
        "nominal_to_stabilized_orientation_delta_deg",
        "final_linear_velocity_mps", "final_angular_velocity_radps",
        "stabilization_duration_sec", "stabilization_step_count", "snapshot_id",
        "slot_position_before_adjustment", "slot_position_after_adjustment",
        "slot_adjusted", "final_slot_xy", "bbox_center_px", "bbox_width_px",
        "bbox_height_px", "bbox_in_frame", "bbox_fully_in_image_bounds",
        "bbox_boundary_clipped", "mask_pixel_count",
    }
    objects = record.get("objects", [])
    valid = (
        record.get("capture_status") == "valid"
        and (expected_config_hash is None
             or record.get("config_hash") == expected_config_hash)
        and required_scene_fields.issubset(record)
        and record.get("collision_validation_mode") == "not_evaluated"
        and record.get("aabb_validation_enabled") is False
        and len(objects) == len(OBJECT_IDS)
        and {item.get("scene_object_id") for item in objects} == set(OBJECT_IDS)
        and all(
            required_object_fields.issubset(item)
            and all(item.get(field) is not None for field in required_object_fields)
            for item in objects
        )
        and record_files_valid(
            record,
            (("right_rgb_path", "right_rgb_sha256"),
             ("right_depth_path", "right_depth_sha256"),
             ("instance_info_path", "instance_info_sha256"),
             ("bbox_info_path", "bbox_info_sha256")),
        )
    )
    if not valid:
        return False
    if record.get("visual_condition") == "baseline":
        if record.get("plate_diagnostic_crop_source") != "diagnostic_gt_bbox_crop":
            return False
        return record_files_valid(
            record,
            (("plate_bbox_overlay_path", "plate_bbox_overlay_sha256"),
             ("plate_instance_overlay_path", "plate_instance_overlay_sha256"),
             ("plate_mask_path", "plate_mask_sha256"),
             ("plate_gt_bbox_crop_path", "plate_gt_bbox_crop_sha256"),
             ("plate_gt_bbox_crop_annotated_path",
              "plate_gt_bbox_crop_annotated_sha256"),
             ("target_overlap_overlay_path",
              "target_overlap_overlay_sha256")),
        )
    return True


def _object_visibility_errors(objects: list[dict], config: dict) -> list[str]:
    errors = []
    minimum_area = float(config["capture"]["minimum_bbox_area_px"])
    minimum_visible = float(config["capture"]["minimum_visible_fraction"])
    for item in objects:
        object_id = item.get("scene_object_id", "unknown")
        area = float(item.get("gt_bbox_area_px") or 0.0)
        visible = item.get("visible_fraction")
        if area < minimum_area:
            errors.append(f"OBJECT_VISIBILITY_FAILED:{object_id}:bbox_area={area}")
        if item.get("mapping_error"):
            errors.append(
                f"INSTANCE_MAPPING_UNRESOLVED:{object_id}:"
                f"{item.get('mapping_error')}")
        elif visible is None:
            errors.append(f"INSTANCE_MAPPING_UNRESOLVED:{object_id}:visible_fraction=null")
        elif float(visible) == 0.0:
            errors.append(f"OBJECT_NOT_VISIBLE:{object_id}:visible_fraction=0.0")
        elif float(visible) < minimum_visible:
            errors.append(
                f"OBJECT_VISIBILITY_FAILED:{object_id}:visible_fraction={visible}")
        if item.get("bbox_in_frame") is False:
            errors.append(f"OBJECT_VISIBILITY_FAILED:{object_id}:bbox_out_of_frame")
        elif item.get("bbox_fully_in_image_bounds") is False:
            errors.append(f"OBJECT_VISIBILITY_FAILED:{object_id}:bbox_boundary_clipped")
    return errors


def _capture_status(errors: list[str], *, light_available: bool = True,
                    camera_configured: bool = True) -> str:
    if not camera_configured:
        return "CAMERA_CONFIGURATION_FAILED"
    if not light_available:
        return "LIGHT_CONTROL_UNAVAILABLE"
    if any(error.startswith("INSTANCE_MAPPING") for error in errors):
        return "INSTANCE_MAPPING_UNRESOLVED"
    if any(error.startswith("OBJECT_VISIBILITY_FAILED") for error in errors):
        return "OBJECT_VISIBILITY_FAILED"
    if any(error.startswith("OBJECT_NOT_VISIBLE") for error in errors):
        return "OBJECT_NOT_VISIBLE"
    return "valid" if not errors else "CAPTURE_VALIDATION_FAILED"


def _object_placement_errors(objects: list[dict], config: dict) -> list[str]:
    """Validate snapshot-to-capture drift and ROI without pair geometry."""
    errors = []
    maximum_position_error = float(
        config["capture"]["maximum_settle_position_error_m"])
    roi = config["capture"].get("operational_roi", {})
    for item in objects:
        capture_drift = item.get(
            "snapshot_to_capture_position_delta_m", float("inf"))
        if float(capture_drift) > maximum_position_error:
            errors.append(
                f"OBJECT_SNAPSHOT_DRIFT:{item['scene_object_id']}:"
                f"error={capture_drift}")
        position = item.get("world_position")
        if not position or len(position) < 3:
            errors.append(f"OBJECT_POSE_UNAVAILABLE:{item['scene_object_id']}")
            continue
        for axis_index, axis_name in enumerate(("x", "y", "z")):
            bounds = roi.get(axis_name)
            if bounds and not (
                    float(bounds[0]) <= float(position[axis_index]) <= float(bounds[1])):
                errors.append(
                    f"OBJECT_OUTSIDE_OPERATIONAL_ROI:{item['scene_object_id']}:"
                    f"axis={axis_name}:value={position[axis_index]}")
    return errors


def _bbox_image_metrics(bbox, image_size: tuple[int, int] | None = None) -> dict:
    if bbox is None:
        return {
            "bbox_center_px": None,
            "bbox_width_px": None,
            "bbox_height_px": None,
            "bbox_in_frame": False if image_size else None,
            "bbox_fully_in_image_bounds": False if image_size else None,
            "bbox_boundary_clipped": None,
        }
    x1, y1, x2, y2 = map(float, bbox)
    result = {
        "bbox_center_px": [(x1 + x2) / 2.0, (y1 + y2) / 2.0],
        "bbox_width_px": max(0.0, x2 - x1),
        "bbox_height_px": max(0.0, y2 - y1),
    }
    if image_size is not None:
        width, height = map(float, image_size)
        intersection = bbox_intersection(bbox, [0.0, 0.0, width, height])
        fully_inside = (0.0 <= x1 < x2 <= width
                        and 0.0 <= y1 < y2 <= height)
        result.update({
            "bbox_in_frame": intersection > 0.0,
            "bbox_fully_in_image_bounds": fully_inside,
            "bbox_boundary_clipped": (
                not fully_inside or x1 <= 0.0 or y1 <= 0.0
                or x2 >= width or y2 >= height),
        })
    return result


def _image_space_overlap_diagnostics(objects: list[dict]) -> dict:
    """Compute target-pair bbox diagnostics without affecting scene validity."""
    by_id = {item["scene_object_id"]: item for item in objects}
    pair_diagnostics = []
    plate_pairs = []
    for left_index, left_id in enumerate(OBJECT_IDS):
        left = by_id.get(left_id, {})
        left_bbox = left.get("gt_bbox_xyxy")
        for right_id in OBJECT_IDS[left_index + 1:]:
            right = by_id.get(right_id, {})
            right_bbox = right.get("gt_bbox_xyxy")
            if left_bbox is None or right_bbox is None:
                intersection = None
                iou = None
                center_distance = None
                left_center_inside_right = None
                right_center_inside_left = None
            else:
                intersection = float(bbox_intersection(left_bbox, right_bbox))
                union = bbox_area(left_bbox) + bbox_area(right_bbox) - intersection
                iou = float(intersection / union) if union > 0 else None
                left_center = _bbox_image_metrics(left_bbox)["bbox_center_px"]
                right_center = _bbox_image_metrics(right_bbox)["bbox_center_px"]
                center_distance = float(math.dist(left_center, right_center))
                left_center_inside_right = bool(
                    right_bbox[0] <= left_center[0] <= right_bbox[2]
                    and right_bbox[1] <= left_center[1] <= right_bbox[3])
                right_center_inside_left = bool(
                    left_bbox[0] <= right_center[0] <= left_bbox[2]
                    and left_bbox[1] <= right_center[1] <= left_bbox[3])
            pair = {
                "left_object_id": left_id,
                "right_object_id": right_id,
                "bbox_intersection_area_px": intersection,
                "bbox_iou": iou,
                "bbox_center_distance_px": center_distance,
                "left_center_inside_right_bbox": left_center_inside_right,
                "right_center_inside_left_bbox": right_center_inside_left,
            }
            pair_diagnostics.append(pair)
            if "plate" in (left_id, right_id):
                other_id = right_id if left_id == "plate" else left_id
                other_center_inside_plate = (
                    right_center_inside_left if left_id == "plate"
                    else left_center_inside_right)
                plate_pair = {
                    "other_object_id": other_id,
                    "plate_other_bbox_intersection_area_px": intersection,
                    "plate_other_bbox_iou": iou,
                    "plate_other_center_distance_px": center_distance,
                    "other_center_inside_plate_bbox": other_center_inside_plate,
                }
                plate_pairs.append(plate_pair)
    overlapping_count = sum(
        (row["plate_other_bbox_intersection_area_px"] or 0.0) > 0.0
        for row in plate_pairs)
    center_inside_count = sum(
        row["other_center_inside_plate_bbox"] is True for row in plate_pairs)
    return {
        "all_target_pair_bbox_diagnostics": pair_diagnostics,
        "plate_other_bbox_diagnostics": plate_pairs,
        "plate_other_overlapping_bbox_count": int(overlapping_count),
        "plate_other_center_inside_plate_bbox_count": int(center_inside_count),
        "image_space_overlap_policy": "diagnostic_only",
        "affects_capture_status": False,
        "affects_stage_a_status": False,
    }


def _mesh_vertex_mean_world(prim, *, Usd, UsdGeom, Gf) -> dict:
    """Return centroid-semantics diagnostics; this is not collision geometry."""
    xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    world_points = []
    mesh_count = 0
    for descendant in Usd.PrimRange(prim):
        if not descendant.IsA(UsdGeom.Mesh):
            continue
        points = UsdGeom.Mesh(descendant).GetPointsAttr().Get()
        if not points:
            continue
        transform = xform_cache.GetLocalToWorldTransform(descendant)
        mesh_count += 1
        for point in points:
            transformed = transform.Transform(
                Gf.Vec3d(float(point[0]), float(point[1]), float(point[2])))
            world_points.append([float(transformed[0]), float(transformed[1]),
                                 float(transformed[2])])
    return {
        "mesh_vertex_count": len(world_points),
        "mesh_prim_count": mesh_count,
        "mesh_vertex_mean_world": (
            np.mean(np.asarray(world_points, dtype=float), axis=0).tolist()
            if world_points else None),
    }


def _all_layout_assignment_validation(config: dict) -> dict:
    """Validate only the preregistered Latin-square object/slot rotation."""
    slot_positions = {item["id"]: item["position_xyz"] for item in config["slots"]}
    layouts = []
    object_slot_visits = {object_id: [] for object_id in OBJECT_IDS}
    for layout in config["layouts"]:
        layout_id = int(layout["layout_id"])
        reverse = object_to_slot(config, layout_id)
        objects = [{
                "scene_object_id": object_id,
                "slot_id": reverse[object_id],
                "slot_position_xyz": slot_positions[reverse[object_id]],
            } for object_id in OBJECT_IDS]
        for item in objects:
            object_slot_visits[item["scene_object_id"]].append(item["slot_id"])
        layouts.append({
            "layout_id": layout_id,
            "objects": objects,
            "object_count": len(objects),
            "slot_ids_unique": len({item["slot_id"] for item in objects}) == len(objects),
        })
    cycle_valid = all(set(visits) == set(slot_positions) and len(visits) == len(slot_positions)
                      for visits in object_slot_visits.values())
    return {
        "collision_validation_mode": "not_evaluated",
        "aabb_validation_enabled": False,
        "layout_count": len(layouts),
        "layouts": layouts,
        "object_slot_visits": object_slot_visits,
        "latin_square_cycle_valid": cycle_valid,
    }


def _save_mapping_overlay(
        run_dir: Path, identifier: str, rgb: np.ndarray, objects: list[dict]) -> dict:
    diagnostic_dir = run_dir / "diagnostics"
    diagnostic_dir.mkdir(parents=True, exist_ok=True)
    colors = {
        "mustard": "yellow", "mug": "cyan", "plate": "magenta",
        "spam": "orange", "banana": "lime",
    }
    image = Image.fromarray(rgb.astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(image)
    for item in objects:
        bbox = item.get("gt_bbox_xyxy")
        if not bbox:
            continue
        color = colors[item["scene_object_id"]]
        draw.rectangle(bbox, outline=color, width=2)
        center = ((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2)
        draw.line((center[0] - 4, center[1], center[0] + 4, center[1]), fill=color)
        draw.line((center[0], center[1] - 4, center[0], center[1] + 4), fill=color)
        draw.text(
            (bbox[0], max(0, bbox[1] - 12)),
            f"{item['scene_object_id']} id={item.get('segmentation_instance_id')} "
            f"cov={item.get('bbox_instance_coverage', 0):.3f}",
            fill=color,
        )
    mapping_path = diagnostic_dir / f"{identifier}__mapping_overlay.png"
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    atomic_write_bytes(mapping_path, buffer.getvalue())

    return {
        "mapping_overlay_path": str(mapping_path),
        "mapping_overlay_sha256": sha256_file(mapping_path),
    }


def _save_pil_png_atomic(path: Path, image: Image.Image) -> None:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    atomic_write_bytes(path, buffer.getvalue())


def _connected_component_count(mask: np.ndarray) -> int:
    """Count 8-connected foreground components without adding image dependencies."""
    foreground = set(map(tuple, np.argwhere(np.asarray(mask, dtype=bool))))
    count = 0
    while foreground:
        count += 1
        stack = [foreground.pop()]
        while stack:
            y, x = stack.pop()
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    neighbor = (y + dy, x + dx)
                    if neighbor in foreground:
                        foreground.remove(neighbor)
                        stack.append(neighbor)
    return count


def _convex_hull_area(points_xy: np.ndarray) -> float | None:
    """Return the diagnostic convex-hull area of 2-D pixel centers."""
    points = sorted({(float(x), float(y)) for x, y in points_xy})
    if len(points) < 3:
        return None

    def cross(origin, a, b):
        return ((a[0] - origin[0]) * (b[1] - origin[1])
                - (a[1] - origin[1]) * (b[0] - origin[0]))

    lower = []
    for point in points:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)
    upper = []
    for point in reversed(points):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)
    hull = lower[:-1] + upper[:-1]
    if len(hull) < 3:
        return None
    return abs(sum(
        hull[index][0] * hull[(index + 1) % len(hull)][1]
        - hull[(index + 1) % len(hull)][0] * hull[index][1]
        for index in range(len(hull)))) / 2.0


def _plate_mask_shape_metrics(mask: np.ndarray) -> dict:
    """Compute plate-mask diagnostics; only non-empty/connectedness are gates."""
    mask = np.asarray(mask, dtype=bool)
    coordinates_yx = np.argwhere(mask)
    pixel_count = int(coordinates_yx.shape[0])
    if pixel_count == 0:
        return {
            "mask_non_empty": False,
            "mask_pixel_count": 0,
            "mask_bbox_xyxy": None,
            "mask_bbox_width_px": 0,
            "mask_bbox_height_px": 0,
            "mask_axis_aligned_aspect_ratio": None,
            "mask_pca_elongation_ratio": None,
            "mask_convex_hull_area_px2": None,
            "mask_solidity": None,
            "mask_connected_component_count": 0,
            "axis_aspect_diagnostic_only": True,
            "pca_elongation_diagnostic_only": True,
            "connected_geometry_evaluation_method": (
                "manual_plate_instance_mask_and_contact_sheet_review"),
            "connected_geometry_manual_review_required": True,
            "connected_geometry_capture_status_effect": "post_capture_manual_only",
            "visual_gate_pass": False,
            "visual_gate_errors": ["PLATE_MASK_EMPTY"],
        }
    y_min, x_min = coordinates_yx.min(axis=0)
    y_max, x_max = coordinates_yx.max(axis=0)
    width = int(x_max - x_min + 1)
    height = int(y_max - y_min + 1)
    aspect = float(max(width, height) / min(width, height))
    coordinates_xy = coordinates_yx[:, ::-1].astype(np.float64)
    centered = coordinates_xy - coordinates_xy.mean(axis=0, keepdims=True)
    covariance = centered.T @ centered / max(1, pixel_count - 1)
    eigenvalues = np.linalg.eigvalsh(covariance)
    pca_ratio = (float(math.sqrt(eigenvalues[-1] / eigenvalues[0]))
                 if eigenvalues[0] > 1e-12 else float("inf"))
    component_count = _connected_component_count(mask)
    hull_area = _convex_hull_area(coordinates_xy)
    solidity = (float(pixel_count / hull_area)
                if hull_area is not None and hull_area > 0 else None)
    errors = []
    if component_count != 1:
        errors.append(
            f"PLATE_MASK_CONNECTED_COMPONENT_COUNT:{component_count}")
    return {
        "mask_non_empty": True,
        "mask_pixel_count": pixel_count,
        "mask_bbox_xyxy": [int(x_min), int(y_min), int(x_max + 1), int(y_max + 1)],
        "mask_bbox_width_px": width,
        "mask_bbox_height_px": height,
        "mask_axis_aligned_aspect_ratio": aspect,
        "mask_pca_elongation_ratio": pca_ratio,
        "mask_convex_hull_area_px2": hull_area,
        "mask_solidity": solidity,
        "mask_connected_component_count": component_count,
        "axis_aspect_diagnostic_only": True,
        "pca_elongation_diagnostic_only": True,
        "connected_geometry_evaluation_method": (
            "manual_plate_instance_mask_and_contact_sheet_review"),
        "connected_geometry_manual_review_required": True,
        "connected_geometry_capture_status_effect": "post_capture_manual_only",
        "visual_gate_pass": not errors,
        "visual_gate_errors": errors,
    }


def _save_plate_geometry_diagnostics(
        run_dir: Path, identifier: str, rgb: np.ndarray,
        instance_data: np.ndarray, objects: list[dict], *, margin_px: int,
        image_space_diagnostic: dict | None = None) -> dict:
    """Save GT/instance diagnostics, never production DINO crop artifacts."""
    plate = next(item for item in objects
                 if item["scene_object_id"] == "plate")
    bbox = plate.get("gt_bbox_xyxy")
    instance_id = plate.get("segmentation_instance_id")
    if bbox is None or instance_id is None:
        raise RuntimeError("PLATE_DIAGNOSTIC_ASSOCIATION_UNAVAILABLE")
    instance_array = np.asarray(instance_data)
    if instance_array.ndim == 3:
        instance_array = instance_array[..., 0]
    if instance_array.shape != tuple(rgb.shape[:2]):
        raise RuntimeError(
            "PLATE_DIAGNOSTIC_INSTANCE_SHAPE_MISMATCH:"
            f"rgb={rgb.shape}:instance={instance_array.shape}")
    mask = instance_array == int(instance_id)
    mask_pixel_count = int(np.count_nonzero(mask))
    if mask_pixel_count <= 0:
        raise RuntimeError("PLATE_DIAGNOSTIC_INSTANCE_MASK_EMPTY")
    shape_metrics = _plate_mask_shape_metrics(mask)
    mapping_exact = (
        plate.get("matched_prim_path") == plate.get("semantic_prim_path"))
    if not mapping_exact:
        shape_metrics["visual_gate_pass"] = False
        shape_metrics["visual_gate_errors"].append(
            "PLATE_TARGET_PRIM_MAPPING_MISMATCH")
    shape_metrics["target_prim_mapping_exact"] = mapping_exact
    shape_metrics["visual_gate_axis_aspect_threshold"] = (
        PLATE_MASK_MAX_AXIS_ASPECT_RATIO)
    shape_metrics["visual_gate_pca_elongation_threshold"] = (
        PLATE_MASK_MAX_PCA_ELONGATION_RATIO)
    shape_metrics["visual_gate_policy"] = (
        "mask_non_empty_and_single_connected_component_and_exact_mapping")

    if image_space_diagnostic is None:
        image_space_diagnostic = _image_space_overlap_diagnostics(objects)

    diagnostic_dir = run_dir / "diagnostics" / "plate_geometry"
    diagnostic_dir.mkdir(parents=True, exist_ok=True)
    rgb_image = Image.fromarray(rgb.astype(np.uint8), mode="RGB")

    bbox_overlay = rgb_image.copy()
    bbox_draw = ImageDraw.Draw(bbox_overlay)
    bbox_draw.rectangle(tuple(map(int, bbox)), outline="magenta", width=3)
    bbox_draw.text(
        (int(bbox[0]), max(0, int(bbox[1]) - 14)),
        f"plate id={instance_id}", fill="magenta")

    instance_overlay_array = rgb.astype(np.float32).copy()
    tint = np.asarray([255.0, 0.0, 255.0], dtype=np.float32)
    instance_overlay_array[mask] = (
        0.45 * instance_overlay_array[mask] + 0.55 * tint)
    instance_overlay = Image.fromarray(
        np.clip(instance_overlay_array, 0, 255).astype(np.uint8), mode="RGB")
    instance_draw = ImageDraw.Draw(instance_overlay)
    instance_draw.rectangle(tuple(map(int, bbox)), outline="white", width=2)
    instance_draw.text(
        (int(bbox[0]), max(0, int(bbox[1]) - 14)),
        f"plate mask id={instance_id}", fill="white")

    mask_image = Image.fromarray(
        np.where(mask[..., None], 255, 0).astype(np.uint8).repeat(3, axis=2),
        mode="RGB")
    width, height = rgb_image.size
    x1 = max(0, int(bbox[0]) - int(margin_px))
    y1 = max(0, int(bbox[1]) - int(margin_px))
    x2 = min(width, int(bbox[2]) + int(margin_px))
    y2 = min(height, int(bbox[3]) + int(margin_px))
    if x2 <= x1 or y2 <= y1:
        raise RuntimeError(f"PLATE_DIAGNOSTIC_CROP_EMPTY:bbox={bbox}")
    crop = rgb_image.crop((x1, y1, x2, y2))
    crop_annotated = crop.copy()
    crop_draw = ImageDraw.Draw(crop_annotated)
    crop_draw.rectangle(
        (int(bbox[0]) - x1, int(bbox[1]) - y1,
         int(bbox[2]) - x1, int(bbox[3]) - y1),
        outline="magenta", width=2)
    crop_draw.text((3, 3), f"diagnostic_gt_bbox_crop id={instance_id}",
                   fill="magenta")

    target_overlap_overlay = rgb_image.copy()
    target_draw = ImageDraw.Draw(target_overlap_overlay)
    colors = {
        "mustard": "yellow", "mug": "cyan", "plate": "magenta",
        "spam": "lime", "banana": "orange",
    }
    for item in objects:
        target_bbox = item.get("gt_bbox_xyxy")
        if target_bbox is None:
            continue
        object_id = item["scene_object_id"]
        color = colors.get(object_id, "white")
        target_draw.rectangle(tuple(map(int, target_bbox)), outline=color, width=2)
        target_draw.text(
            (int(target_bbox[0]), max(0, int(target_bbox[1]) - 12)),
            object_id, fill=color)
    for pair in image_space_diagnostic["plate_other_bbox_diagnostics"]:
        if (pair["plate_other_bbox_intersection_area_px"] or 0.0) <= 0.0:
            continue
        other = next(item for item in objects
                     if item["scene_object_id"] == pair["other_object_id"])
        other_bbox = other["gt_bbox_xyxy"]
        ix1 = max(int(bbox[0]), int(other_bbox[0]))
        iy1 = max(int(bbox[1]), int(other_bbox[1]))
        ix2 = min(int(bbox[2]), int(other_bbox[2]))
        iy2 = min(int(bbox[3]), int(other_bbox[3]))
        target_draw.rectangle((ix1, iy1, ix2, iy2), outline="red", width=3)

    paths = {
        "plate_bbox_overlay_path": diagnostic_dir /
        f"{identifier}__plate_bbox_overlay.png",
        "plate_instance_overlay_path": diagnostic_dir /
        f"{identifier}__plate_instance_overlay.png",
        "plate_mask_path": diagnostic_dir / f"{identifier}__plate_mask.png",
        "plate_gt_bbox_crop_path": diagnostic_dir /
        f"{identifier}__plate_gt_bbox_crop.png",
        "plate_gt_bbox_crop_annotated_path": diagnostic_dir /
        f"{identifier}__plate_gt_bbox_crop_annotated.png",
        "target_overlap_overlay_path": diagnostic_dir /
        f"{identifier}__target_overlap_overlay.png",
    }
    for key, image in (
            ("plate_bbox_overlay_path", bbox_overlay),
            ("plate_instance_overlay_path", instance_overlay),
            ("plate_mask_path", mask_image),
            ("plate_gt_bbox_crop_path", crop),
            ("plate_gt_bbox_crop_annotated_path", crop_annotated),
            ("target_overlap_overlay_path", target_overlap_overlay)):
        _save_pil_png_atomic(paths[key], image)
    result = {
        "plate_diagnostic_crop_source": "diagnostic_gt_bbox_crop",
        "plate_diagnostic_bbox_margin_px": int(margin_px),
        "plate_diagnostic_instance_id": int(instance_id),
        "plate_diagnostic_mask_pixel_count": mask_pixel_count,
        "plate_diagnostic_bbox_xyxy": list(map(int, bbox)),
        "plate_diagnostic_crop_xyxy": [x1, y1, x2, y2],
        "plate_mask_shape_diagnostic": shape_metrics,
        "image_space_overlap_diagnostic": image_space_diagnostic,
    }
    for key, path in paths.items():
        result[key] = str(path)
        result[key.replace("_path", "_sha256")] = sha256_file(path)
    return result


def _save_plate_baseline_contact_sheet(run_dir: Path, records: dict) -> dict | None:
    baseline = sorted(
        (record for record in records.values()
         if record.get("visual_condition") == "baseline"
         and record.get("plate_gt_bbox_crop_annotated_path")),
        key=lambda item: int(item["layout_id"]),
    )
    if not baseline:
        return None
    panel_width, panel_height = 340, 380
    sheet = Image.new("RGB", (panel_width * len(baseline), panel_height), "black")
    for index, record in enumerate(baseline):
        plate = next(item for item in record["objects"]
                     if item["scene_object_id"] == "plate")
        with Image.open(record["plate_gt_bbox_crop_annotated_path"]) as source:
            crop = source.convert("RGB")
            crop.thumbnail((panel_width, 190))
            x = index * panel_width + (panel_width - crop.width) // 2
            sheet.paste(crop, (x, 0))
        draw = ImageDraw.Draw(sheet)
        lines = [
            f"layout={int(record['layout_id']):02d} slot={plate['slot_id']} "
            f"id={plate['segmentation_instance_id']}",
            f"slot_xy={np.round(plate['final_slot_xy'], 4).tolist()}",
            f"bbox={plate['gt_bbox_xyxy']} vis={plate['visible_fraction']:.3f}",
            f"nominal={np.round(plate['nominal_layout_position'], 4).tolist()}",
            f"spawn={np.round(plate['initial_spawn_position'], 4).tolist()}",
            f"stable={np.round(plate['stabilized_position'], 4).tolist()}",
            f"quat={np.round(plate['stabilized_orientation'], 3).tolist()}",
            f"mask={record['plate_mask_shape_diagnostic']['mask_bbox_width_px']}x"
            f"{record['plate_mask_shape_diagnostic']['mask_bbox_height_px']} "
            f"aspect={record['plate_mask_shape_diagnostic']['mask_axis_aligned_aspect_ratio']:.3f}",
            f"pca={record['plate_mask_shape_diagnostic']['mask_pca_elongation_ratio']:.3f} "
            f"cc={record['plate_mask_shape_diagnostic']['mask_connected_component_count']}",
            f"plate_other_overlap_count="
            f"{record['image_space_overlap_diagnostic']['plate_other_overlapping_bbox_count']}",
        ]
        draw.multiline_text((index * panel_width + 4, 194), "\n".join(lines),
                            fill="white", spacing=2)
    path = (run_dir / "diagnostics" / "plate_geometry" /
            "plate_baseline_contact_sheet.png")
    _save_pil_png_atomic(path, sheet)
    return {
        "plate_baseline_contact_sheet_path": str(path),
        "plate_baseline_contact_sheet_sha256": sha256_file(path),
        "plate_baseline_contact_sheet_panel_count": len(baseline),
    }


def _xy_error_m(left, right) -> float:
    return float(np.linalg.norm(
        np.asarray(left, dtype=float)[:2] - np.asarray(right, dtype=float)[:2]))


def _slot_immediate_write_errors(trace: dict) -> list[str]:
    errors = []
    prephysics_checks = (
        "config_vs_resolved_xy_error_m",
        "resolved_vs_nominal_xy_error_m",
        "nominal_vs_pose_write_xy_error_m",
    )
    if any(float(trace[key]) > SLOT_PREPHYSICS_XY_TOLERANCE_M
           for key in prephysics_checks):
        errors.append(
            "SLOT_COORDINATE_APPLICATION_MISMATCH:prephysics_xy")
    if (float(trace["pose_write_vs_post_write_raw_physx_position_error_m"])
            > SLOT_POSTWRITE_XY_TOLERANCE_M
            or float(trace[
                "pose_write_vs_post_write_raw_physx_orientation_error_deg"])
            > SLOT_POSTWRITE_ORIENTATION_TOLERANCE_DEG):
        errors.append("PHYSX_ROOT_POSE_WRITE_FAILED")
    if (float(trace["raw_physx_linear_speed_immediately_after_write"]) != 0.0
            or float(trace[
                "raw_physx_angular_speed_immediately_after_write"]) != 0.0):
        errors.append("PHYSX_ROOT_VELOCITY_WRITE_FAILED")
    return errors


def _slot_first_step_errors(trace: dict) -> list[str]:
    errors = []
    first_step_to_write = float(
        trace["pose_write_vs_first_step_raw_physx_xy_error_m"])
    first_step_to_production = float(
        trace["first_step_raw_physx_vs_production_xy_error_m"])
    requested_to_production = float(
        trace["pose_write_vs_production_xy_error_m"])
    if (first_step_to_write > SLOT_FIRST_STEP_REVERSION_DISTANCE_M
            and requested_to_production > SLOT_FIRST_STEP_REVERSION_DISTANCE_M
            and first_step_to_production < first_step_to_write):
        errors.append("FIRST_EXPERIMENTAL_STEP_POSE_REVERSION")
    return errors


def _slot_trace_errors(trace: dict) -> list[str]:
    return _slot_immediate_write_errors(trace) + _slot_first_step_errors(trace)


def _slot_trace_row(scene_spec: dict, object_record: dict) -> dict:
    trace = copy.deepcopy(object_record["slot_coordinate_trace"])
    snapshot_xyz = list(map(float, object_record["stabilized_position"]))
    capture_xyz = list(map(float, object_record["capture_position"]))
    trace.update({
        "scene_id": scene_spec["scene_id"],
        "visual_condition": scene_spec["visual_condition"],
        "snapshot_xyz": snapshot_xyz,
        "capture_xyz": capture_xyz,
        "snapshot_vs_capture_xy_error_m": _xy_error_m(
            snapshot_xyz, capture_xyz),
    })
    trace["validation_errors"] = _slot_trace_errors(trace)
    return trace


def _write_slot_coordinate_trace_artifacts(run_dir: Path, records: dict) -> dict:
    rows = []
    for scene_id in sorted(records):
        record = records[scene_id]
        for object_record in record.get("objects", []):
            if "slot_coordinate_trace" in object_record:
                rows.append(_slot_trace_row(record, object_record))
    json_path = run_dir / "logs" / "slot_coordinate_trace.json"
    csv_path = run_dir / "logs" / "slot_coordinate_trace.csv"
    atomic_write_json(json_path, rows)
    fieldnames = list(rows[0]) if rows else []
    stream = io.StringIO()
    if fieldnames:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: (json.dumps(value, sort_keys=True)
                      if isinstance(value, (dict, list)) else value)
                for key, value in row.items()
            })
    atomic_write_bytes(csv_path, stream.getvalue().encode("utf-8"))
    return {
        "slot_coordinate_trace_json_path": str(json_path),
        "slot_coordinate_trace_csv_path": str(csv_path),
        "slot_coordinate_trace_row_count": len(rows),
        "slot_coordinate_trace_error_count": sum(
            bool(row["validation_errors"]) for row in rows),
    }


def _stabilize_layout(
        *, sim, scene, layout_id: int, resolved_config: dict,
        object_configs: dict, initial_poses: dict, slot_positions: dict,
        physics_dt_sec: float, torch_module, run_dir: Path) -> dict:
    settings = resolved_config["stabilization"]
    duration_sec = float(settings["duration_sec"])
    step_count = _stabilization_step_count(duration_sec, physics_dt_sec)
    reverse_mapping = object_to_slot(resolved_config, layout_id)
    slot_configs = {item["id"]: item for item in resolved_config["slots"]}
    requested = {}

    for object_id, slot_id in reverse_mapping.items():
        nominal_position = layout_object_position(
            slot_positions[slot_id], initial_poses[object_id]["position"])
        nominal_orientation = initial_poses[object_id]["orientation"]
        spawn_offset = initial_spawn_offset_m(resolved_config, object_id)
        initial_spawn_position = initial_spawn_position_m(
            resolved_config, object_id, nominal_position)
        config_slot_xy = list(map(float, resolved_config[
            "slot_coordinate_policy"]["final_slot_positions_xy"][slot_id]))
        resolved_slot_xy = list(map(float, slot_positions[slot_id][:2]))
        requested[object_id] = {
            "slot_id": slot_id,
            "slot_position_before_adjustment": list(map(
                float, slot_configs[slot_id]["position_before_adjustment_xyz"])),
            "slot_position_after_adjustment": list(map(
                float, slot_configs[slot_id]["position_after_adjustment_xyz"])),
            "slot_adjusted": bool(slot_configs[slot_id]["slot_adjusted"]),
            "nominal_position": list(map(float, nominal_position)),
            "nominal_orientation": list(map(float, nominal_orientation)),
            "initial_spawn_offset_m": list(map(float, spawn_offset)),
            "initial_spawn_position": list(map(float, initial_spawn_position)),
            "initial_spawn_orientation": list(map(float, nominal_orientation)),
            "slot_coordinate_trace": {
                "layout_id": int(layout_id),
                "object_id": object_id,
                "assigned_slot_id": slot_id,
                "config_slot_xy": config_slot_xy,
                "resolved_slot_xy": resolved_slot_xy,
                "production_initial_xyz": list(map(
                    float, initial_poses[object_id]["position"])),
                "expected_nominal_xyz": [
                    config_slot_xy[0], config_slot_xy[1],
                    float(initial_poses[object_id]["position"][2]),
                ],
                "actual_nominal_xyz": list(map(float, nominal_position)),
                "initial_spawn_xyz": list(map(float, initial_spawn_position)),
            },
        }
        rigid = scene.rigid_objects[object_configs[object_id]["scene_key"]]
        write_trace = _write_rigid_pose_and_zero_velocity(
            rigid, initial_spawn_position, nominal_orientation, torch_module,
            capture_trace=True)
        trace = requested[object_id]["slot_coordinate_trace"]
        trace.update(write_trace)
        trace.update({
            "config_vs_resolved_xy_error_m": _xy_error_m(
                config_slot_xy, resolved_slot_xy),
            "resolved_vs_nominal_xy_error_m": _xy_error_m(
                resolved_slot_xy, nominal_position),
            "nominal_vs_pose_write_xy_error_m": _xy_error_m(
                nominal_position, write_trace["pose_tensor_xyz_before_write"]),
            "pose_write_vs_post_write_raw_physx_xy_error_m": _xy_error_m(
                write_trace["pose_tensor_xyz_before_write"],
                write_trace["raw_physx_xyz_immediately_after_write"]),
            "pose_write_vs_post_write_raw_physx_position_error_m": float(
                np.linalg.norm(
                    np.asarray(write_trace["pose_tensor_xyz_before_write"])
                    - np.asarray(write_trace[
                        "raw_physx_xyz_immediately_after_write"]))),
            "pose_write_vs_post_write_raw_physx_orientation_error_deg": (
                _quaternion_angle_deg(
                    write_trace["pose_tensor_quaternion_wxyz"],
                    write_trace[
                        "raw_physx_orientation_wxyz_immediately_after_write"])),
            "pose_write_vs_production_xy_error_m": _xy_error_m(
                write_trace["pose_tensor_xyz_before_write"],
                trace["production_initial_xyz"]),
        })

    immediate_errors = {
        object_id: _slot_immediate_write_errors(
            requested[object_id]["slot_coordinate_trace"])
        for object_id in OBJECT_IDS
    }
    if any(immediate_errors.values()):
        diagnostic_path = (
            run_dir / "logs" /
            f"layout_{layout_id:02d}_pose_application_failure.json")
        atomic_write_json(diagnostic_path, {
            "layout_id": int(layout_id),
            "phase": "immediate_raw_physx_post_write",
            "errors": immediate_errors,
            "traces": {
                object_id: requested[object_id]["slot_coordinate_trace"]
                for object_id in OBJECT_IDS
            },
        })
        raise RuntimeError(
            "Q4_LAYOUT_POSE_APPLICATION_FAILED:"
            + json.dumps(immediate_errors, sort_keys=True))

    # Propagate setter changes before reading the S0 pose.
    scene.update(0.0)
    state_samples = {object_id: {} for object_id in OBJECT_IDS}
    s0_states = {}
    for object_id in OBJECT_IDS:
        rigid = scene.rigid_objects[object_configs[object_id]["scene_key"]]
        s0 = _read_rigid_root_state(rigid)
        s0_states[object_id] = s0
        state_samples[object_id]["S0"] = _state_diagnostic(
            s0, requested[object_id]["initial_spawn_position"], s0)

    def capture_checkpoint(label: str) -> None:
        for object_id in OBJECT_IDS:
            rigid = scene.rigid_objects[object_configs[object_id]["scene_key"]]
            state = _read_rigid_root_state(rigid)
            state_samples[object_id][label] = _state_diagnostic(
                state, requested[object_id]["initial_spawn_position"],
                s0_states[object_id])

    def capture_first_step() -> None:
        for object_id in OBJECT_IDS:
            rigid = scene.rigid_objects[object_configs[object_id]["scene_key"]]
            first_step_asset = _read_rigid_root_state(rigid)
            first_step_raw = _read_raw_physx_state(rigid)
            first_step_xyz = first_step_raw["position_xyz"]
            trace = requested[object_id]["slot_coordinate_trace"]
            trace["asset_cache_xyz_after_first_experimental_step"] = (
                first_step_asset["position_xyz"])
            trace["raw_physx_xyz_after_first_experimental_step"] = first_step_xyz
            trace["raw_physx_orientation_wxyz_after_first_experimental_step"] = (
                first_step_raw["orientation_wxyz"])
            trace["pose_write_vs_first_step_raw_physx_xy_error_m"] = _xy_error_m(
                trace["pose_tensor_xyz_before_write"], first_step_xyz)
            trace["first_step_raw_physx_vs_production_xy_error_m"] = _xy_error_m(
                first_step_xyz, trace["production_initial_xyz"])
        first_step_errors = {
            object_id: _slot_first_step_errors(
                requested[object_id]["slot_coordinate_trace"])
            for object_id in OBJECT_IDS
        }
        if any(first_step_errors.values()):
            diagnostic_path = (
                run_dir / "logs" /
                f"layout_{layout_id:02d}_first_step_failure.json")
            atomic_write_json(diagnostic_path, {
                "layout_id": int(layout_id),
                "phase": "first_experimental_step",
                "errors": first_step_errors,
                "traces": {
                    object_id: requested[object_id]["slot_coordinate_trace"]
                    for object_id in OBJECT_IDS
                },
                "automatic_rewrite_performed": False,
            })
            raise RuntimeError(
                "FIRST_EXPERIMENTAL_STEP_POSE_REVERSION:"
                + json.dumps(first_step_errors, sort_keys=True))

    print(
        f"[Q4 Stabilization] START layout={layout_id} "
        f"duration_sec={duration_sec} steps={step_count}",
        flush=True,
    )
    _advance_stabilization(
        sim, scene, layout_id=layout_id, physics_dt_sec=physics_dt_sec,
        step_count=step_count, checkpoint_callback=capture_checkpoint,
        first_step_callback=capture_first_step)
    actual_duration_sec = float(step_count * physics_dt_sec)
    snapshot_created_at_sim_time = _sim_time(sim, actual_duration_sec)

    snapshot_objects = {}
    for object_id in OBJECT_IDS:
        final = state_samples[object_id]["S3"]
        nominal_position = requested[object_id]["nominal_position"]
        nominal_orientation = requested[object_id]["nominal_orientation"]
        initial_spawn_position = requested[object_id]["initial_spawn_position"]
        initial_spawn_orientation = requested[object_id][
            "initial_spawn_orientation"]
        snapshot_objects[object_id] = {
            "object_id": object_id,
            "slot_id": requested[object_id]["slot_id"],
            "slot_position_before_adjustment": requested[object_id][
                "slot_position_before_adjustment"],
            "slot_position_after_adjustment": requested[object_id][
                "slot_position_after_adjustment"],
            "slot_adjusted": requested[object_id]["slot_adjusted"],
            "requested_layout_position": nominal_position,
            "requested_layout_orientation": nominal_orientation,
            "nominal_layout_position": nominal_position,
            "nominal_layout_orientation": nominal_orientation,
            "initial_spawn_offset_m": requested[object_id][
                "initial_spawn_offset_m"],
            "initial_spawn_position": initial_spawn_position,
            "initial_spawn_orientation": initial_spawn_orientation,
            "stabilized_position_xyz": final["position_xyz"],
            "stabilized_orientation_wxyz": final["orientation_wxyz"],
            "final_linear_velocity": final["linear_velocity_xyz"],
            "final_angular_velocity": final["angular_velocity_xyz"],
            "nominal_to_spawn_position_delta_m": float(np.linalg.norm(
                np.asarray(initial_spawn_position)
                - np.asarray(nominal_position))),
            "spawn_to_stabilized_position_delta_m": float(np.linalg.norm(
                np.asarray(final["position_xyz"])
                - np.asarray(initial_spawn_position))),
            "spawn_to_stabilized_orientation_delta_deg": (
                _quaternion_angle_deg(
                    final["orientation_wxyz"], initial_spawn_orientation)),
            "nominal_to_stabilized_position_delta_m": float(np.linalg.norm(
                np.asarray(final["position_xyz"])
                - np.asarray(nominal_position))),
            "nominal_to_stabilized_orientation_delta_deg": (
                _quaternion_angle_deg(
                    final["orientation_wxyz"], nominal_orientation)),
            "requested_to_stabilized_position_delta_m": float(np.linalg.norm(
                np.asarray(final["position_xyz"]) - np.asarray(nominal_position))),
            "requested_to_stabilized_orientation_delta_deg": (
                _quaternion_angle_deg(
                    final["orientation_wxyz"], nominal_orientation)),
            "stabilization_duration_sec": actual_duration_sec,
            "stabilization_step_count": step_count,
            "state_samples": state_samples[object_id],
            "slot_coordinate_trace": requested[object_id][
                "slot_coordinate_trace"],
        }
        trace = snapshot_objects[object_id]["slot_coordinate_trace"]
        trace["stabilized_xyz"] = final["position_xyz"]
        marker = ("[Q4 L00 Pose Trace]" if int(layout_id) == 0
                  else "[Q4 Layout Pose Trace]")
        print(
            f"{marker} "
            f"layout={layout_id} object={object_id} slot={trace['assigned_slot_id']} "
            f"requested_xy={trace['pose_tensor_xyz_before_write'][:2]} "
            f"raw_physx_pre_write_xy="
            f"{trace['raw_physx_xyz_immediately_before_write'][:2]} "
            f"raw_physx_post_write_xy="
            f"{trace['raw_physx_xyz_immediately_after_write'][:2]} "
            f"raw_physx_first_step_xy="
            f"{trace['raw_physx_xyz_after_first_experimental_step'][:2]} "
            f"stabilized_xy={trace['stabilized_xyz'][:2]}",
            flush=True,
        )
    snapshot_seed_hash = sha256_json({
        "layout_id": int(layout_id),
        "objects": snapshot_objects,
    })
    snapshot_id = (
        f"Q4__L{layout_id:02d}__STABILIZED__{snapshot_seed_hash[:12]}")
    for item in snapshot_objects.values():
        item["snapshot_id"] = snapshot_id
    snapshot_hash = sha256_json({
        "layout_id": int(layout_id),
        "objects": snapshot_objects,
    })
    result = {
        "layout_id": int(layout_id),
        "snapshot_id": snapshot_id,
        "snapshot_hash": snapshot_hash,
        "snapshot_created_at_sim_time": snapshot_created_at_sim_time,
        "requested_stabilization_duration_sec": duration_sec,
        "physics_dt_sec": float(physics_dt_sec),
        "stabilization_step_count": step_count,
        "actual_stabilization_duration_sec": actual_duration_sec,
        "stabilized_pose_source": (
            "RigidObject.data.root_state_w after scene.update(physics_dt)"),
        "objects": snapshot_objects,
    }
    snapshot_path = run_dir / "logs" / f"layout_{layout_id:02d}_stabilization.json"
    atomic_write_json(snapshot_path, result)
    result["snapshot_path"] = str(snapshot_path)
    result["snapshot_file_sha256"] = sha256_file(snapshot_path)
    print(
        f"[Q4 Stabilization] END layout={layout_id} "
        f"actual_duration_sec={actual_duration_sec}",
        flush=True,
    )
    return result


def _restore_layout_snapshot(
        snapshot: dict, *, scene, object_configs: dict, torch_module) -> None:
    for object_id in OBJECT_IDS:
        item = snapshot["objects"][object_id]
        rigid = scene.rigid_objects[object_configs[object_id]["scene_key"]]
        _write_rigid_pose_and_zero_velocity(
            rigid,
            item["stabilized_position_xyz"],
            item["stabilized_orientation_wxyz"],
            torch_module,
        )


def _stabilization_scene_summaries(objects: list[dict]) -> tuple[dict, dict, dict]:
    requested = {
        item["scene_object_id"]: item[
            "requested_to_stabilized_position_delta_m"]
        for item in objects
    }
    capture = {
        item["scene_object_id"]: item["snapshot_to_capture_position_delta_m"]
        for item in objects
    }
    velocities = {}
    for item in objects:
        linear = item["final_stabilization_linear_velocity_mps"]
        angular = item["final_stabilization_angular_velocity_radps"]
        velocities[item["scene_object_id"]] = {
            "linear_velocity_xyz_mps": linear,
            "linear_speed_mps": float(np.linalg.norm(linear)),
            "angular_velocity_xyz_radps": angular,
            "angular_speed_radps": float(np.linalg.norm(angular)),
        }
    return (
        _summary(requested, "drift_m"),
        _summary(capture, "drift_m"),
        {
            "by_object": velocities,
            "maximum_linear_speed_mps": max(
                (item["linear_speed_mps"] for item in velocities.values()),
                default=None),
            "maximum_angular_speed_radps": max(
                (item["angular_speed_radps"] for item in velocities.values()),
                default=None),
            "velocity_threshold_applied": False,
        },
    )


def _connect_production_app_launcher():
    """Expose the installed SimulationApp API before importing AppLauncher."""
    if ISAAC_SIM_PATH is None or not ISAAC_SIM_PATH.is_dir():
        raise RuntimeError(
            "Q4_ISAAC_SIM_ROOT_MISSING: set MOVEIT2_SEMANTIC_CONTRACT_ISAAC_SIM_ROOT, "
            "ISAACSIM_PATH, or ISAAC_SIM_ROOT to the Isaac Sim installation")
    simulation_app_path = ISAAC_SIM_PATH / "exts" / "isaacsim.simulation_app"
    bootstrap_paths = (
        simulation_app_path,
        ISAAC_SIM_PATH / "exts" / "isaacsim.core.nodes",
        ISAAC_SIM_PATH / "kit" / "kernel" / "py",
    )
    for path in bootstrap_paths:
        path_text = str(path)
        if path_text not in sys.path:
            sys.path.insert(0, path_text)

    isaacsim = importlib.import_module("isaacsim")
    simulation_app_module = importlib.import_module("isaacsim.simulation_app")
    isaacsim.SimulationApp = simulation_app_module.SimulationApp
    isaacsim.__file__ = str(simulation_app_path / "isaacsim" / "__init__.py")

    from isaaclab.app import AppLauncher

    return AppLauncher


def _max_scenes_argument(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("--max-scenes must be an integer") from exc
    if not 1 <= parsed <= MAX_CAPTURE_SCENES:
        raise argparse.ArgumentTypeError(
            f"--max-scenes must be between 1 and {MAX_CAPTURE_SCENES}")
    return parsed


def _capture_scene_plan(
        config: dict, max_scenes: int | None,
        condition: str | None = None) -> list[dict]:
    plan = build_scene_plan(config)
    if condition is not None:
        configured = {
            item["id"] for item in config.get("visual_conditions", [])}
        if condition not in configured:
            raise ValueError(f"unknown Q4 visual condition filter: {condition}")
        plan = [
            item for item in plan if item["visual_condition"] == condition]
    if max_scenes is None:
        return plan
    if not 1 <= int(max_scenes) <= len(plan):
        raise ValueError(f"max_scenes must be between 1 and {len(plan)}")
    return plan[:int(max_scenes)]


def _build_parser(app_launcher_class):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default=str(SCRIPT_DIR / "configs" / "q4_output_reproducibility.yaml"))
    parser.add_argument("--output-root")
    parser.add_argument("--run-id")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--max-scenes", type=_max_scenes_argument, default=None,
        help="capture only the deterministic first N scenes (1-25)")
    parser.add_argument(
        "--condition", choices=CONDITION_IDS, default=None,
        help="diagnostic filter for one configured visual condition")
    app_launcher_class.add_app_launcher_args(parser)
    return parser


def _run_capture(args) -> None:
    source_config = load_config(args.config)
    seed = int(source_config["experiment"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    os.environ["TASK_DIFFICULTY"] = "HARD"

    # Isaac imports must happen after SimulationApp creation.
    import omni.replicator.core as rep
    import torch
    import isaaclab.sim as sim_utils
    from isaaclab.scene import InteractiveScene
    from isaacsim.core.utils.semantics import add_update_semantics
    from pxr import Gf, Usd, UsdGeom
    # Reseed before vlm_cfg generates production Q3 initial positions.
    random.seed(seed)
    np.random.seed(seed)
    from vlm_cfg import Q3_SceneCfg

    run_id = args.run_id or datetime.now().strftime("q4_%Y%m%d_%H%M%S_%f")
    output_root = Path(args.output_root or source_config["experiment"]["output_root"])
    run_dir = output_root / run_id
    if run_dir.exists() and not (args.resume or args.overwrite or source_config["experiment"]["resume"]):
        raise FileExistsError(f"run directory exists without resume/overwrite: {run_dir}")
    for directory in (
            "frames", "depth", "segmentation", "gt_bbox", "diagnostics", "logs",
            "inference_artifacts", "analysis"):
        (run_dir / directory).mkdir(parents=True, exist_ok=True)

    print_design(source_config)
    print("[Q4 Stabilization Design]", flush=True)
    print(f"layouts={len(source_config['layouts'])}", flush=True)
    print("stabilization_once_per_layout=true", flush=True)
    print(
        f"stabilization_duration_sec="
        f"{float(source_config['stabilization']['duration_sec'])}",
        flush=True,
    )
    print(
        f"scheduled_stabilization_sequences={len(source_config['layouts'])}",
        flush=True,
    )
    sim = sim_utils.SimulationContext(
        sim_utils.SimulationCfg(device="cpu", use_fabric=False, render_interval=1))
    physx_sync_settings = _configure_physx_update_to_usd(sim)
    physics_dt_sec = float(sim.get_physics_dt())
    q4_scene_config = Q3_SceneCfg()
    # Record the Right camera's current pose for each Q4 condition.
    q4_scene_config.camera_right.update_latest_camera_pose = True
    scene = InteractiveScene(q4_scene_config)
    sim.reset()
    # Warm up Replicator/Hydra after attaching annotators.
    render_product, annotators = _create_annotator_bundle(
        rep, source_config["camera"]["prim_path"],
        tuple(source_config["camera"]["resolution"]))
    for _ in range(5):
        sim.step(render=True)
        scene.update(physics_dt_sec)

    object_configs = {item["id"]: item for item in source_config["objects"]}
    initial_poses = {}
    for object_id, item in object_configs.items():
        pose = _as_numpy(scene.rigid_objects[item["scene_key"]].data.root_pose_w[0])
        initial_poses[object_id] = {
            "position": pose[:3].astype(float).tolist(),
            "orientation": pose[3:7].astype(float).tolist(),
        }
        semantic_prim_path = item.get("semantic_prim_path", item["prim_path"])
        semantic_prim = sim.stage.GetPrimAtPath(semantic_prim_path)
        if not semantic_prim or not semantic_prim.IsValid():
            raise RuntimeError(
                f"Q4_SEMANTIC_PRIM_NOT_FOUND:{object_id}:{semantic_prim_path}")
        add_update_semantics(
            semantic_prim,
            f"{OBJECT_SEMANTIC_PREFIX}{object_id}", "class")

    try:
        bootstrap_summary = _run_startup_physics_bootstrap(
            sim=sim,
            scene=scene,
            object_configs=object_configs,
            production_poses=initial_poses,
            settings=source_config["startup_physics_bootstrap"],
            physics_dt_sec=physics_dt_sec,
            run_dir=run_dir,
            stage=sim.stage,
            Usd=Usd,
            UsdGeom=UsdGeom,
            Gf=Gf,
        )
    except Exception:
        trace_path = run_dir / "logs" / "physics_bootstrap_trace.json"
        trace_summary = (
            json.loads(trace_path.read_text(encoding="utf-8"))["summary"]
            if trace_path.is_file() else {
                "startup_physics_bootstrap_enabled": True,
                "bootstrap_completed": False,
                "bootstrap_failure_code": "BOOTSTRAP_TRACE_UNAVAILABLE",
            })
        atomic_write_json(run_dir / "run_metadata.json", {
            "run_id": run_id,
            "schema_version": source_config["experiment"]["schema_version"],
            **trace_summary,
            "first_experimental_step_reversion_count": 0,
            "capture_body_complete": False,
            "created_at": utc_now_iso(),
        })
        raise
    # Preserve the settled production support Z and orientation for all layouts.
    for object_id, item in object_configs.items():
        raw = _read_raw_physx_state(
            scene.rigid_objects[item["scene_key"]])
        initial_poses[object_id] = {
            "position": raw["position_xyz"],
            "orientation": raw["orientation_wxyz"],
        }

    resolved_config = resolve_runtime_slots(copy.deepcopy(source_config), initial_poses)
    look_at = resolved_slot_center(
        resolved_config, position_field="position_before_adjustment_xyz")
    resolved_config["camera"]["resolved_look_at_target"] = look_at
    camera = scene.sensors["camera_right"]
    baseline_position = _as_numpy(camera.data.pos_w[0]).astype(float).tolist()
    baseline_orientation_world = _as_numpy(camera.data.quat_w_world[0]).astype(float).tolist()
    baseline_orientation_ros = _as_numpy(camera.data.quat_w_ros[0]).astype(float).tolist()
    baseline_intrinsic_matrix = _as_numpy(
        camera.data.intrinsic_matrices[0]).astype(float).tolist()
    resolved_config["camera"]["baseline_position"] = baseline_position
    resolved_config["camera"]["baseline_orientation"] = baseline_orientation_ros
    resolved_config["camera"]["baseline_world_orientation"] = baseline_orientation_world
    resolved_config["camera"]["intrinsics"].update({
        "fx_px": baseline_intrinsic_matrix[0][0],
        "fy_px": baseline_intrinsic_matrix[1][1],
        "cx_px": baseline_intrinsic_matrix[0][2],
        "cy_px": baseline_intrinsic_matrix[1][2],
        "matrix": baseline_intrinsic_matrix,
    })
    selected_lights = resolved_config["lighting"].get("selected_light_prims", [])
    light_states = _discover_mutable_lights(sim.stage, selected_lights)
    resolved_config["lighting"]["resolved_light_states"] = copy.deepcopy(light_states)
    scene_plan = _capture_scene_plan(
        resolved_config, args.max_scenes, args.condition)
    scheduled_for_plan = _scheduled_stabilization_sequences(scene_plan)
    resolved_config["experiment"]["capture_max_scenes"] = args.max_scenes
    resolved_config["experiment"]["capture_condition_filter"] = args.condition
    resolved_config["experiment"]["planned_scene_count"] = len(scene_plan)
    resolved_config["experiment"]["scheduled_stabilization_sequences"] = len(
        resolved_config["layouts"])
    resolved_config["experiment"][
        "planned_stabilization_sequences"] = scheduled_for_plan
    resolved_config["runtime"] = {
        **physx_sync_settings,
        **bootstrap_summary,
        "physics_dt_sec": physics_dt_sec,
        "stabilization_steps_per_layout": _stabilization_step_count(
            float(resolved_config["stabilization"]["duration_sec"]),
            physics_dt_sec,
        ),
    }
    dump_yaml_atomic(run_dir / "config_snapshot.yaml", resolved_config)
    config_hash = sha256_file(run_dir / "config_snapshot.yaml")

    all_layout_assignment = _all_layout_assignment_validation(resolved_config)
    all_layout_assignment_path = run_dir / "logs" / "all_layout_assignment_validation.json"
    atomic_write_json(all_layout_assignment_path, all_layout_assignment)
    all_layout_assignment_sha256 = sha256_file(all_layout_assignment_path)

    target_prim_paths = {
        object_id: item.get("semantic_prim_path", item["prim_path"])
        for object_id, item in object_configs.items()
    }

    manifest_path = run_dir / "capture_manifest.jsonl"
    existing = {item["scene_id"]: item for item in load_jsonl(manifest_path)}
    records = dict(existing)
    slot_positions = {item["id"]: item["position_xyz"] for item in resolved_config["slots"]}
    settle_frames = int(resolved_config["capture"]["settle_render_frames"])
    width, height = map(int, resolved_config["camera"]["resolution"])
    previous_freshness_state = None
    layout_snapshots = {}
    completed_stabilization_sequences = 0

    try:
        for scene_spec in scene_plan:
            identifier = scene_spec["scene_id"]
            if (not args.overwrite and identifier in existing
                    and _resume_scene_valid(existing[identifier], config_hash)):
                print(f"[Q4 Capture] resume skip {identifier}")
                continue
            layout_id = scene_spec["layout_id"]
            condition = scene_spec["visual_condition"]
            reverse_mapping = object_to_slot(resolved_config, layout_id)
            errors = []
            status = "valid"
            if layout_id not in layout_snapshots:
                layout_snapshots[layout_id] = _stabilize_layout(
                    sim=sim,
                    scene=scene,
                    layout_id=layout_id,
                    resolved_config=resolved_config,
                    object_configs=object_configs,
                    initial_poses=initial_poses,
                    slot_positions=slot_positions,
                    physics_dt_sec=physics_dt_sec,
                    torch_module=torch,
                    run_dir=run_dir,
                )
                completed_stabilization_sequences += 1
            layout_snapshot = layout_snapshots[layout_id]
            _restore_layout_snapshot(
                layout_snapshot,
                scene=scene,
                object_configs=object_configs,
                torch_module=torch,
            )

            condition_state = camera_condition_state(
                baseline_position, look_at, condition,
                yaw_orbit_deg=resolved_config["camera"]["yaw_orbit_deg"],
                elevated_delta_z_m=resolved_config["camera"]["elevated_delta_z_m"],
            )
            camera_configured = True
            camera_validation = None
            try:
                _configure_camera(
                    camera, condition, condition_state,
                    baseline_orientation_world, torch)
            except Exception as exc:
                camera_configured = False
                errors.append(
                    f"CAMERA_CONFIGURATION_FAILED:{type(exc).__name__}:{exc}")

            light_available = True
            if condition == "low_illumination" and not light_states:
                light_available = False
                errors.append("LIGHT_CONTROL_UNAVAILABLE:no mutable UsdLux intensity")
                applied_lights = []
            else:
                try:
                    applied_lights = _set_light_scale(
                        sim.stage, light_states, condition_state["light_scale"])
                except Exception as exc:
                    light_available = False
                    errors.append(str(exc))
                    applied_lights = []

            # Propagate the restored snapshot and visual condition.
            sim.step(render=True)
            scene.update(physics_dt_sec)
            if camera_configured:
                try:
                    camera.update(0.0, force_recompute=True)
                    commanded_camera_position = _as_numpy(
                        camera.data.pos_w[0]).astype(float).tolist()
                    commanded_camera_orientation = _as_numpy(
                        camera.data.quat_w_world[0]).astype(float).tolist()
                    camera_validation = _camera_pose_validation(
                        condition_state["position"], look_at,
                        commanded_camera_position, commanded_camera_orientation,
                        requested_world_orientation=(
                            baseline_orientation_world
                            if condition in ("baseline", "low_illumination") else None))
                    if not camera_validation["valid"]:
                        raise RuntimeError(
                            "POSE_MISMATCH:" + json.dumps(
                                camera_validation, sort_keys=True))
                except Exception as exc:
                    camera_configured = False
                    errors.append(
                        f"CAMERA_CONFIGURATION_FAILED:{type(exc).__name__}:{exc}")

            rgb_path = run_dir / "frames" / f"layout_{layout_id:02d}__{condition}__right.png"
            depth_path = run_dir / "depth" / f"layout_{layout_id:02d}__{condition}__right.npy"
            segmentation_path = run_dir / "segmentation" / f"layout_{layout_id:02d}__{condition}.npy"
            instance_info_path = run_dir / "segmentation" / f"layout_{layout_id:02d}__{condition}__info.json"
            bbox_path = run_dir / "gt_bbox" / f"layout_{layout_id:02d}__{condition}.json"
            bbox_info_path = run_dir / "gt_bbox" / f"layout_{layout_id:02d}__{condition}__info.json"

            for _ in range(settle_frames):
                sim.step(render=True)
                scene.update(physics_dt_sec)
            try:
                readiness_result = _wait_for_annotator_payloads(
                    sim, annotators, target_prim_paths,
                    scene=scene, physics_dt_sec=physics_dt_sec)
            except AnnotatorDataNotReady as exc:
                print(
                    f"[Q4 Capture] ANNOTATOR_DATA_NOT_READY scene={identifier} "
                    f"additional_readiness_frames={exc.additional_frames} "
                    f"readiness={exc.readiness} summaries={exc.summaries}",
                    flush=True,
                )
                raise
            except InstanceMappingNotReady as exc:
                metadata_paths = _save_metadata_artifacts(
                    instance_info_path, bbox_info_path, exc.payloads)
                print(
                    f"[Q4 Capture] INSTANCE_MAPPING_NOT_READY scene={identifier} "
                    f"additional_readiness_frames={exc.additional_frames} "
                    f"mapping={exc.result} metadata_paths={metadata_paths}",
                    flush=True,
                )
                raise
            payloads = readiness_result["payloads"]
            instance_mapping = readiness_result["instance_mapping"]
            rgb_payload = payloads["rgb"]
            rgb_raw = rgb_payload.get("data", rgb_payload) if isinstance(rgb_payload, dict) else rgb_payload
            rgb = _as_numpy(rgb_raw)
            rgb_raw_payload_shape = list(rgb.shape)
            rgb = rgb[..., :3].astype(np.uint8)
            depth_payload = payloads["depth"]
            depth_raw = depth_payload.get("data", depth_payload) if isinstance(depth_payload, dict) else depth_payload
            depth = _as_numpy(depth_raw)
            depth = np.squeeze(depth).astype(np.float32)
            bbox_payload = payloads["bbox"]
            instance_payload = payloads["instance"]
            bboxes = _parse_bbox_annotator(bbox_payload, target_prim_paths)
            instance_observations = instance_mapping["objects"]
            payload_freshness = _payload_freshness_record(
                payloads, bboxes, instance_mapping)
            print(
                f"[Q4 Capture] annotators_ready scene={identifier} "
                f"settle_render_frames={settle_frames} "
                f"additional_readiness_frames="
                f"{readiness_result['additional_readiness_frames']} "
                f"readiness={readiness_result['readiness']}",
                flush=True,
            )

            _save_png_atomic(rgb_path, rgb)
            _save_npy_atomic(depth_path, depth)
            instance_data = _as_numpy(instance_payload.get("data", instance_payload))
            _save_npy_atomic(segmentation_path, instance_data)
            instance_plane = (instance_data[..., 0]
                              if instance_data.ndim == 3 else instance_data)
            metadata_paths = _save_metadata_artifacts(
                instance_info_path, bbox_info_path, payloads)

            actual_camera_position = _as_numpy(camera.data.pos_w[0]).astype(float).tolist()
            actual_camera_world = _as_numpy(camera.data.quat_w_world[0]).astype(float).tolist()
            actual_camera_ros = _as_numpy(camera.data.quat_w_ros[0]).astype(float).tolist()
            intrinsic_matrix = _as_numpy(camera.data.intrinsic_matrices[0]).astype(float).tolist()
            current_intrinsics = {
                **resolved_config["camera"]["intrinsics"],
                "fx_px": intrinsic_matrix[0][0],
                "fy_px": intrinsic_matrix[1][1],
                "cx_px": intrinsic_matrix[0][2],
                "cy_px": intrinsic_matrix[1][2],
                "matrix": intrinsic_matrix,
            }

            bbox_cache = UsdGeom.BBoxCache(
                Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
            objects = []
            for object_id in OBJECT_IDS:
                item = object_configs[object_id]
                rigid = scene.rigid_objects[item["scene_key"]]
                capture_state = _read_rigid_root_state(rigid)
                capture_position = capture_state["position_xyz"]
                capture_orientation = capture_state["orientation_wxyz"]
                stabilized = layout_snapshot["objects"][object_id]
                stabilized_position = stabilized["stabilized_position_xyz"]
                stabilized_orientation = stabilized["stabilized_orientation_wxyz"]
                snapshot_position_delta = float(np.linalg.norm(
                    np.asarray(capture_position) - np.asarray(stabilized_position)))
                snapshot_orientation_delta = _quaternion_angle_deg(
                    capture_orientation, stabilized_orientation)
                prim = sim.stage.GetPrimAtPath(item["prim_path"])
                world_range = bbox_cache.ComputeWorldBound(prim).ComputeAlignedRange()
                centroid = list(map(float, world_range.GetMidpoint()))
                mesh_diagnostic = _mesh_vertex_mean_world(
                    prim, Usd=Usd, UsdGeom=UsdGeom, Gf=Gf)
                bbox_meta = bboxes.get(object_id, {})
                bbox = bbox_meta.get("gt_bbox_xyxy")
                area = float(bbox_meta.get("gt_bbox_area_px", 0.0))
                instance_observation = instance_observations.get(object_id, {})
                visible_fraction = instance_observation.get("bbox_instance_coverage")
                instance_id = instance_observation.get("segmentation_instance_id")
                mask_pixel_count = (
                    int(np.count_nonzero(instance_plane == int(instance_id)))
                    if instance_id is not None else 0)
                bbox_image_metrics = _bbox_image_metrics(
                    bbox, image_size=(width, height))
                overlap_ratios = {}
                if bbox:
                    for other_id, other_meta in bboxes.items():
                        if other_id != object_id and other_meta.get("gt_bbox_xyxy"):
                            overlap_ratios[other_id] = bbox_intersection(
                                bbox, other_meta["gt_bbox_xyxy"]) / max(area, 1.0)
                projected_pixel = world_to_pixel(
                    centroid, actual_camera_position, actual_camera_ros,
                    current_intrinsics,
                    pitch_correction_deg=resolved_config["camera"][
                        "production_pitch_correction_deg"],
                    image_size=(width, height),
                )
                crop_diagnostic = None
                crop_coverage = None
                if projected_pixel is not None:
                    crop_diagnostic = fixed_crop_bounds(
                        projected_pixel, (width, height),
                        int(resolved_config["upright"]["crop_half_size_px"]),
                        int(resolved_config["upright"]["minimum_raw_crop_size_px"]),
                    )
                    if bbox and area > 0:
                        crop_coverage = bbox_intersection(
                            bbox, crop_diagnostic["clipped_crop_bounds"]) / area
                mesh_mean = mesh_diagnostic.get("mesh_vertex_mean_world")
                centroid_mesh_distance = (
                    float(np.linalg.norm(np.asarray(centroid) - np.asarray(mesh_mean)))
                    if mesh_mean is not None else None)
                objects.append({
                    "scene_object_id": object_id,
                    "prim_path": item["prim_path"],
                    "semantic_prim_path": item.get(
                        "semantic_prim_path", item["prim_path"]),
                    "slot_id": reverse_mapping[object_id],
                    "slot_position_before_adjustment": stabilized[
                        "slot_position_before_adjustment"],
                    "slot_position_after_adjustment": stabilized[
                        "slot_position_after_adjustment"],
                    "final_slot_xy": stabilized[
                        "slot_position_after_adjustment"][:2],
                    "slot_adjusted": stabilized["slot_adjusted"],
                    "world_position": capture_position,
                    "world_orientation": capture_orientation,
                    "desired_world_position": stabilized[
                        "requested_layout_position"],
                    "placement_position_error_m": snapshot_position_delta,
                    "requested_layout_position": stabilized[
                        "requested_layout_position"],
                    "requested_layout_orientation": stabilized[
                        "requested_layout_orientation"],
                    "nominal_layout_position": stabilized[
                        "nominal_layout_position"],
                    "nominal_layout_orientation": stabilized[
                        "nominal_layout_orientation"],
                    "initial_spawn_offset_m": stabilized[
                        "initial_spawn_offset_m"],
                    "initial_spawn_position": stabilized[
                        "initial_spawn_position"],
                    "initial_spawn_orientation": stabilized[
                        "initial_spawn_orientation"],
                    "stabilized_position": stabilized_position,
                    "stabilized_orientation": stabilized_orientation,
                    "nominal_to_spawn_position_delta_m": stabilized[
                        "nominal_to_spawn_position_delta_m"],
                    "spawn_to_stabilized_position_delta_m": stabilized[
                        "spawn_to_stabilized_position_delta_m"],
                    "spawn_to_stabilized_orientation_delta_deg": stabilized[
                        "spawn_to_stabilized_orientation_delta_deg"],
                    "nominal_to_stabilized_position_delta_m": stabilized[
                        "nominal_to_stabilized_position_delta_m"],
                    "nominal_to_stabilized_orientation_delta_deg": stabilized[
                        "nominal_to_stabilized_orientation_delta_deg"],
                    "requested_to_stabilized_position_delta_m": stabilized[
                        "requested_to_stabilized_position_delta_m"],
                    "requested_to_stabilized_orientation_delta_deg": stabilized[
                        "requested_to_stabilized_orientation_delta_deg"],
                    "final_stabilization_linear_velocity_mps": stabilized[
                        "final_linear_velocity"],
                    "final_stabilization_angular_velocity_radps": stabilized[
                        "final_angular_velocity"],
                    "final_linear_velocity_mps": stabilized[
                        "final_linear_velocity"],
                    "final_angular_velocity_radps": stabilized[
                        "final_angular_velocity"],
                    "stabilization_duration_sec": stabilized[
                        "stabilization_duration_sec"],
                    "stabilization_step_count": stabilized[
                        "stabilization_step_count"],
                    "snapshot_id": stabilized["snapshot_id"],
                    "capture_position": capture_position,
                    "capture_orientation": capture_orientation,
                    "capture_linear_velocity_mps": capture_state[
                        "linear_velocity_xyz"],
                    "capture_angular_velocity_radps": capture_state[
                        "angular_velocity_xyz"],
                    "snapshot_to_capture_position_delta_m": snapshot_position_delta,
                    "snapshot_to_capture_orientation_delta_deg": (
                        snapshot_orientation_delta),
                    "stabilization_state_samples": stabilized["state_samples"],
                    "slot_coordinate_trace": copy.deepcopy(stabilized[
                        "slot_coordinate_trace"]),
                    "gt_centroid_world": centroid,
                    "gt_centroid_semantics": "world_axis_aligned_bounding_box_center",
                    "mesh_vertex_mean_world": mesh_mean,
                    "gt_centroid_to_mesh_vertex_mean_distance_m": centroid_mesh_distance,
                    "gt_centroid_diagnostic": (
                        "GT_CENTROID_SEMANTICS_MISMATCH"
                        if centroid_mesh_distance is not None and centroid_mesh_distance > 1e-4
                        else None),
                    "gt_centroid_projected_pixel": list(projected_pixel) if projected_pixel else None,
                    "upright_crop_diagnostic": crop_diagnostic,
                    "upright_crop_bbox_coverage": crop_coverage,
                    **mesh_diagnostic,
                    **bbox_meta,
                    **instance_observation,
                    "visible_fraction": visible_fraction,
                    "mask_pixel_count": mask_pixel_count,
                    **bbox_image_metrics,
                    "bbox_overlap_ratios": overlap_ratios,
                })
            (requested_drift_summary,
             snapshot_drift_summary,
             final_velocity_summary) = _stabilization_scene_summaries(objects)
            scene_geometry_signature = _scene_geometry_signature(
                layout_id, objects, actual_camera_position, actual_camera_world)
            current_freshness_state = {
                "scene_id": identifier,
                "scene_geometry_signature": scene_geometry_signature,
                "light_scale": condition_state["light_scale"],
                "payload": payload_freshness,
            }
            freshness_validation = _compare_scene_freshness(
                previous_freshness_state, current_freshness_state)
            errors.extend(freshness_validation["errors"])
            previous_freshness_state = current_freshness_state
            image_space_diagnostic = _image_space_overlap_diagnostics(objects)
            plate_diagnostics = {}
            if condition == "baseline":
                plate_diagnostics = _save_plate_geometry_diagnostics(
                    run_dir, identifier, rgb, instance_data, objects,
                    margin_px=int(resolved_config["dino"]["bbox_margin_px"]),
                    image_space_diagnostic=image_space_diagnostic,
                )
                errors.extend(plate_diagnostics[
                    "plate_mask_shape_diagnostic"]["visual_gate_errors"])
            errors.extend(_object_visibility_errors(objects, resolved_config))
            errors.extend(_object_placement_errors(objects, resolved_config))
            for item in objects:
                errors.extend(_slot_trace_errors(item["slot_coordinate_trace"]))
            if not all_layout_assignment["latin_square_cycle_valid"]:
                errors.append("LATIN_SQUARE_ASSIGNMENT_INVALID")
            status = _capture_status(
                errors,
                light_available=light_available,
                camera_configured=camera_configured,
            )
            atomic_write_json(bbox_path, {item["scene_object_id"]: item for item in objects})
            overlays = _save_mapping_overlay(run_dir, identifier, rgb, objects)
            record = {
                "run_id": run_id,
                "schema_version": resolved_config["experiment"]["schema_version"],
                "config_hash": config_hash,
                **scene_spec,
                "right_rgb_path": str(rgb_path),
                "right_rgb_sha256": sha256_file(rgb_path),
                "right_depth_path": str(depth_path),
                "right_depth_sha256": sha256_file(depth_path),
                "instance_segmentation_path": str(segmentation_path),
                "instance_segmentation_sha256": sha256_file(segmentation_path),
                "gt_bbox_path": str(bbox_path),
                "gt_bbox_sha256": sha256_file(bbox_path),
                **metadata_paths,
                **overlays,
                **plate_diagnostics,
                "image_space_overlap_diagnostic": image_space_diagnostic,
                "instance_mapping_status": instance_mapping["status"],
                "all_instance_ids": instance_mapping["all_instance_ids"],
                "target_instance_ids": instance_mapping["target_instance_ids"],
                "unused_instance_ids": instance_mapping["unused_instance_ids"],
                "unused_instance_labels": instance_mapping["unused_instance_labels"],
                "robot_instance_present": instance_mapping["robot_instance_present"],
                "robot_bbox_present": instance_mapping["robot_bbox_present"],
                "background_instance_id": instance_mapping["background_instance_id"],
                "bbox_primpath_alignment": instance_mapping[
                    "bbox_primpath_alignment"],
                "direct_instance_path_mapping": instance_mapping[
                    "direct_instance_path_mapping"],
                "collision_validation_mode": "not_evaluated",
                "aabb_validation_enabled": False,
                "startup_physics_bootstrap_summary": copy.deepcopy(
                    bootstrap_summary),
                "startup_physics_bootstrap_trace_json_path": str(
                    run_dir / "logs" / "physics_bootstrap_trace.json"),
                "startup_physics_bootstrap_trace_csv_path": str(
                    run_dir / "logs" / "physics_bootstrap_trace.csv"),
                "layout_stabilization_snapshot_id": layout_snapshot[
                    "snapshot_id"],
                "layout_stabilization_snapshot_hash": layout_snapshot[
                    "snapshot_hash"],
                "layout_stabilization_snapshot_path": layout_snapshot[
                    "snapshot_path"],
                "layout_stabilization_snapshot_file_sha256": layout_snapshot[
                    "snapshot_file_sha256"],
                "stabilization_duration_sec": layout_snapshot[
                    "actual_stabilization_duration_sec"],
                "requested_stabilization_duration_sec": layout_snapshot[
                    "requested_stabilization_duration_sec"],
                "stabilization_step_count": layout_snapshot[
                    "stabilization_step_count"],
                "stabilized_pose_source": layout_snapshot[
                    "stabilized_pose_source"],
                "requested_to_stabilized_drift_summary": (
                    requested_drift_summary),
                "snapshot_to_capture_drift_summary": snapshot_drift_summary,
                "stabilization_final_velocity_summary": final_velocity_summary,
                "snapshot_to_capture_position_tolerance_m": float(
                    resolved_config["capture"][
                        "maximum_settle_position_error_m"]),
                "physx_update_to_usd": physx_sync_settings[
                    "physx_update_to_usd_after"],
                "all_layout_assignment_validation_path": str(
                    all_layout_assignment_path),
                "all_layout_assignment_validation_sha256": (
                    all_layout_assignment_sha256),
                "gt_centroid_semantics_mismatch_count": sum(
                    item.get("gt_centroid_diagnostic") == "GT_CENTROID_SEMANTICS_MISMATCH"
                    for item in objects),
                "camera_prim_path": resolved_config["camera"]["prim_path"],
                "camera_world_position": actual_camera_position,
                "camera_world_orientation": actual_camera_world,
                "camera_projection_orientation_wxyz": actual_camera_ros,
                "camera_intrinsics": current_intrinsics,
                "camera_extrinsics": {
                    "position": actual_camera_position,
                    "projection_orientation_wxyz": actual_camera_ros,
                },
                "camera_configuration_validation": camera_validation,
                "production_pitch_correction_deg": resolved_config["camera"]["production_pitch_correction_deg"],
                "look_at_target": look_at,
                "light_prim_states": applied_lights,
                "settle_render_frames": settle_frames,
                "additional_readiness_frames": readiness_result[
                    "additional_readiness_frames"],
                "annotator_first_ready_frame": (
                    settle_frames + readiness_result["first_ready_additional_frame"]),
                "annotator_payload_readiness": readiness_result["readiness"],
                "annotator_payload_summaries": readiness_result["summaries"],
                "annotator_freshness_metadata": payload_freshness["metadata"],
                "scene_geometry_signature": scene_geometry_signature,
                "payload_geometry_signature": payload_freshness[
                    "payload_geometry_signature"],
                "payload_geometry_components": {
                    key: payload_freshness[key]
                    for key in (
                        "depth_sha256", "instance_sha256", "bbox_coordinates",
                        "visible_fraction", "rgb_sha256")
                },
                "annotator_freshness_validation": freshness_validation,
                "rgb_raw_payload_shape": rgb_raw_payload_shape,
                "rgb_saved_image_shape": list(rgb.shape),
                "scene_capture_timestamp": utc_now_iso(),
                "capture_status": status,
                "capture_errors": errors,
                "objects": objects,
            }
            records[identifier] = record
            atomic_write_jsonl(
                manifest_path,
                [records[key] for key in sorted(records)],
            )
            _write_slot_coordinate_trace_artifacts(run_dir, records)
            _set_light_scale(sim.stage, light_states, 1.0)
            camera.set_world_poses(
                np.asarray([baseline_position], dtype=np.float32),
                np.asarray([baseline_orientation_world], dtype=np.float32),
                convention="world")
            print(f"[Q4 Capture] {identifier} status={status}")

        plate_contact_sheet = _save_plate_baseline_contact_sheet(run_dir, records)
        final_light_states = _set_light_scale(sim.stage, light_states, 1.0)
        camera.set_world_poses(
            np.asarray([baseline_position], dtype=np.float32),
            np.asarray([baseline_orientation_world], dtype=np.float32),
            convention="world")
        sim.step(render=True)
        scene.update(physics_dt_sec)
        camera.update(0.0, force_recompute=True)
        final_camera_validation = _camera_pose_validation(
            baseline_position,
            look_at,
            _as_numpy(camera.data.pos_w[0]).astype(float).tolist(),
            _as_numpy(camera.data.quat_w_world[0]).astype(float).tolist(),
            requested_world_orientation=baseline_orientation_world,
        )
        if not final_camera_validation["valid"]:
            raise RuntimeError(
                "FINAL_CAMERA_RESTORE_FAILED:"
                + json.dumps(final_camera_validation, sort_keys=True))

        planned_scene_ids = {item["scene_id"] for item in scene_plan}
        completed_scene_count = sum(
            identifier in records for identifier in planned_scene_ids)
        first_experimental_step_reversion_count = sum(
            "FIRST_EXPERIMENTAL_STEP_POSE_REVERSION" in _slot_trace_errors(
                item["slot_coordinate_trace"])
            for snapshot in layout_snapshots.values()
            for item in snapshot["objects"].values())
        metadata = {
            "run_id": run_id,
            "schema_version": resolved_config["experiment"]["schema_version"],
            "design_counts": design_counts(resolved_config),
            "config_hash": config_hash,
            "max_scenes": args.max_scenes,
            "condition_filter": args.condition,
            "planned_scene_count": len(scene_plan),
            "completed_scene_count": completed_scene_count,
            "capture_record_count": len(records),
            "capture_valid_count": sum(
                record.get("capture_status") == "valid" for record in records.values()),
            "stabilization_mode": resolved_config["stabilization"]["mode"],
            "stabilization_duration_sec": float(
                resolved_config["stabilization"]["duration_sec"]),
            "physics_dt_sec": physics_dt_sec,
            "stabilization_steps_per_layout": _stabilization_step_count(
                float(resolved_config["stabilization"]["duration_sec"]),
                physics_dt_sec),
            "scheduled_stabilization_sequences": len(
                resolved_config["layouts"]),
            "planned_stabilization_sequences": scheduled_for_plan,
            "completed_stabilization_sequences": (
                completed_stabilization_sequences),
            **bootstrap_summary,
            "first_experimental_step_reversion_count": (
                first_experimental_step_reversion_count),
            **physx_sync_settings,
            "light_discovery_count": len(light_states),
            "final_light_restore_states": final_light_states,
            "final_camera_restore_validation": final_camera_validation,
            "collision_validation_mode": "not_evaluated",
            "aabb_validation_enabled": False,
            "plate_surrogate_asset_interpretation": (
                "flattened_beaker_plate; beaker-derived prim names are diagnostic, "
                "not a capture failure"),
            "plate_initial_spawn_offset_m": initial_spawn_offset_m(
                resolved_config, "plate"),
            "initial_spawn_offsets_m": {
                object_id: initial_spawn_offset_m(resolved_config, object_id)
                for object_id in OBJECT_IDS
            },
            "slot_coordinate_policy": copy.deepcopy(
                resolved_config["slot_coordinate_policy"]),
            "resolved_slots": [{
                "slot_id": slot["id"],
                "position_before_adjustment_xyz": slot[
                    "position_before_adjustment_xyz"],
                "position_after_adjustment_xyz": slot[
                    "position_after_adjustment_xyz"],
                "slot_adjusted": slot["slot_adjusted"],
            } for slot in resolved_config["slots"]],
            "plate_baseline_contact_sheet": plate_contact_sheet,
            "all_layout_assignment_validation_path": str(
                all_layout_assignment_path),
            "all_layout_assignment_validation_sha256": (
                all_layout_assignment_sha256),
            "latin_square_cycle_valid": all_layout_assignment[
                "latin_square_cycle_valid"],
            "capture_runtime": "isaacsim_51",
            "created_at": utc_now_iso(),
        }
        atomic_write_json(run_dir / "run_metadata.json", metadata)
    finally:
        _set_light_scale(sim.stage, light_states, 1.0)
    print(
        f"[Q4 Capture] BODY_COMPLETE planned={len(scene_plan)} "
        f"completed={completed_scene_count}",
        flush=True,
    )


def main() -> None:
    AppLauncher = _connect_production_app_launcher()
    parser = _build_parser(AppLauncher)
    args = parser.parse_args()
    if not bool(args.enable_cameras):
        parser.error("Q4_CAMERA_EXTENSION_DISABLED: Q4 capture requires --enable_cameras")

    print("[Q4 Capture] camera_extension_enabled=True")
    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app
    try:
        _run_capture(args)
    finally:
        simulation_app.close()


if __name__ == "__main__":
    main()
