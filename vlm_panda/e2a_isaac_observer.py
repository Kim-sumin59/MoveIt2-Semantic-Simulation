"""Isaac Sim-only, read-mostly E2a ground-truth observer.

This module is imported only by ``vlm_stereo_sim.py --scenario Q2S1`` when a
validated E2a config is explicitly supplied.  Contact reporting is enabled by
applying PhysxContactReportAPI with threshold zero and enabling Isaac Lab's
contact-processing collection flag.  No sleep threshold, contact/rest offset,
material, solver, CCD, or rigid-body property is changed.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import queue
import threading
import time
from typing import Any

import carb
import omni.physx
import omni.usd
from omni.physx.bindings._physx import ContactEventType
from pxr import PhysicsSchemaTools, PhysxSchema, Usd, UsdGeom, UsdPhysics

from e2a_protocol import (
    canonical_collider_pair,
    load_trial_config,
    nearest_rank_percentile_ns,
)
from e2a_shared_state import E2ASharedState


_ROBOT_COLLIDER_TOKEN = "/Robot/"
_OBSTACLE_ROOT_TOKENS = (
    "/Mug", "/SpamMeatCan", "/Mustard",
)
_TARGET_ROOT_TOKENS = ("/Banana",)
_DESTINATION_ROOT_TOKENS = ("/Plate",)
# Isaac Sim collapses the fixed panda_link8 frame into panda_hand.  The URDF
# panda_hand_joint has zero translation, so the hand-body origin is exactly the
# panda_link8 origin even though their orientations differ by a fixed yaw.
_PANDA_HAND_BODY_INDEX = 8
_PANDA_HAND_PRIM_PATH = "/World/envs/env_0/Robot/franka/panda_hand"
_DISABLE_CONTACT_PROCESSING_SETTING = "/physics/disableContactProcessing"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _vec3(value: Any) -> list[float]:
    return [float(value[0]), float(value[1]), float(value[2])]


def _finite_or_none(value: Any) -> float | None:
    converted = float(value)
    return converted if math.isfinite(converted) else None


def _host_list(value: Any) -> Any:
    """Convert torch/warp/numpy tensor buffers to ordinary Python lists."""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return value.tolist() if hasattr(value, "tolist") else list(value)


def _quaternion_angle_deg_wxyz(first: list[float], second: list[float]) -> float:
    """Return the shortest orientation difference for two unit quaternions."""
    first_norm = math.sqrt(sum(value * value for value in first))
    second_norm = math.sqrt(sum(value * value for value in second))
    if first_norm <= 0.0 or second_norm <= 0.0:
        return math.nan
    dot = abs(sum(
        first[index] * second[index] for index in range(4))
        / (first_norm * second_norm))
    return math.degrees(2.0 * math.acos(max(-1.0, min(1.0, dot))))


class E2AIsaacObserver:
    """Capture same-step geometry and low-level PhysX contact provenance."""

    def __init__(self, config_path: str, scene: Any, sim: Any) -> None:
        self.config = load_trial_config(config_path)
        self._scene = scene
        self._sim = sim
        self._stage = omni.usd.get_context().get_stage()
        self._carb_settings = carb.settings.get_settings()
        self._contact_processing_disabled_before = bool(
            self._carb_settings.get_as_bool(
                _DISABLE_CONTACT_PROCESSING_SETTING))
        # SimulationContext disables CPU contact-report collection by default.
        # E2a only enables reporting; collision/solver/material properties stay
        # unchanged, so the observer remains outside the control path.
        self._carb_settings.set_bool(
            _DISABLE_CONTACT_PROCESSING_SETTING, False)
        self._contact_processing_disabled_active = bool(
            self._carb_settings.get_as_bool(
                _DISABLE_CONTACT_PROCESSING_SETTING))
        if self._contact_processing_disabled_active:
            raise RuntimeError("E2A_CONTACT_PROCESSING_ENABLE_FAILED")
        self._step = 0
        self._sim_time_ns = 0
        self._dt_ns = int(round(float(sim.get_physics_dt()) * 1.0e9))
        self._settle_required_steps = max(
            1, int(math.ceil(0.5 / float(sim.get_physics_dt()))))
        self._settle_count = 0
        self._readiness_written = False
        self._queue: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=8192)
        self._queue_drops = 0
        self._callback_max_ns = 0
        self._callback_invocations = 0
        self._callback_processing_ns: list[int] = []
        self._contact_report_poll_invocations = 0
        self._contact_report_poll_nonempty = 0
        self._contact_report_poll_max_ns = 0
        self._contact_report_poll_processing_ns: list[int] = []
        self._contact_poll_invocations = 0
        self._contact_header_count = 0
        self._contact_record_count = 0
        self._distance_record_count = 0
        self._rigid_state_record_count = 0
        self._clock_alignment_record_count = 0
        self._last_blackout_clock_key: tuple[int, str] | None = None
        self._robot_target_positive_control_count = 0
        self._target_obstacle_contact_count = 0
        self._integrity_finalized = False
        self._tensor_contact_views: list[dict[str, Any]] = []
        self._active_tensor_pairs: set[tuple[str, str]] = set()
        self._processed_contact_keys: set[tuple[Any, ...]] = set()
        self._sdf_path_cache: dict[int, str] = {}
        self._closed = False
        self._output_dir = self.config.output_dir
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._contact_path = self._output_dir / "contact_events.jsonl"
        self._distance_path = self._output_dir / "same_step_distance.jsonl"
        self._rigid_state_path = self._output_dir / "rigid_body_state.jsonl"
        self._clock_alignment_path = (
            self._output_dir / "blackout_clock_alignment.jsonl")
        self._integrity_path = self._output_dir / "isaac_observer_integrity.json"
        self._shm = E2ASharedState(self.config.shared_memory_name, create=False)
        self._bbox_cache = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(), [UsdGeom.Tokens.default_],
            useExtentsHint=True,
        )
        if not self._stage.GetPrimAtPath(_PANDA_HAND_PRIM_PATH).IsValid():
            raise RuntimeError(
                f"E2A_HAND_PRIM_NOT_FOUND:{_PANDA_HAND_PRIM_PATH}")
        self._report_prims = self._enable_contact_reports()
        # The callback subscription is created after the final reset.  A
        # same-step direct poll is retained as a lossless fallback because the
        # SDK contact buffer is valid only for the current simulation step.
        self._subscription = None
        self._writer = threading.Thread(
            target=self._writer_loop, name="e2a-isaac-writer", daemon=True)
        self._writer.start()
        self._write_scene_manifest()

    def activate_after_reset(self) -> None:
        """Activate callback reporting after the final simulation reset."""
        if self._subscription is not None:
            return
        self._contact_processing_disabled_active = bool(
            self._carb_settings.get_as_bool(
                _DISABLE_CONTACT_PROCESSING_SETTING))
        if self._contact_processing_disabled_active:
            raise RuntimeError("E2A_CONTACT_PROCESSING_DISABLED_AFTER_RESET")
        self._subscription = (
            omni.physx.get_physx_simulation_interface()
            .subscribe_contact_report_events(self._on_contact_report))
        # Re-assert the zero-threshold API after reset without mutating any
        # rigid-body/contact solver property.
        self._report_prims = self._enable_contact_reports()
        self._write_scene_manifest()

    def _enable_contact_reports(self) -> list[str]:
        applied: list[str] = []
        roots = ("/World/envs/env_0/Robot", "/World/envs/env_0/Mug",
                 "/World/envs/env_0/SpamMeatCan",
                 "/World/envs/env_0/Mustard",
                 "/World/envs/env_0/Banana", "/World/envs/env_0/Plate")
        for root_path in roots:
            root = self._stage.GetPrimAtPath(root_path)
            if not root.IsValid():
                raise RuntimeError(f"E2A_CONTACT_ROOT_NOT_FOUND:{root_path}")
            for prim in Usd.PrimRange(root):
                if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    continue
                api = PhysxSchema.PhysxContactReportAPI.Apply(prim)
                api.CreateThresholdAttr().Set(0.0)
                applied.append(str(prim.GetPath()))
        if not applied:
            raise RuntimeError("E2A_NO_RIGID_BODY_CONTACT_REPORT_PRIMS")
        return sorted(set(applied))

    def _shared_state(self) -> dict[str, Any]:
        return self._shm.read() or {"phase": "UNKNOWN", "status": "UNAVAILABLE"}

    @staticmethod
    def _pair_class(path0: str, path1: str) -> str:
        joined = (path0, path1)
        robot = any(_ROBOT_COLLIDER_TOKEN in path for path in joined)
        obstacle = any(any(token in path for token in _OBSTACLE_ROOT_TOKENS)
                       for path in joined)
        target = any(any(token in path for token in _TARGET_ROOT_TOKENS)
                     for path in joined)
        destination = any(any(token in path for token in _DESTINATION_ROOT_TOKENS)
                          for path in joined)
        if robot and obstacle:
            return "ROBOT_OBSTACLE"
        if target and obstacle:
            return "TARGET_OBSTACLE"
        if target and destination:
            return "TARGET_DESTINATION"
        if robot and target:
            return "ROBOT_TARGET"
        if robot and destination:
            return "ROBOT_DESTINATION"
        if all(_ROBOT_COLLIDER_TOKEN in path for path in joined):
            return "ROBOT_SELF"
        return "OTHER"

    def _on_contact_report(self, headers: Any, data: Any) -> None:
        started = time.perf_counter_ns()
        self._callback_invocations += 1
        try:
            self._process_contact_report(
                headers, data, source="PHYSX_CONTACT_REPORT_CALLBACK")
        finally:
            elapsed = time.perf_counter_ns() - started
            self._callback_processing_ns.append(elapsed)
            self._callback_max_ns = max(self._callback_max_ns, elapsed)

    def _poll_physx_contact_report(self) -> None:
        """Read the exact current-step PhysX contact report synchronously."""
        started = time.perf_counter_ns()
        self._contact_report_poll_invocations += 1
        try:
            headers, data = (
                omni.physx.get_physx_simulation_interface().get_contact_report())
            if headers:
                self._contact_report_poll_nonempty += 1
                self._process_contact_report(
                    headers, data, source="PHYSX_CONTACT_REPORT_POLL")
        finally:
            elapsed = time.perf_counter_ns() - started
            self._contact_report_poll_processing_ns.append(elapsed)
            self._contact_report_poll_max_ns = max(
                self._contact_report_poll_max_ns, elapsed)

    def _sdf_path(self, encoded_path: int) -> str:
        cached = self._sdf_path_cache.get(encoded_path)
        if cached is None:
            cached = str(PhysicsSchemaTools.intToSdfPath(encoded_path))
            self._sdf_path_cache[encoded_path] = cached
        return cached

    def _process_contact_report(
            self, headers: Any, data: Any, *, source: str) -> None:
        unique_headers = []
        for header in headers:
            event_key = (
                self._step, int(header.type), int(header.actor0),
                int(header.actor1), int(header.collider0), int(header.collider1))
            if event_key in self._processed_contact_keys:
                continue
            self._processed_contact_keys.add(event_key)
            unique_headers.append(header)
        if not unique_headers:
            return
        state = self._shared_state()
        for header in unique_headers:
            path0 = self._sdf_path(int(header.collider0))
            path1 = self._sdf_path(int(header.collider1))
            pair = canonical_collider_pair(path0, path1)
            self._contact_header_count += 1
            samples = []
            offset = int(header.contact_data_offset)
            count = int(header.num_contact_data)
            for index in range(offset, offset + count):
                sample = data[index]
                samples.append({
                    "position_world_m": _vec3(sample.position),
                    "normal": _vec3(sample.normal),
                    "impulse": _vec3(sample.impulse),
                    "separation_m": _finite_or_none(sample.separation),
                    "face_index0": int(sample.face_index0),
                    "face_index1": int(sample.face_index1),
                })
            event_name = {
                ContactEventType.CONTACT_FOUND: "FOUND",
                ContactEventType.CONTACT_PERSIST: "PERSIST",
                ContactEventType.CONTACT_LOST: "LOST",
            }.get(header.type, f"UNKNOWN_{int(header.type)}")
            pair_class = self._pair_class(*pair)
            primary_nonpositive_contact = any(
                value is not None and value <= 0.0
                for value in (sample["separation_m"] for sample in samples))
            # The intended grasp is a stream-health positive control.  It is
            # counted from a FOUND/PERSIST callback independently of the
            # adverse-contact separation<=0 predicate, because PhysX may
            # report a resting contact inside contactOffset with a small
            # positive separation.
            if (pair_class == "ROBOT_TARGET"
                    and event_name in {"FOUND", "PERSIST"}):
                self._robot_target_positive_control_count += 1
            if pair_class == "TARGET_OBSTACLE" and primary_nonpositive_contact:
                self._target_obstacle_contact_count += 1
            record = {
                "schema_version": "e2a.contact.v2.5",
                "run_id": self.config.run_id,
                "trial_id": self.config.trial_id,
                "condition": self.config.condition,
                "physics_step_index": self._step,
                "sim_time_ns": self._sim_time_ns,
                "callback_monotonic_ns": time.monotonic_ns(),
                "wall_time_utc": _utc_now(),
                "phase": state.get("phase", "UNKNOWN"),
                "plan_id": state.get("plan_id"),
                "event": event_name,
                "actor0": self._sdf_path(int(header.actor0)),
                "actor1": self._sdf_path(int(header.actor1)),
                "collider0": pair[0],
                "collider1": pair[1],
                "pair_class": pair_class,
                "points": samples,
                "primary_nonpositive_contact": primary_nonpositive_contact,
                "contact_source": source,
            }
            try:
                self._queue.put_nowait({"stream": "contact", "record": record})
                self._contact_record_count += 1
            except queue.Full:
                self._queue_drops += 1

    def before_physics_step(self) -> None:
        self._step += 1
        self._sim_time_ns += self._dt_ns
        self._processed_contact_keys.clear()

    def after_physics_step(self) -> None:
        state = self._shared_state()
        self._record_blackout_clock_alignment(state)
        self._poll_physx_contact_report()
        robot = self._scene.articulations["robot"]
        body_positions = robot.data.body_pos_w
        if body_positions.shape[1] <= _PANDA_HAND_BODY_INDEX:
            raise RuntimeError(
                f"E2A_HAND_BODY_INDEX_OUT_OF_RANGE:{body_positions.shape[1]}")
        link8 = [
            float(value)
            for value in body_positions[0, _PANDA_HAND_BODY_INDEX].tolist()
        ]
        obstacles = []
        for object_id in ("mug", "spam_meat_can", "mustard"):
            rigid = self._scene.rigid_objects[object_id]
            prim_path = str(rigid.root_physx_view.prim_paths[0])
            aligned = self._bbox_cache.ComputeWorldBound(
                self._stage.GetPrimAtPath(prim_path)).ComputeAlignedRange()
            minimum, maximum = aligned.GetMin(), aligned.GetMax()
            centroid = [float((minimum[i] + maximum[i]) * 0.5) for i in range(3)]
            distance = math.dist(link8, centroid)
            obstacles.append({
                "object_id": object_id,
                "prim_path": prim_path,
                "aabb_centroid_world_m": centroid,
                "aabb_min_world_m": _vec3(minimum),
                "aabb_max_world_m": _vec3(maximum),
                "link8_origin_to_centroid_m": distance,
            })
        record = {
            "schema_version": "e2a.same_step_distance.v2.5",
            "run_id": self.config.run_id,
            "trial_id": self.config.trial_id,
            "condition": self.config.condition,
            "physics_step_index": self._step,
            "sim_time_ns": self._sim_time_ns,
            "sample_monotonic_ns": time.monotonic_ns(),
            "phase": state.get("phase", "UNKNOWN"),
            "plan_id": state.get("plan_id"),
            "link8_origin_world_m": link8,
            "obstacles": obstacles,
            "minimum_link8_origin_to_obstacle_aabb_centroid_m": min(
                item["link8_origin_to_centroid_m"] for item in obstacles),
            "closest_non_target_object_id": min(
                obstacles,
                key=lambda item: item["link8_origin_to_centroid_m"]
            )["object_id"],
        }
        try:
            self._queue.put_nowait({"stream": "distance", "record": record})
            self._distance_record_count += 1
        except queue.Full:
            self._queue_drops += 1
        self._record_rigid_body_state(state)
        self._update_readiness()
        if (str(state.get("phase", "")).startswith("TERMINAL_")
                and not self._integrity_finalized):
            self._queue.join()
            self._write_integrity(finalized=True)

    def _record_blackout_clock_alignment(self, state: dict[str, Any]) -> None:
        """Latch the first Isaac step after each effective start/end marker."""
        index = state.get("blackout_index")
        blackout_state = str(state.get("blackout_state", ""))
        if (isinstance(index, bool) or not isinstance(index, int)
                or blackout_state not in {"EFFECTIVE", "RECOVERY"}):
            return
        key = (index, blackout_state)
        if key == self._last_blackout_clock_key:
            return
        event_ns = state.get("blackout_event_monotonic_ns")
        if isinstance(event_ns, bool) or not isinstance(event_ns, int):
            return
        observed_ns = time.monotonic_ns()
        record = {
            "schema_version": "e2a.blackout_clock_alignment.v2.5",
            "run_id": self.config.run_id,
            "trial_id": self.config.trial_id,
            "condition": self.config.condition,
            "blackout_index": index,
            "blackout_state": blackout_state,
            "agent_event_monotonic_ns": event_ns,
            "observer_monotonic_ns": observed_ns,
            "observer_latch_lag_ns": observed_ns - event_ns,
            "physics_step_index": self._step,
            "sim_time_ns": self._sim_time_ns,
            "phase": state.get("phase", "UNKNOWN"),
            "plan_id": state.get("plan_id"),
        }
        try:
            self._queue.put_nowait({
                "stream": "clock_alignment", "record": record})
            self._clock_alignment_record_count += 1
            self._last_blackout_clock_key = key
        except queue.Full:
            self._queue_drops += 1

    def _record_rigid_body_state(self, state: dict[str, Any]) -> None:
        """Record actual tensor-backed states for all five scene objects."""
        objects = []
        for object_id, rigid in sorted(self._scene.rigid_objects.items()):
            position = [float(value) for value in rigid.data.root_pos_w[0].tolist()]
            quaternion = [float(value) for value in rigid.data.root_quat_w[0].tolist()]
            linear = [float(value) for value in rigid.data.root_lin_vel_w[0].tolist()]
            angular = [float(value) for value in rigid.data.root_ang_vel_w[0].tolist()]
            objects.append({
                "object_id": object_id,
                "prim_path": str(rigid.root_physx_view.prim_paths[0]),
                "role": (
                    "TARGET" if object_id == "banana"
                    else "DESTINATION" if object_id == "plate"
                    else "NON_TARGET_OBSTACLE"),
                "root_position_world_m": position,
                "root_quaternion_wxyz": quaternion,
                "linear_velocity_world_m_s": linear,
                "angular_velocity_world_rad_s": angular,
                "finite": all(math.isfinite(value) for value in (
                    position + quaternion + linear + angular)),
            })
        record = {
            "schema_version": "e2a.rigid_body_state.v1",
            "run_id": self.config.run_id,
            "trial_id": self.config.trial_id,
            "condition": self.config.condition,
            "physics_step_index": self._step,
            "sim_time_ns": self._sim_time_ns,
            "sample_monotonic_ns": time.monotonic_ns(),
            "phase": state.get("phase", "UNKNOWN"),
            "plan_id": state.get("plan_id"),
            "objects": objects,
        }
        try:
            self._queue.put_nowait({"stream": "rigid_state", "record": record})
            self._rigid_state_record_count += 1
        except queue.Full:
            self._queue_drops += 1

    def _update_readiness(self) -> None:
        if self._readiness_written:
            return
        robot = self._scene.articulations["robot"]
        joint_velocities = [float(value) for value in robot.data.joint_vel[0].tolist()]
        arm_joint_max = max(abs(value) for value in joint_velocities[:7])
        object_rows = []
        finite = math.isfinite(arm_joint_max)
        max_linear = 0.0
        max_angular = 0.0
        for object_id, rigid in sorted(self._scene.rigid_objects.items()):
            position = [float(value) for value in rigid.data.root_pos_w[0].tolist()]
            quaternion = [float(value) for value in rigid.data.root_quat_w[0].tolist()]
            linear = [float(value) for value in rigid.data.root_lin_vel_w[0].tolist()]
            angular = [float(value) for value in rigid.data.root_ang_vel_w[0].tolist()]
            linear_norm = math.sqrt(sum(value * value for value in linear))
            angular_norm = math.sqrt(sum(value * value for value in angular))
            finite = finite and all(math.isfinite(value) for value in (
                position + quaternion + linear + angular))
            max_linear = max(max_linear, linear_norm)
            max_angular = max(max_angular, angular_norm)
            prim_path = str(rigid.root_physx_view.prim_paths[0])
            aligned = self._bbox_cache.ComputeWorldBound(
                self._stage.GetPrimAtPath(prim_path)).ComputeAlignedRange()
            minimum, maximum = aligned.GetMin(), aligned.GetMax()
            object_rows.append({
                "object_id": object_id,
                "prim_path": prim_path,
                "root_position_world_m": position,
                "root_quaternion_wxyz": quaternion,
                "linear_velocity_world_m_s": linear,
                "angular_velocity_world_rad_s": angular,
                "aabb_min_world_m": _vec3(minimum),
                "aabb_max_world_m": _vec3(maximum),
            })
        settled = (
            finite and max_linear <= 0.005
            and max_angular <= math.radians(0.5)
            and arm_joint_max <= 0.02)
        self._settle_count = self._settle_count + 1 if settled else 0
        if self._settle_count < self._settle_required_steps:
            return
        document = {
            "schema_version": "e2a.scene_readiness.v2.5",
            "run_id": self.config.run_id,
            "trial_id": self.config.trial_id,
            "condition": self.config.condition,
            "scene_seed": self.config.scene_seed,
            "physics_step_index": self._step,
            "sim_time_ns": self._sim_time_ns,
            "consecutive_settle_steps": self._settle_count,
            "settle_duration_sec": self._settle_count * self._dt_ns / 1.0e9,
            "max_object_linear_speed_m_s": max_linear,
            "max_object_angular_speed_rad_s": max_angular,
            "max_arm_joint_speed_rad_s": arm_joint_max,
            "robot_arm_joint_position_rad": [
                float(value) for value in robot.data.joint_pos[0, :7].tolist()],
            "objects": object_rows,
            "ready": True,
        }
        (self._output_dir / "scene_readiness.json").write_text(
            json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8")
        self._readiness_written = True

    def _writer_loop(self) -> None:
        with self._contact_path.open("a", encoding="utf-8") as contact_stream, \
                self._distance_path.open("a", encoding="utf-8") as distance_stream, \
                self._rigid_state_path.open("a", encoding="utf-8") as rigid_state_stream, \
                self._clock_alignment_path.open("a", encoding="utf-8") as clock_stream:
            streams = {
                "contact": contact_stream,
                "distance": distance_stream,
                "rigid_state": rigid_state_stream,
                "clock_alignment": clock_stream,
            }
            while True:
                item = self._queue.get()
                if item is None:
                    self._queue.task_done()
                    break
                stream = streams[item["stream"]]
                stream.write(json.dumps(
                    item["record"], sort_keys=True, allow_nan=False) + "\n")
                stream.flush()
                self._queue.task_done()

    def _write_scene_manifest(self) -> None:
        document = {
            "schema_version": "e2a.isaac_scene.v2.5",
            "run_id": self.config.run_id,
            "trial_id": self.config.trial_id,
            "condition": self.config.condition,
            "scene_seed": self.config.scene_seed,
            "physics_dt_sec": float(self._sim.get_physics_dt()),
            "contact_report_threshold": 0.0,
            "contact_subscription_lifecycle": "AFTER_FINAL_SIM_RESET",
            "contact_source": (
                "PHYSX_CONTACT_REPORT_CALLBACK_WITH_DIRECT_POLL"),
            "contact_sources_enabled": [
                "PHYSX_CONTACT_REPORT_CALLBACK",
                "PHYSX_CONTACT_REPORT_POLL",
            ],
            "tensor_contact_view_count": len(self._tensor_contact_views),
            "contact_view_dynamics_mutations": "NONE",
            "contact_processing_setting": (
                _DISABLE_CONTACT_PROCESSING_SETTING),
            "contact_processing_disabled_before_e2a": (
                self._contact_processing_disabled_before),
            "contact_processing_disabled_during_e2a": (
                self._contact_processing_disabled_active),
            "contact_processing_enabled_by_e2a": (
                self._contact_processing_disabled_before
                and not self._contact_processing_disabled_active),
            "contact_report_prims": self._report_prims,
            "forbidden_dynamics_mutations": {
                "sleep_threshold": "UNCHANGED",
                "contact_offset": "UNCHANGED",
                "rest_offset": "UNCHANGED",
                "solver": "UNCHANGED",
                "ccd": "UNCHANGED",
            },
        }
        (self._output_dir / "scene_manifest.json").write_text(
            json.dumps(document, indent=2, sort_keys=True) + "\n",
            encoding="utf-8")

    def _write_integrity(self, *, finalized: bool) -> None:
        callback_p99_ns = nearest_rank_percentile_ns(
            self._callback_processing_ns, 0.99)
        poll_p99_ns = nearest_rank_percentile_ns(
            self._contact_report_poll_processing_ns, 0.99)
        callback_budget_pass = (
            callback_p99_ns is not None
            and callback_p99_ns * 5 < self._dt_ns)
        observer_active = (
            not self._contact_processing_disabled_active
            and (self._callback_invocations > 0
                 or self._contact_report_poll_nonempty > 0))
        grasp_positive_control = self._robot_target_positive_control_count > 0
        document = {
            "schema_version": "e2a.isaac_integrity.v2.5",
            "queue_drops": self._queue_drops,
            "callback_max_processing_ns": self._callback_max_ns,
            "callback_invocations": self._callback_invocations,
            "callback_processing_sample_count": len(
                self._callback_processing_ns),
            "callback_p99_processing_ns": callback_p99_ns,
            "callback_p99_over_physics_dt": (
                callback_p99_ns / self._dt_ns
                if callback_p99_ns is not None else None),
            "callback_p99_budget_fraction": 0.2,
            "callback_p99_budget_pass": callback_budget_pass,
            "timing_percentile_method": "NEAREST_RANK_CEILING",
            "physics_dt_ns": self._dt_ns,
            "contact_report_poll_invocations": (
                self._contact_report_poll_invocations),
            "contact_report_poll_nonempty": self._contact_report_poll_nonempty,
            "contact_report_poll_max_processing_ns": (
                self._contact_report_poll_max_ns),
            "contact_report_poll_processing_sample_count": len(
                self._contact_report_poll_processing_ns),
            "contact_report_poll_p99_processing_ns": poll_p99_ns,
            "contact_report_poll_p99_over_physics_dt": (
                poll_p99_ns / self._dt_ns
                if poll_p99_ns is not None else None),
            "contact_poll_invocations": self._contact_poll_invocations,
            "contact_header_count": self._contact_header_count,
            "contact_record_count": self._contact_record_count,
            "distance_record_count": self._distance_record_count,
            "rigid_body_state_record_count": self._rigid_state_record_count,
            "blackout_clock_alignment_record_count": (
                self._clock_alignment_record_count),
            "robot_target_positive_control_count": (
                self._robot_target_positive_control_count),
            "target_obstacle_contact_count": self._target_obstacle_contact_count,
            "callback_observed": self._callback_invocations > 0,
            "contact_observer_active": observer_active,
            "contact_source": (
                "PHYSX_CONTACT_REPORT_CALLBACK_WITH_DIRECT_POLL"),
            "contact_processing_disabled_before_e2a": (
                self._contact_processing_disabled_before),
            "contact_processing_disabled_during_e2a": (
                self._contact_processing_disabled_active),
            "robot_target_positive_control_observed": grasp_positive_control,
            "physics_steps": self._step,
            "finalized": finalized,
            "pass": (
                finalized and self._queue_drops == 0 and observer_active
                and grasp_positive_control and self._rigid_state_record_count > 0
                and callback_budget_pass),
        }
        temporary = self._integrity_path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(document, indent=2, sort_keys=True) + "\n",
            encoding="utf-8")
        temporary.replace(self._integrity_path)
        self._integrity_finalized = finalized

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._subscription = None
        self._queue.join()
        self._queue.put(None)
        self._writer.join(timeout=5.0)
        self._shm.close()
        self._write_integrity(finalized=True)
        self._carb_settings.set_bool(
            _DISABLE_CONTACT_PROCESSING_SETTING,
            self._contact_processing_disabled_before)
