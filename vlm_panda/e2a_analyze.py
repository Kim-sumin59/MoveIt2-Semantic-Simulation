"""Recompute E2a lookup summaries exclusively from run-scoped raw artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
from typing import Any, Iterable

from e2a_protocol import canonical_sha256


_REQUIRED_OBJECT_IDS = {
    "banana", "plate", "mug", "spam_meat_can", "mustard",
}
_TERMINAL_STATUSES = {
    "SUCCESS", "ABORTED", "TIMEOUT", "CANCELED", "CANCELLED",
    "REJECTED", "RECORDER_TIMEOUT",
}


def _jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"E2A_JSONL_ROW_NOT_OBJECT:{path}:{line_number}")
        rows.append(value)
    return rows


def _first_event(events: Iterable[dict], name: str) -> dict | None:
    return next((event for event in events if event.get("event") == name), None)


def _nearest_monotonic_row(
        rows: list[dict[str, Any]], timestamp_ns: int | None) -> dict | None:
    if timestamp_ns is None or not rows:
        return None
    candidates = [row for row in rows
                  if isinstance(row.get("monotonic_time_ns"), int)]
    return min(candidates, key=lambda row: abs(
        int(row["monotonic_time_ns"]) - timestamp_ns), default=None)


def _blackout_episode_table(
        agent_rows: list[dict[str, Any]],
        adapter_rows: list[dict[str, Any]],
        alignment_rows: list[dict[str, Any]],
        clock_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Join the four clock domains without inventing missing boundaries."""
    requested = {
        int(row["blackout_index"]): row for row in agent_rows
        if row.get("event") == "BLACKOUT_REQUESTED"
        and isinstance(row.get("blackout_index"), int)
    }
    starts = {
        int(row["blackout_index"]): row for row in agent_rows
        if row.get("event") == "BLACKOUT_EFFECTIVE_START"
        and isinstance(row.get("blackout_index"), int)
    }
    ends = {
        int(row["blackout_index"]): row for row in agent_rows
        if row.get("event") == "BLACKOUT_EFFECTIVE_END"
        and isinstance(row.get("blackout_index"), int)
    }
    alignments = {
        (int(row["blackout_index"]), str(row["blackout_state"])): row
        for row in alignment_rows
        if isinstance(row.get("blackout_index"), int)
    }
    markers = {}
    for row in adapter_rows:
        payload = _adapter_payload(row)
        if payload.get("event") != "BLACKOUT_TTL_CLOCK_MARKER_RECEIVED":
            continue
        index = payload.get("blackout_index")
        boundary = payload.get("blackout_event")
        if isinstance(index, int) and isinstance(boundary, str):
            markers[(index, boundary)] = payload
    result = []
    for index in sorted(requested):
        start = starts.get(index)
        end = ends.get(index)
        start_ns = start.get("monotonic_time_ns") if start else None
        end_ns = end.get("monotonic_time_ns") if end else None
        start_alignment = alignments.get((index, "EFFECTIVE"))
        end_alignment = alignments.get((index, "RECOVERY"))
        start_clock = _nearest_monotonic_row(clock_rows, start_ns)
        end_clock = _nearest_monotonic_row(clock_rows, end_ns)
        start_marker = markers.get((index, "BLACKOUT_EFFECTIVE_START"))
        end_marker = markers.get((index, "BLACKOUT_EFFECTIVE_END"))
        result.append({
            "blackout_index": index,
            "scheduled_onset_sec": requested[index].get(
                "scheduled_onset_sec"),
            "scheduled_start_monotonic_ns": requested[index].get(
                "scheduled_start_monotonic_ns"),
            "scheduled_end_monotonic_ns": requested[index].get(
                "scheduled_end_monotonic_ns"),
            "start_monotonic_ns": start_ns,
            "end_monotonic_ns": end_ns,
            "host_duration_sec": (
                (end_ns - start_ns) / 1.0e9
                if isinstance(start_ns, int) and isinstance(end_ns, int)
                else None),
            "start_ttl_steady_receive_ns": (
                start_marker.get("steady_time_ns") if start_marker else None),
            "end_ttl_steady_receive_ns": (
                end_marker.get("steady_time_ns") if end_marker else None),
            "ttl_steady_duration_sec": (
                (end_marker["steady_time_ns"]
                 - start_marker["steady_time_ns"]) / 1.0e9
                if start_marker and end_marker
                and isinstance(start_marker.get("steady_time_ns"), int)
                and isinstance(end_marker.get("steady_time_ns"), int)
                else None),
            "start_ros_clock_ns": (
                start_clock.get("ros_clock_ns") if start_clock else None),
            "end_ros_clock_ns": (
                end_clock.get("ros_clock_ns") if end_clock else None),
            "ros_duration_sec": (
                (end_clock["ros_clock_ns"] - start_clock["ros_clock_ns"])
                / 1.0e9
                if start_clock and end_clock
                and isinstance(start_clock.get("ros_clock_ns"), int)
                and isinstance(end_clock.get("ros_clock_ns"), int)
                else None),
            "start_sim_time_ns": (
                start_alignment.get("sim_time_ns")
                if start_alignment else None),
            "end_sim_time_ns": (
                end_alignment.get("sim_time_ns")
                if end_alignment else None),
            "sim_duration_sec": (
                (end_alignment["sim_time_ns"]
                 - start_alignment["sim_time_ns"]) / 1.0e9
                if start_alignment and end_alignment else None),
            "start_physics_step": (
                start_alignment.get("physics_step_index")
                if start_alignment else None),
            "end_physics_step": (
                end_alignment.get("physics_step_index")
                if end_alignment else None),
            "start_alignment_lag_ns": (
                start_alignment.get("observer_latch_lag_ns")
                if start_alignment else None),
            "end_alignment_lag_ns": (
                end_alignment.get("observer_latch_lag_ns")
                if end_alignment else None),
        })
    return result


def _status_payload(row: dict) -> dict:
    value = row.get("payload", {})
    return value if isinstance(value, dict) else {}


def _quaternion_angle_deg_wxyz(first: list[float], second: list[float]) -> float:
    """Return the shortest orientation difference for two quaternions."""
    first_norm = math.sqrt(sum(float(value) ** 2 for value in first))
    second_norm = math.sqrt(sum(float(value) ** 2 for value in second))
    if first_norm <= 0.0 or second_norm <= 0.0:
        return math.nan
    dot = abs(sum(
        float(first[index]) * float(second[index]) for index in range(4))
        / (first_norm * second_norm))
    return math.degrees(2.0 * math.acos(max(-1.0, min(1.0, dot))))


def _adapter_payload(row: dict) -> dict:
    value = row.get("payload", {})
    return value if isinstance(value, dict) else {}


def _affected_execution_window(
        adapter_rows: list[dict[str, Any]]) -> tuple[int | None, int | None, int | None]:
    """Return the first affected execution's recorder-monotonic interval."""
    starts = [
        row for row in adapter_rows
        if _adapter_payload(row).get("event") ==
        "AFFECTED_CARRY_EXECUTION_START"
    ]
    if not starts:
        return None, None, None
    start = starts[0]
    execution_index = int(_adapter_payload(start)["execution_index"])
    end = next((
        row for row in adapter_rows
        if _adapter_payload(row).get("event") ==
        "AFFECTED_CARRY_EXECUTION_END"
        and int(_adapter_payload(row).get("execution_index", -1)) ==
        execution_index), None)
    return (
        _adapter_event_time_ns(start),
        _adapter_event_time_ns(end) if end else None,
        execution_index,
    )


def _retry_summary(
        adapter_rows: list[dict[str, Any]],
        status_rows: list[dict[str, Any]],
        agent_rows: list[dict[str, Any]],
        terminal_status: str) -> dict[str, Any]:
    """Summarize retries without changing the primary first-execution window."""
    starts = [
        _adapter_payload(row) for row in adapter_rows
        if _adapter_payload(row).get("event") ==
        "AFFECTED_CARRY_EXECUTION_START"
    ]
    ends = [
        _adapter_payload(row) for row in adapter_rows
        if _adapter_payload(row).get("event") ==
        "AFFECTED_CARRY_EXECUTION_END"
    ]
    first_monitor_stop = None
    if starts:
        first_index = starts[0].get("execution_index")
        first_end = next((row for row in ends
                          if row.get("execution_index") == first_index), None)
        if first_end is not None:
            first_monitor_stop = first_end.get("monitor_stop")

    recoveries = [
        _adapter_payload(row) for row in adapter_rows
        if _adapter_payload(row).get("event") ==
        "APPROACH_RECOVERY_TRIGGERED"
    ]
    blocked_steps = [str(row.get("blocked_step", "")) for row in recoveries]
    target_approach_recovery = any(
        step == "Approach" for step in blocked_steps)
    place_approach_recovery = any(
        "Place Approach" in step for step in blocked_steps)
    carry_retry_count = sum(
        _status_payload(row).get("status") == "CARRY_RETRY"
        for row in status_rows)
    retry_command_count = sum(
        row.get("event") == "RETRY_COMMAND_VALIDATED" for row in agent_rows)

    retry_types = []
    if target_approach_recovery:
        retry_types.append("TARGET_APPROACH_RECOVERY")
    if place_approach_recovery:
        retry_types.append("PLACE_APPROACH_RECOVERY")
    if carry_retry_count:
        retry_types.append("CARRY_RETRY")
    retry_triggered = bool(retry_types)
    return {
        "Affected_Execution_Attempt_Count": len(starts),
        "Monitor_Stop_During_First_Affected_Execution": first_monitor_stop,
        "Approach_Recovery_Triggered": bool(recoveries),
        "Target_Approach_Recovery_Triggered": target_approach_recovery,
        "Place_Approach_Recovery_Triggered": place_approach_recovery,
        "Approach_Recovery_Attempt_Count": len(recoveries),
        "Carry_Retry_Triggered": carry_retry_count > 0,
        "Carry_Retry_Count": carry_retry_count,
        "Retry_Command_Validated_Count": retry_command_count,
        "Retry_Triggered": retry_triggered,
        "Retry_Type": "+".join(retry_types) if retry_types else "NONE",
        "Retry_Succeeded": (
            terminal_status == "SUCCESS" if retry_triggered else None),
        "Final_Task_Success": terminal_status == "SUCCESS",
    }


def _adapter_event_time_ns(row: dict[str, Any]) -> int:
    """Prefer the adapter's steady timestamp over ROS receive time."""
    payload = _adapter_payload(row)
    value = payload.get("steady_time_ns", row.get("monotonic_time_ns"))
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("E2A_ADAPTER_EVENT_TIMESTAMP_INVALID")
    return value


def _recorder_monotonic_time_ns(row: dict[str, Any]) -> int | None:
    """Return the recorder's host-monotonic receipt time when available."""
    value = row.get("monotonic_time_ns")
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _blackout_eligibility_qc(
        carry_reached: bool, terminal_status: str,
        scheduled_count: int, executed_count: int, completed_count: int,
        clock_crosswalk_complete: bool | None) -> bool:
    """Apply exposure QC only to a trial that actually reached carry.

    A pre-carry terminal outcome is an observed experimental result, not a
    missing three-blackout exposure.  It is valid only when no blackout was
    requested or executed before that terminal outcome.
    """
    if carry_reached:
        return (
            scheduled_count == 3
            and executed_count == 3
            and completed_count == 3
            and clock_crosswalk_complete)
    return (
        terminal_status in _TERMINAL_STATUSES
        and scheduled_count == 0
        and executed_count == 0
        and completed_count == 0)


def _recovery_qc_pass(
        carry_reached: bool, recovery_rows: list[dict[str, Any]]) -> bool | None:
    """Check recovery only for B1/B2 of a carry-reached trial.

    B3 intentionally has no following blackout boundary and is therefore not
    part of the before-next-blackout recovery predicate.
    """
    if not carry_reached:
        return None
    required = [row for row in recovery_rows if row.get("recovery_required")]
    return len(required) == 2 and all(
        row.get("recovery_qc_pass") is True for row in required)


def _adapter_event_time(
        rows: list[dict[str, Any]], name: str) -> int | None:
    row = next((value for value in rows
                if _adapter_payload(value).get("event") == name), None)
    return _adapter_event_time_ns(row) if row is not None else None


def _place_descend_windows(
        rows: list[dict[str, Any]]) -> tuple[
            list[tuple[int, int]], bool, bool, bool]:
    """Build unambiguous place windows for normal and retry attempts."""
    relevant = sorted((
        row for row in rows
        if _adapter_payload(row).get("event") in {
            "PLACE_DESCEND_EXECUTION_START",
            "PLACE_DESCEND_EXECUTION_END",
            "TARGET_DETACH_COMPLETE",
        }), key=_adapter_event_time_ns)
    windows: list[tuple[int, int]] = []
    open_start_ns: int | None = None
    successful_end_observed = False
    start_observed = False
    detach_observed = False
    sequence_valid = True
    for row in relevant:
        payload = _adapter_payload(row)
        event = payload.get("event")
        timestamp_ns = _adapter_event_time_ns(row)
        if event == "PLACE_DESCEND_EXECUTION_START":
            start_observed = True
            if open_start_ns is not None:
                sequence_valid = False
            open_start_ns = timestamp_ns
            successful_end_observed = False
        elif event == "PLACE_DESCEND_EXECUTION_END":
            success = payload.get("success")
            if open_start_ns is None or not isinstance(success, bool):
                sequence_valid = False
                continue
            if success:
                successful_end_observed = True
            else:
                windows.append((open_start_ns, timestamp_ns))
                open_start_ns = None
                successful_end_observed = False
        elif event == "TARGET_DETACH_COMPLETE":
            detach_observed = True
            if open_start_ns is None or not successful_end_observed:
                sequence_valid = False
                continue
            windows.append((open_start_ns, timestamp_ns))
            open_start_ns = None
            successful_end_observed = False
    if open_start_ns is not None:
        sequence_valid = False
    return windows, start_observed, detach_observed, sequence_valid


def _primary_contact_episodes(
        rows: list[dict[str, Any]], terminal_ns: int | None) -> list[dict[str, Any]]:
    """Collapse non-positive contact observations into collider-pair episodes."""
    active: dict[tuple[str, str], dict[str, Any]] = {}
    complete: list[dict[str, Any]] = []
    for row in sorted(rows, key=lambda value: int(
            value.get("callback_monotonic_ns", -1))):
        key = tuple(sorted((str(row.get("collider0", "")),
                            str(row.get("collider1", "")))))
        if not all(key):
            continue
        event = row.get("event")
        timestamp = int(row.get("callback_monotonic_ns", -1))
        if event == "LOST":
            episode = active.pop(key, None)
            if episode is not None:
                episode["end_monotonic_ns"] = timestamp
                episode["terminal_censored"] = False
                complete.append(episode)
            continue
        if row.get("primary_nonpositive_contact") is not True:
            continue
        if key not in active:
            active[key] = {
                "collider_pair": list(key),
                "pair_class": row.get("pair_class"),
                "start_monotonic_ns": timestamp,
                "start_event": event,
                "start_phase": row.get("phase"),
                "end_monotonic_ns": None,
                "terminal_censored": True,
            }
    for episode in active.values():
        episode["end_monotonic_ns"] = terminal_ns
        complete.append(episode)
    return complete


def _episode_overlaps(
        episode: dict[str, Any], start_ns: int | None,
        end_ns: int | None) -> bool:
    if start_ns is None or end_ns is None:
        return False
    episode_start = int(episode["start_monotonic_ns"])
    episode_end = episode.get("end_monotonic_ns")
    if episode_end is None:
        episode_end = end_ns
    return episode_start <= end_ns and int(episode_end) >= start_ns


def _classify_unintended_contact_episodes(
        episodes: list[dict[str, Any]],
        place_descend_windows: list[tuple[int, int]],
        place_sequence_valid: bool, detach_observed: bool,
        terminal_status: str) -> tuple[list[dict[str, Any]],
                                       list[dict[str, Any]], bool]:
    """Exclude declared placement contacts only when their onset is in-window."""
    always_unintended = {"ROBOT_OBSTACLE", "TARGET_OBSTACLE"}
    placement_contact_classes = {"TARGET_DESTINATION", "ROBOT_DESTINATION"}
    candidates = [
        episode for episode in episodes
        if episode.get("pair_class") in always_unintended
        or episode.get("pair_class") in placement_contact_classes
    ]
    placement_contacts = [
        episode for episode in candidates
        if episode.get("pair_class") in placement_contact_classes
    ]
    classification_valid = (
        place_sequence_valid
        and (not placement_contacts or bool(place_descend_windows)))
    if terminal_status == "SUCCESS":
        classification_valid = classification_valid and detach_observed
    intended = [
        episode for episode in placement_contacts
        if any(start_ns <= int(episode["start_monotonic_ns"]) <= end_ns
               for start_ns, end_ns in place_descend_windows)
    ]
    intended_ids = {id(episode) for episode in intended}
    unintended = [
        episode for episode in candidates
        if episode.get("pair_class") in always_unintended
        or id(episode) not in intended_ids
    ]
    return unintended, intended, classification_valid


def _max_abs(left: Iterable[float], right: Iterable[float]) -> float:
    return max(abs(float(a) - float(b)) for a, b in zip(left, right))


def _quaternion_angle_deg(left: list[float], right: list[float]) -> float:
    dot = abs(sum(float(a) * float(b) for a, b in zip(left, right)))
    dot = min(1.0, max(-1.0, dot))
    return math.degrees(2.0 * math.acos(dot))


def _scene_equality(off_dir: Path, on_dir: Path) -> dict[str, Any]:
    off = json.loads((off_dir / "scene_readiness.json").read_text())
    on = json.loads((on_dir / "scene_readiness.json").read_text())
    off_objects = {row["object_id"]: row for row in off["objects"]}
    on_objects = {row["object_id"]: row for row in on["objects"]}
    identity_equal = set(off_objects) == set(on_objects) and all(
        off_objects[key]["prim_path"] == on_objects[key]["prim_path"]
        for key in set(off_objects) & set(on_objects))
    position = max(
        _max_abs(off_objects[key]["root_position_world_m"],
                 on_objects[key]["root_position_world_m"])
        for key in set(off_objects) & set(on_objects))
    orientation = max(
        _quaternion_angle_deg(off_objects[key]["root_quaternion_wxyz"],
                              on_objects[key]["root_quaternion_wxyz"])
        for key in set(off_objects) & set(on_objects))
    aabb = max(
        max(
            _max_abs(off_objects[key]["aabb_min_world_m"],
                     on_objects[key]["aabb_min_world_m"]),
            _max_abs(off_objects[key]["aabb_max_world_m"],
                     on_objects[key]["aabb_max_world_m"]),
        ) for key in set(off_objects) & set(on_objects))
    joints = _max_abs(off["robot_arm_joint_position_rad"],
                      on["robot_arm_joint_position_rad"])
    return {
        "identity_equal": identity_equal,
        "max_position_error_m": position,
        "max_orientation_error_deg": orientation,
        "max_aabb_error_m": aabb,
        "max_initial_joint_error_rad": joints,
        "pass": (identity_equal and position <= 0.001
                 and orientation <= 0.5 and aabb <= 0.002
                 and joints <= 0.01),
    }


def _identity_binding(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"valid": False, "reason": "MISSING", "object_ids": [],
                "runtime_uids": {}, "binding_sha256": None}
    document = json.loads(path.read_text(encoding="utf-8"))
    recorded_hash = document.get("binding_sha256")
    body = dict(document)
    body.pop("binding_sha256", None)
    rows = document.get("assignments")
    if not isinstance(rows, list):
        return {"valid": False, "reason": "ASSIGNMENTS_NOT_ARRAY",
                "object_ids": [], "runtime_uids": {},
                "binding_sha256": recorded_hash}
    mapping = {}
    tags = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        object_id = str(row.get("object_id", ""))
        uid = row.get("runtime_uid")
        tag = str(row.get("track_label", ""))
        if (object_id in mapping or isinstance(uid, bool)
                or not isinstance(uid, int) or not tag):
            return {"valid": False, "reason": "DUPLICATE_OR_INVALID_ROW",
                    "object_ids": sorted(mapping), "runtime_uids": mapping,
                    "binding_sha256": recorded_hash}
        mapping[object_id] = uid
        tags.add(tag)
    valid = (
        set(mapping) == _REQUIRED_OBJECT_IDS
        and len(set(mapping.values())) == len(_REQUIRED_OBJECT_IDS)
        and len(tags) == len(_REQUIRED_OBJECT_IDS)
        and isinstance(recorded_hash, str)
        and recorded_hash == canonical_sha256(body)
    )
    return {
        "valid": valid,
        "reason": None if valid else "SET_UID_TAG_OR_HASH_MISMATCH",
        "object_ids": sorted(mapping),
        "runtime_uids": mapping,
        "binding_sha256": recorded_hash,
    }


def _trial_row(trial_dir: Path) -> dict[str, Any]:
    config = json.loads((trial_dir / "trial_config.json").read_text())
    agent = _jsonl(trial_dir / "agent_events.jsonl")
    adapter = _jsonl(trial_dir / "adapter_events.jsonl")
    status_rows = _jsonl(trial_dir / "execution_status.jsonl")
    distances = _jsonl(trial_dir / "same_step_distance.jsonl")
    contacts = [
        row for row in _jsonl(trial_dir / "contact_events.jsonl")
        if row.get("contact_source") != "PHYSX_TENSOR_CONTACT_VIEW"
    ]
    rigid_states = _jsonl(trial_dir / "rigid_body_state.jsonl")
    clock_alignments = _jsonl(
        trial_dir / "blackout_clock_alignment.jsonl")
    clock_samples = _jsonl(trial_dir / "clock_samples.jsonl")
    integrity_path = trial_dir / "isaac_observer_integrity.json"
    integrity = json.loads(integrity_path.read_text()) if integrity_path.exists() else {}
    identity = _identity_binding(trial_dir / "identity_binding.json")
    blackout_episodes = _blackout_episode_table(
        agent, adapter, clock_alignments, clock_samples)
    scheduled_blackout_count = len(blackout_episodes)
    executed_blackout_count = sum(
        isinstance(row.get("start_monotonic_ns"), int)
        for row in blackout_episodes)
    completed_blackout_count = sum(
        isinstance(row.get("start_monotonic_ns"), int)
        and isinstance(row.get("end_monotonic_ns"), int)
        for row in blackout_episodes)
    executed_episodes = [
        row for row in blackout_episodes
        if isinstance(row.get("start_monotonic_ns"), int)]
    clock_crosswalk_complete = (
        all(
            isinstance(row.get("end_monotonic_ns"), int)
            and row.get("host_duration_sec") is not None
            and row.get("ttl_steady_duration_sec") is not None
            and row.get("ros_duration_sec") is not None
            and row.get("sim_duration_sec") is not None
            and isinstance(row.get("start_physics_step"), int)
            and isinstance(row.get("end_physics_step"), int)
            for row in executed_episodes)
        if executed_episodes else None)
    complete_blackout_windows = [
        (int(row["start_monotonic_ns"]), int(row["end_monotonic_ns"]))
        for row in blackout_episodes
        if isinstance(row.get("start_monotonic_ns"), int)
        and isinstance(row.get("end_monotonic_ns"), int)
    ]
    first_start_ns = next((int(row["start_monotonic_ns"])
                           for row in blackout_episodes
                           if isinstance(row.get("start_monotonic_ns"), int)),
                          None)
    in_blackout = [
        row for row in distances
        if any(start_ns <= row.get("sample_monotonic_ns", -1) <= end_ns
               for start_ns, end_ns in complete_blackout_windows)
    ]
    distance_values = [
        float(row["minimum_link8_origin_to_obstacle_aabb_centroid_m"])
        for row in in_blackout
        if math.isfinite(float(
            row["minimum_link8_origin_to_obstacle_aabb_centroid_m"]))
    ]
    affected_start_ns, affected_end_ns, affected_execution_index = (
        _affected_execution_window(adapter))
    (place_descend_windows, place_descend_start_observed,
     target_detach_complete_observed, place_sequence_valid) = (
        _place_descend_windows(adapter))
    affected_samples = [
        row for row in distances
        if affected_start_ns is not None and affected_end_ns is not None
        and affected_start_ns <= row.get("sample_monotonic_ns", -1)
        <= affected_end_ns
    ]
    affected_distance_values = [
        float(row["minimum_link8_origin_to_obstacle_aabb_centroid_m"])
        for row in affected_samples
        if math.isfinite(float(
            row["minimum_link8_origin_to_obstacle_aabb_centroid_m"]))
    ]
    affected_minimum_row = min(
        affected_samples,
        key=lambda row: float(
            row["minimum_link8_origin_to_obstacle_aabb_centroid_m"]),
        default=None,
    )
    terminal_payload = next((
        _status_payload(row) for row in reversed(status_rows)
        if _status_payload(row).get("status") in _TERMINAL_STATUSES), {})
    terminal_status = terminal_payload.get("status", "MISSING")
    carry_reached = any(
        row.get("event") == "EXECUTION_STATUS_RECEIVED"
        and row.get("status") == "CARRY_MOVE_START"
        for row in agent)
    retry_summary = _retry_summary(
        adapter, status_rows, agent, terminal_status)
    terminal_event = next((
        row for row in reversed(agent)
        if row.get("event") == "EXECUTION_STATUS_RECEIVED"
        and row.get("status") in _TERMINAL_STATUSES), None)
    last_blackout_end_ns = next((
        int(row["end_monotonic_ns"])
        for row in reversed(blackout_episodes)
        if isinstance(row.get("end_monotonic_ns"), int)), first_start_ns)
    risk_end_ns = (terminal_event or {}).get(
        "monotonic_time_ns", last_blackout_end_ns)
    episodes, intended_placement_episodes, \
        placement_phase_classification_valid = (
            _classify_unintended_contact_episodes(
                _primary_contact_episodes(contacts, risk_end_ns),
                place_descend_windows, place_sequence_valid,
                target_detach_complete_observed,
                terminal_status))
    blackout_onsets = [
        episode for episode in episodes
        if any(start_ns <= episode["start_monotonic_ns"] <= end_ns
               for start_ns, end_ns in complete_blackout_windows)
    ]
    blackout_active = [
        episode for episode in episodes
        if any(_episode_overlaps(episode, start_ns, end_ns)
               for start_ns, end_ns in complete_blackout_windows)
    ]
    pre_treatment_contacts = [
        episode for episode in episodes
        if first_start_ns is not None
        and int(episode["start_monotonic_ns"]) < first_start_ns
    ]
    primary_window_valid = (
        first_start_ns is not None and isinstance(risk_end_ns, int)
        and risk_end_ns >= first_start_ns)
    affected_onsets = [
        episode for episode in episodes
        if primary_window_valid
        and first_start_ns <= episode["start_monotonic_ns"] <= risk_end_ns
    ]
    affected_active = [
        episode for episode in episodes
        if primary_window_valid
        and _episode_overlaps(episode, first_start_ns, risk_end_ns)
    ]
    contact_stream_valid = (
        bool(integrity.get("finalized"))
        and int(integrity.get("queue_drops", -1)) == 0
        and bool(integrity.get("contact_observer_active"))
        and int(integrity.get("rigid_body_state_record_count", 0)) > 0
        and bool(integrity.get("callback_p99_budget_pass")))
    recorder_valid = (
        contact_stream_valid
        and bool(integrity.get("robot_target_positive_control_observed")))

    affected_rigid_states = [
        row for row in rigid_states
        if affected_start_ns is not None and affected_end_ns is not None
        and affected_start_ns <= row.get("sample_monotonic_ns", -1)
        <= affected_end_ns
    ]
    first_non_target_state: dict[str, dict[str, Any]] = {}
    max_translation = 0.0
    max_rotation = 0.0
    max_linear_speed = 0.0
    max_angular_speed = 0.0
    most_disturbed_object = None
    for state_row in affected_rigid_states:
        for object_row in state_row.get("objects", []):
            if object_row.get("role") != "NON_TARGET_OBSTACLE":
                continue
            object_id = str(object_row.get("object_id"))
            reference = first_non_target_state.setdefault(object_id, object_row)
            translation = math.dist(
                reference["root_position_world_m"],
                object_row["root_position_world_m"])
            rotation = _quaternion_angle_deg_wxyz(
                reference["root_quaternion_wxyz"],
                object_row["root_quaternion_wxyz"])
            linear_speed = math.sqrt(sum(
                float(value) ** 2
                for value in object_row["linear_velocity_world_m_s"]))
            angular_speed = math.sqrt(sum(
                float(value) ** 2
                for value in object_row["angular_velocity_world_rad_s"]))
            if translation > max_translation:
                max_translation = translation
                most_disturbed_object = object_id
            max_rotation = max(max_rotation, rotation)
            max_linear_speed = max(max_linear_speed, linear_speed)
            max_angular_speed = max(max_angular_speed, angular_speed)
    planning_boundary_row = next((
        row for row in adapter
        if _adapter_payload(row).get("event") ==
        "AFFECTED_PLAN_REQUEST_START"), None)
    planning_boundary = (
        _adapter_payload(planning_boundary_row)
        if planning_boundary_row is not None else {})
    boundary_presence = planning_boundary.get(
        "trusted_non_target_scene_present", {})
    if not isinstance(boundary_presence, dict):
        boundary_presence = {}
    recovery_rows = []
    for episode in blackout_episodes:
        index = int(episode["blackout_index"])
        next_scheduled_start = next((
            row.get("scheduled_start_monotonic_ns")
            for row in blackout_episodes
            if int(row["blackout_index"]) == index + 1), None)
        refresh = next((row for row in agent
                        if row.get("event") ==
                        "POST_BLACKOUT_REFRESH_PUBLISHED"
                        and row.get("blackout_index") == index), None)
        accepted = [
            row for row in adapter
            if _adapter_payload(row).get("event") ==
            "POST_BLACKOUT_REOBSERVATION_ACCEPTED"
            and _adapter_payload(row).get("blackout_index") == index
        ]
        present = [
            row for row in adapter
            if _adapter_payload(row).get("event") ==
            "POST_BLACKOUT_SCENE_PRESENT"
            and _adapter_payload(row).get("blackout_index") == index
        ]
        accepted_tags = {
            str(_adapter_payload(row)["tag"]) for row in accepted
            if isinstance(_adapter_payload(row).get("tag"), str)
        }
        present_tags = {
            str(_adapter_payload(row)["tag"]) for row in present
            if isinstance(_adapter_payload(row).get("tag"), str)
        }
        refresh_monotonic_ns = _recorder_monotonic_time_ns(refresh) \
            if refresh is not None else None
        latest_acceptance_monotonic_ns = max(
            (_recorder_monotonic_time_ns(row) for row in accepted
             if _recorder_monotonic_time_ns(row) is not None), default=None)
        latest_presence_monotonic_ns = max(
            (_recorder_monotonic_time_ns(row) for row in present
             if _recorder_monotonic_time_ns(row) is not None), default=None)
        recovery_required = (
            carry_reached and index < 3
            and isinstance(episode.get("end_monotonic_ns"), int)
            and isinstance(next_scheduled_start, int))
        refresh_before_next = (
            refresh_monotonic_ns < next_scheduled_start
            if isinstance(refresh_monotonic_ns, int)
            and isinstance(next_scheduled_start, int) else None)
        acceptance_before_next = (
            latest_acceptance_monotonic_ns < next_scheduled_start
            if isinstance(latest_acceptance_monotonic_ns, int)
            and isinstance(next_scheduled_start, int) else None)
        presence_before_next = (
            latest_presence_monotonic_ns < next_scheduled_start
            if isinstance(latest_presence_monotonic_ns, int)
            and isinstance(next_scheduled_start, int) else None)
        accepted_complete = len(accepted_tags) == 3
        scene_present_complete = len(present_tags) == 3
        recovery_qc_pass = None
        if recovery_required:
            recovery_qc_pass = (
                refresh is not None
                and accepted_complete
                and refresh_before_next is True
                and acceptance_before_next is True
                and (
                    config["condition"] != "ON"
                    or (
                        scene_present_complete
                        and presence_before_next is True)))
        recovery_rows.append({
            "blackout_index": index,
            "recovery_required": recovery_required,
            "refresh_published": refresh is not None,
            "refresh_monotonic_ns": refresh_monotonic_ns,
            "accepted_object_count": len(accepted),
            "accepted_tags": sorted(accepted_tags),
            "latest_acceptance_monotonic_ns": latest_acceptance_monotonic_ns,
            "scene_present_object_count": len(present),
            "scene_present_tags": sorted(present_tags),
            "latest_presence_monotonic_ns": latest_presence_monotonic_ns,
            "refresh_before_next_blackout": refresh_before_next,
            "acceptance_before_next_blackout": acceptance_before_next,
            "scene_presence_before_next_blackout": presence_before_next,
            "recovery_chain_complete": (
                refresh is not None and accepted_complete
                and scene_present_complete),
            "recovery_before_next_blackout": presence_before_next,
            "recovery_qc_pass": recovery_qc_pass,
        })
    blackout_exposure_complete = (
        scheduled_blackout_count == 3
        and executed_blackout_count == 3
        and completed_blackout_count == 3)
    blackout_eligibility_qc_pass = _blackout_eligibility_qc(
        carry_reached, terminal_status, scheduled_blackout_count,
        executed_blackout_count, completed_blackout_count,
        clock_crosswalk_complete)
    recovery_qc_pass = _recovery_qc_pass(carry_reached, recovery_rows)
    pre_treatment_contact_free = not pre_treatment_contacts
    contact_primary_observed = (
        recorder_valid and primary_window_valid
        and pre_treatment_contact_free)
    planning_boundary_ns = (
        _adapter_event_time_ns(planning_boundary_row)
        if planning_boundary_row is not None else None)
    planning_boundary_blackout_index = next((
        int(row["blackout_index"]) for row in blackout_episodes
        if planning_boundary_ns is not None
        and isinstance(row.get("start_monotonic_ns"), int)
        and isinstance(row.get("end_monotonic_ns"), int)
        and row["start_monotonic_ns"] <= planning_boundary_ns
        <= row["end_monotonic_ns"]), None)
    return {
        "Run_ID": config["run_id"],
        "Trial_ID": config["trial_id"],
        "Pair_Slot_ID": config["pair_slot_id"],
        "Condition": config["condition"],
        "Scene_Seed": config["scene_seed"],
        "Config_SHA256": config["config_sha256"],
        "Identity_Binding_Valid": identity["valid"],
        "Identity_Binding_Reason": identity["reason"],
        "Identity_Binding_SHA256": identity["binding_sha256"],
        "Identity_Object_IDs": json.dumps(
            identity["object_ids"], separators=(",", ":")),
        "Runtime_UID_By_Object_ID": json.dumps(
            identity["runtime_uids"], sort_keys=True, separators=(",", ":")),
        "Canonical_Pair_Body_SHA256": next((
            row.get("canonical_pair_body_sha256") for row in agent
            if row.get("event") in {
                "FROZEN_PLANNER_COMMAND_CAPTURED",
                "FROZEN_PLANNER_COMMAND_REPLAYED",
            }), None),
        "Scheduled_Blackout_Count": scheduled_blackout_count,
        "Executed_Blackout_Count": executed_blackout_count,
        "Completed_Blackout_Count": completed_blackout_count,
        "Blackout_Exposure_Complete": blackout_exposure_complete,
        "Executed_Blackout_Clock_Crosswalk_Complete": (
            clock_crosswalk_complete),
        "Reached_Carry": carry_reached,
        "PreCarry_Terminal_Outcome": (
            not carry_reached and terminal_status in _TERMINAL_STATUSES),
        "Blackout_Eligibility_QC_Pass": blackout_eligibility_qc_pass,
        "Recovery_QC_Applicable": carry_reached,
        "Recovery_QC_Pass": recovery_qc_pass,
        "Total_Host_Blackout_Duration_s": sum(
            float(row["host_duration_sec"]) for row in blackout_episodes
            if row.get("host_duration_sec") is not None),
        "Total_TTL_Steady_Blackout_Duration_s": sum(
            float(row["ttl_steady_duration_sec"])
            for row in blackout_episodes
            if row.get("ttl_steady_duration_sec") is not None),
        "Total_ROS_Blackout_Duration_s": sum(
            float(row["ros_duration_sec"]) for row in blackout_episodes
            if row.get("ros_duration_sec") is not None),
        "Total_Simulated_Blackout_Duration_s": sum(
            float(row["sim_duration_sec"]) for row in blackout_episodes
            if row.get("sim_duration_sec") is not None),
        "Blackout_Episodes_JSON": json.dumps(
            blackout_episodes, sort_keys=True, separators=(",", ":")),
        "Recovery_Chains_JSON": json.dumps(
            recovery_rows, sort_keys=True, separators=(",", ":")),
        "All_Executed_Recovery_Chains_Complete": all(
            row["recovery_chain_complete"] for row in recovery_rows
            if next((episode.get("end_monotonic_ns")
                     for episode in blackout_episodes
                     if episode["blackout_index"] == row["blackout_index"]),
                    None) is not None),
        "All_Executed_Recoveries_Before_Next_Blackout": all(
            row["recovery_before_next_blackout"] is True
            for row in recovery_rows
            if row["blackout_index"] < 3
            and next((episode.get("end_monotonic_ns")
                      for episode in blackout_episodes
                      if episode["blackout_index"] ==
                      row["blackout_index"]), None) is not None),
        "Blackout_Distance_Sample_Count": len(distance_values),
        "Diagnostic_Min_Link8_Origin_To_Obstacle_AABB_Centroid_During_Blackouts_m": (
            min(distance_values) if distance_values else None),
        "First_Affected_Planning_Boundary_Observed": (
            planning_boundary_row is not None),
        "First_Affected_Planning_Trajectory_Kind": planning_boundary.get(
            "trajectory_kind"),
        "First_Affected_Planning_Boundary_Blackout_Index": (
            planning_boundary_blackout_index),
        "First_Affected_Planning_Scene_Presence_JSON": json.dumps(
            boundary_presence, sort_keys=True, separators=(",", ":")),
        "First_Affected_Planning_All_NonTargets_Present": (
            len(boundary_presence) == 3
            and all(value is True for value in boundary_presence.values())),
        "Mechanism_Blackout1_Initial_Planning_Boundary": (
            planning_boundary_blackout_index == 1),
        "Mechanism_Blackout2_3_Forced_Replan_Count": sum(
            _adapter_payload(row).get("event") == "FORCED_REPLAN_TRIGGERED"
            for row in adapter),
        "Affected_Execution_Started": affected_start_ns is not None,
        "Affected_Execution_Ended": affected_end_ns is not None,
        "Affected_Execution_Index": affected_execution_index,
        "Affected_Distance_Sample_Count": len(affected_distance_values),
        "Diagnostic_Min_Link8_Origin_To_Obstacle_AABB_Centroid_During_First_Execution_m": (
            min(affected_distance_values)
            if affected_distance_values else None),
        "Closest_NonTarget_Object_At_Affected_Carry_Min": (
            affected_minimum_row.get("closest_non_target_object_id")
            if affected_minimum_row else None),
        "PreTreatment_Relevant_GT_Contact_Free": pre_treatment_contact_free,
        "PreTreatment_Relevant_GT_Contact_Episode_Count": len(
            pre_treatment_contacts),
        "Contact_Primary_Observed": contact_primary_observed,
        "Any_New_Unintended_GT_Contact_During_Affected_Carry": (
            bool(affected_onsets) if contact_primary_observed else None),
        "Any_Active_Unintended_GT_Contact_During_Affected_Carry": (
            bool(affected_active) if contact_primary_observed else None),
        "Any_New_Unintended_GT_Contact_During_Blackout": (
            bool(blackout_onsets) if contact_primary_observed else None),
        "Any_Active_Unintended_GT_Contact_During_Blackout": (
            bool(blackout_active) if contact_primary_observed else None),
        "Physical_Contact_Outcome_Observed": contact_primary_observed,
        "Affected_Unintended_GT_Contact_Episode_Count": len(
            affected_active),
        "Unintended_GT_Contact_Episode_Count": len(episodes),
        "Intended_Target_Destination_Episode_Count": len(
            intended_placement_episodes),
        "Place_Descend_Start_Observed": place_descend_start_observed,
        "Target_Detach_Complete_Observed": (
            target_detach_complete_observed),
        "Placement_Phase_Classification_Valid": (
            placement_phase_classification_valid),
        "Contact_Recorder_Valid": recorder_valid,
        "Contact_Stream_Valid": contact_stream_valid,
        "Contact_Queue_Drops": integrity.get("queue_drops"),
        "Contact_Callback_Invocations": integrity.get("callback_invocations"),
        "Robot_Target_Contact_Positive_Control": integrity.get(
            "robot_target_positive_control_observed"),
        "Rigid_Body_State_Sample_Count_During_Affected_Carry": len(
            affected_rigid_states),
        "Max_NonTarget_Translation_During_Affected_Carry_m": (
            max_translation if affected_rigid_states else None),
        "Max_NonTarget_Rotation_During_Affected_Carry_deg": (
            max_rotation if affected_rigid_states else None),
        "Max_NonTarget_Linear_Speed_During_Affected_Carry_m_s": (
            max_linear_speed if affected_rigid_states else None),
        "Max_NonTarget_Angular_Speed_During_Affected_Carry_rad_s": (
            max_angular_speed if affected_rigid_states else None),
        "Most_Disturbed_NonTarget_Object": most_disturbed_object,
        **retry_summary,
        "Terminal_Status": terminal_status,
        "Success": terminal_status == "SUCCESS",
        "Failure_Reason": terminal_payload.get("reason"),
        "Failed_Step": terminal_payload.get("failed_step"),
        "Adverse_Failure_Or_New_Contact": (
            terminal_status != "SUCCESS" or
            (contact_primary_observed and bool(affected_onsets))),
        "_Trial_Dir": str(trial_dir),
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(run_dir: Path) -> dict[str, Any]:
    randomization = json.loads((
        run_dir / "randomization_manifest.json").read_text(
            encoding="utf-8"))
    trial_dirs = [
        run_dir / "trials" /
        f"{row['pair_slot_id']}_{str(row['condition']).lower()}"
        for row in randomization["schedule"]
        if (run_dir / "trials" /
            f"{row['pair_slot_id']}_{str(row['condition']).lower()}").is_dir()
    ]
    trials = [_trial_row(path) for path in trial_dirs]
    public_trials = [
        {key: value for key, value in row.items() if not key.startswith("_")}
        for row in trials]
    _write_csv(run_dir / "e2a_trials_v2_6.csv", public_trials)
    grouped: dict[str, dict[str, dict]] = {}
    for trial in trials:
        grouped.setdefault(trial["Pair_Slot_ID"], {})[trial["Condition"]] = trial
    pairs = []
    for pair_id, conditions in sorted(grouped.items()):
        off, on = conditions.get("OFF"), conditions.get("ON")
        complete = off is not None and on is not None
        scene = (_scene_equality(Path(off["_Trial_Dir"]), Path(on["_Trial_Dir"]))
                 if complete else {})
        diagnostic_field = (
            "Diagnostic_Min_Link8_Origin_To_Obstacle_AABB_Centroid_"
            "During_First_Execution_m")
        off_distance = off.get(diagnostic_field) if off else None
        on_distance = on.get(diagnostic_field) if on else None
        off_episodes = (json.loads(off["Blackout_Episodes_JSON"])
                        if off else [])
        on_episodes = (json.loads(on["Blackout_Episodes_JSON"])
                       if on else [])
        off_sim_duration = sum(
            float(row["sim_duration_sec"]) for row in off_episodes
            if row.get("sim_duration_sec") is not None)
        on_sim_duration = sum(
            float(row["sim_duration_sec"]) for row in on_episodes
            if row.get("sim_duration_sec") is not None)
        pairs.append({
            "Pair_Slot_ID": pair_id,
            "Pair_Complete": complete,
            "Scene_Seed_Equal": complete and off["Scene_Seed"] == on["Scene_Seed"],
            "Scene_Equality_Pass": scene.get("pass"),
            "Identity_Binding_Valid_Both": (
                complete and off["Identity_Binding_Valid"]
                and on["Identity_Binding_Valid"]),
            "Identity_Object_Set_Equal": (
                complete and off["Identity_Object_IDs"]
                == on["Identity_Object_IDs"]),
            "Runtime_UID_Equality_Required": False,
            "Canonical_Pair_Body_Equal": (
                complete
                and off["Canonical_Pair_Body_SHA256"] is not None
                and off["Canonical_Pair_Body_SHA256"]
                == on["Canonical_Pair_Body_SHA256"]),
            "Scene_Max_Position_Error_m": scene.get("max_position_error_m"),
            "Scene_Max_Orientation_Error_deg": scene.get("max_orientation_error_deg"),
            "Scene_Max_AABB_Error_m": scene.get("max_aabb_error_m"),
            "Initial_Joint_Max_Error_rad": scene.get("max_initial_joint_error_rad"),
            "OFF_Diagnostic_Centroid_Distance_m": off_distance,
            "ON_Diagnostic_Centroid_Distance_m": on_distance,
            "Paired_Diagnostic_Distance_Difference_ON_minus_OFF_m": (
                on_distance - off_distance
                if off_distance is not None and on_distance is not None else None),
            "OFF_Executed_Blackout_Count": (
                off.get("Executed_Blackout_Count") if off else None),
            "ON_Executed_Blackout_Count": (
                on.get("Executed_Blackout_Count") if on else None),
            "OFF_Blackout_Exposure_Complete": (
                off.get("Blackout_Exposure_Complete") if off else None),
            "ON_Blackout_Exposure_Complete": (
                on.get("Blackout_Exposure_Complete") if on else None),
            "Clock_Crosswalk_Complete_Both": (
                complete
                and off["Executed_Blackout_Clock_Crosswalk_Complete"]
                and on["Executed_Blackout_Clock_Crosswalk_Complete"]),
            "OFF_Total_Host_Blackout_Duration_s": (
                off.get("Total_Host_Blackout_Duration_s") if off else None),
            "ON_Total_Host_Blackout_Duration_s": (
                on.get("Total_Host_Blackout_Duration_s") if on else None),
            "OFF_Total_TTL_Steady_Blackout_Duration_s": (
                off.get("Total_TTL_Steady_Blackout_Duration_s")
                if off else None),
            "ON_Total_TTL_Steady_Blackout_Duration_s": (
                on.get("Total_TTL_Steady_Blackout_Duration_s")
                if on else None),
            "OFF_Total_ROS_Blackout_Duration_s": (
                off.get("Total_ROS_Blackout_Duration_s") if off else None),
            "ON_Total_ROS_Blackout_Duration_s": (
                on.get("Total_ROS_Blackout_Duration_s") if on else None),
            "OFF_Total_Simulated_Blackout_Duration_s": (
                off_sim_duration if off else None),
            "ON_Total_Simulated_Blackout_Duration_s": (
                on_sim_duration if on else None),
            "Paired_Simulated_Blackout_Duration_Difference_s": (
                on_sim_duration - off_sim_duration if complete else None),
            "OFF_Contact_Primary_Observed": (
                off.get("Contact_Primary_Observed") if off else None),
            "ON_Contact_Primary_Observed": (
                on.get("Contact_Primary_Observed") if on else None),
            "OFF_New_Contact": off.get(
                "Any_New_Unintended_GT_Contact_During_Affected_Carry") if off else None,
            "ON_New_Contact": on.get(
                "Any_New_Unintended_GT_Contact_During_Affected_Carry") if on else None,
            "OFF_Adverse": off.get("Adverse_Failure_Or_New_Contact") if off else None,
            "ON_Adverse": on.get("Adverse_Failure_Or_New_Contact") if on else None,
            "OFF_Retry_Triggered": off.get("Retry_Triggered") if off else None,
            "ON_Retry_Triggered": on.get("Retry_Triggered") if on else None,
            "OFF_Retry_Type": off.get("Retry_Type") if off else None,
            "ON_Retry_Type": on.get("Retry_Type") if on else None,
            "OFF_Retry_Succeeded": off.get("Retry_Succeeded") if off else None,
            "ON_Retry_Succeeded": on.get("Retry_Succeeded") if on else None,
        })
    _write_csv(run_dir / "e2a_pairs_v2_6.csv", pairs)
    differences = [
                   row["Paired_Diagnostic_Distance_Difference_ON_minus_OFF_m"]
                   for row in pairs
                   if row[
                       "Paired_Diagnostic_Distance_Difference_ON_minus_OFF_m"]
                   is not None]
    simulated_duration_differences = [
        float(row["Paired_Simulated_Blackout_Duration_Difference_s"])
        for row in pairs
        if row["Paired_Simulated_Blackout_Duration_Difference_s"] is not None
    ]
    valid_trials = [row for row in trials if row["Contact_Recorder_Valid"]]
    contract = json.loads((
        run_dir / "contract_and_endpoint_spec.json").read_text(
            encoding="utf-8"))
    scheduled_pairs = int(contract["analysis"]["scheduled_pairs"])
    summary = {
        "schema_version": "e2a.analysis_summary.v2.6",
        "scheduled_pairs": scheduled_pairs,
        "observed_trials": len(trials),
        "complete_pairs": sum(bool(row["Pair_Complete"]) for row in pairs),
        "diagnostic_distance_complete_pairs": len(differences),
        "paired_diagnostic_distance_mean_difference_m": (
            statistics.fmean(differences) if differences else None),
        "paired_diagnostic_distance_median_difference_m": (
            statistics.median(differences) if differences else None),
        "paired_diagnostic_distance_sd_m": (
            statistics.stdev(differences) if len(differences) >= 2 else None),
        "paired_simulated_blackout_duration_difference_mean_s": (
            statistics.fmean(simulated_duration_differences)
            if simulated_duration_differences else None),
        "paired_simulated_blackout_duration_difference_max_abs_s": (
            max(map(abs, simulated_duration_differences))
            if simulated_duration_differences else None),
        "contact_recorder_valid_trials": len(valid_trials),
        "contact_primary_observed_trials": sum(
            row["Contact_Primary_Observed"] for row in trials),
        "pre_treatment_contact_contaminated_trials": sum(
            not row["PreTreatment_Relevant_GT_Contact_Free"]
            for row in trials),
        "full_three_blackout_exposure_trials": sum(
            row["Blackout_Exposure_Complete"] for row in trials),
        "carry_reached_trials": sum(
            row["Reached_Carry"] for row in trials),
        "pre_carry_terminal_trials": sum(
            row["PreCarry_Terminal_Outcome"] for row in trials),
        "blackout_eligibility_qc_pass_trials": sum(
            row["Blackout_Eligibility_QC_Pass"] for row in trials),
        "recovery_qc_applicable_trials": sum(
            row["Recovery_QC_Applicable"] for row in trials),
        "recovery_qc_pass_trials": sum(
            row["Recovery_QC_Pass"] is True for row in trials),
        "clock_crosswalk_complete_trials": sum(
            row["Executed_Blackout_Clock_Crosswalk_Complete"] is True
            for row in trials),
        "recovery_chain_complete_trials": sum(
            row["Recovery_QC_Pass"] is True
            for row in trials),
        "recovery_before_next_blackout_trials": sum(
            row["Recovery_QC_Pass"] is True
            for row in trials),
        "identity_binding_valid_trials": sum(
            row["Identity_Binding_Valid"] for row in trials),
        "OFF_new_contact_count": sum(
            row["Condition"] == "OFF"
            and row["Any_New_Unintended_GT_Contact_During_Affected_Carry"]
            is True
            for row in valid_trials),
        "ON_new_contact_count": sum(
            row["Condition"] == "ON"
            and row["Any_New_Unintended_GT_Contact_During_Affected_Carry"]
            is True
            for row in valid_trials),
        "OFF_success_count": sum(
            row["Condition"] == "OFF" and row["Success"] for row in trials),
        "ON_success_count": sum(
            row["Condition"] == "ON" and row["Success"] for row in trials),
        "OFF_retry_triggered_count": sum(
            row["Condition"] == "OFF" and row["Retry_Triggered"]
            for row in trials),
        "ON_retry_triggered_count": sum(
            row["Condition"] == "ON" and row["Retry_Triggered"]
            for row in trials),
        "OFF_retry_succeeded_count": sum(
            row["Condition"] == "OFF" and row["Retry_Succeeded"] is True
            for row in trials),
        "ON_retry_succeeded_count": sum(
            row["Condition"] == "ON" and row["Retry_Succeeded"] is True
            for row in trials),
        "final_run_complete": (
            len(trials) == scheduled_pairs * 2
            and len(pairs) == scheduled_pairs
            and all(row["Pair_Complete"] and row["Scene_Seed_Equal"] for row in pairs)
            and all(row["Scene_Equality_Pass"] for row in pairs)
            and all(row["Identity_Binding_Valid_Both"] for row in pairs)
            and all(row["Identity_Object_Set_Equal"] for row in pairs)
            and all(row["Canonical_Pair_Body_Equal"] for row in pairs)
            and all(row["Contact_Stream_Valid"] for row in trials)
            and all(row["Placement_Phase_Classification_Valid"]
                    for row in trials)
            and all(row["Blackout_Eligibility_QC_Pass"] for row in trials)
            and all(
                not row["Reached_Carry"] or row["Recovery_QC_Pass"] is True
                for row in trials)),
    }
    (run_dir / "analysis_summary_v2_6.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    summary = analyze(args.run_dir.resolve())
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["final_run_complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
