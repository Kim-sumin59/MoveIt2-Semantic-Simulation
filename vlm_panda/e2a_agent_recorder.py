"""Run-scoped E2a event recorder used only behind the E2a master gate."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Mapping
import copy

from e2a_protocol import (
    BLACKOUT_ONSETS_SEC,
    E2A_CONFIG_ENV,
    canonical_sha256,
    exact_frozen_policy_fields,
    load_trial_config,
)
from e2a_shared_state import E2ASharedState


_E2A_REQUIRED_OBJECT_IDS = {
    "banana", "plate", "mug", "spam_meat_can", "mustard",
}


def _semantic_object_id(tag: Any) -> str:
    text = str(tag).strip().lower()
    match = re.fullmatch(r"(.+)_([0-9]+)", text)
    return match.group(1) if match else text


def _command_identity_bindings(command: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    candidates: list[Mapping[str, Any]] = []
    for key in ("target", "destination"):
        value = command.get(key)
        if isinstance(value, Mapping):
            candidates.append(value)
    obstacles = command.get("obstacles", [])
    if isinstance(obstacles, list):
        candidates.extend(item for item in obstacles if isinstance(item, Mapping))
    bindings: dict[str, dict[str, Any]] = {}
    unexpected: set[str] = set()
    for item in candidates:
        object_id = _semantic_object_id(item.get("tag", ""))
        if object_id not in _E2A_REQUIRED_OBJECT_IDS:
            if object_id:
                unexpected.add(object_id)
            continue
        uid = item.get("uid")
        if isinstance(uid, bool) or not isinstance(uid, int):
            raise ValueError(f"E2A_RUNTIME_UID_INVALID:{object_id}")
        binding = {"tag": str(item["tag"]), "uid": int(uid)}
        previous = bindings.get(object_id)
        if previous is not None and previous != binding:
            raise ValueError(f"E2A_RUNTIME_UID_CONFLICT:{object_id}")
        bindings[object_id] = binding
    if unexpected:
        raise ValueError(
            "E2A_UNEXPECTED_LIVE_OBJECT_IDENTITIES:" + ",".join(sorted(unexpected)))
    missing = sorted(_E2A_REQUIRED_OBJECT_IDS - set(bindings))
    if missing:
        raise ValueError("E2A_RUNTIME_UID_BINDING_INCOMPLETE:" + ",".join(missing))
    return bindings


def _rebind_frozen_identities(
    frozen: Mapping[str, Any], current: Mapping[str, Any]
) -> dict[str, Any]:
    """Rebind process-local UIDs without changing frozen geometry or policy."""
    rebound = copy.deepcopy(dict(frozen))
    bindings = _command_identity_bindings(current)
    for key in ("target", "destination"):
        item = rebound.get(key)
        if isinstance(item, dict):
            object_id = _semantic_object_id(item.get("tag", ""))
            if object_id not in bindings:
                raise ValueError(f"E2A_FROZEN_IDENTITY_UNKNOWN:{object_id}")
            item.update(bindings[object_id])
    obstacles = rebound.get("obstacles", [])
    if not isinstance(obstacles, list):
        raise ValueError("E2A_FROZEN_OBSTACLES_NOT_ARRAY")
    for item in obstacles:
        if not isinstance(item, dict):
            raise ValueError("E2A_FROZEN_OBSTACLE_NOT_OBJECT")
        object_id = _semantic_object_id(item.get("tag", ""))
        if object_id not in bindings:
            raise ValueError(f"E2A_FROZEN_IDENTITY_UNKNOWN:{object_id}")
        item.update(bindings[object_id])
    return rebound


def _canonical_pair_body(command: Mapping[str, Any]) -> dict[str, Any]:
    """Remove transport/process-local identity while retaining planner semantics."""
    def normalize(value: Any) -> Any:
        if isinstance(value, Mapping):
            result = {}
            for key, item in value.items():
                if key in {"command_id", "uid"}:
                    continue
                result[key] = (
                    _semantic_object_id(item) if key == "tag" else normalize(item))
            return result
        if isinstance(value, list):
            return [normalize(item) for item in value]
        return value
    return normalize(command)


_STATUS_TO_PHASE = {
    "APPROACH_START": "APPROACH",
    "PRE_CARRY": "PRE_CARRY",
    "CARRY_START": "PRE_CARRY_BARRIER",
    "CARRY_MOVE_START": "TTL_TREATMENT_BARRIER",
    "UNWIND_START": "UNWIND",
    "UNWIND_END": "PLACE_APPROACH",
    "CARRY_END": "PLACE_DESCEND_COMPLETE",
    "RETREAT_START": "RETREAT",
    "HOME_START": "HOME",
    "SUCCESS": "TERMINAL_SUCCESS",
    "ABORTED": "TERMINAL_FAILURE",
    "TIMEOUT": "TERMINAL_FAILURE",
    "CANCELED": "TERMINAL_FAILURE",
    "CANCELLED": "TERMINAL_FAILURE",
    "REJECTED": "TERMINAL_FAILURE",
}


def e2a_object_ttl_class(tag: str) -> str:
    """Return the frozen E2a temporal class for a prebound scene object.

    E2a manipulates banana and places it on plate; their geometry must remain
    available to activate the same task in both paired conditions.  Only the
    three non-target obstacles receive the experimental SHORT TTL treatment.
    """
    semantic_name = str(tag).lower().split("_", 1)[0]
    return "PERMANENT" if semantic_name in {"banana", "plate"} else "SHORT"


class E2AAgentRecorder:
    object_ttl_class = staticmethod(e2a_object_ttl_class)

    @classmethod
    def from_environment(cls) -> "E2AAgentRecorder | None":
        path = os.environ.get(E2A_CONFIG_ENV, "").strip()
        return cls(path) if path else None

    def __init__(self, config_path: str) -> None:
        self.config = load_trial_config(config_path)
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        self._events_path = self.config.output_dir / "agent_events.jsonl"
        self._command_path = self.config.output_dir / "planner_command.json"
        self._identity_path = self.config.output_dir / "identity_binding.json"
        self._terminal_path = self.config.output_dir / "e2a_agent_terminal.json"
        self._lock = threading.Lock()
        self._phase = "INITIALIZING"
        self._plan_id: str | None = None
        self._frozen_spatial_refresh: list[dict[str, Any]] = []
        self._blackout_refresh_suppressed = False
        self._post_blackout_refresh_active = False
        self._post_blackout_refresh_event_pending = False
        self._blackout_index: int | None = None
        self._blackout_state = "NOT_STARTED"
        self._blackout_reference_monotonic_ns: int | None = None
        self._blackout_event_monotonic_ns: int | None = None
        self._post_blackout_refresh_index: int | None = None
        self._shm = E2ASharedState(self.config.shared_memory_name, create=False)
        self.record("AGENT_E2A_ACTIVATED", phase=self._phase)

    def _shared_document(self, status: str) -> dict[str, Any]:
        return {
            "schema_version": "e2a.shared_state.v2.5",
            "run_id": self.config.run_id,
            "trial_id": self.config.trial_id,
            "condition": self.config.condition,
            "phase": self._phase,
            "status": status,
            "plan_id": self._plan_id,
            "blackout_index": self._blackout_index,
            "blackout_state": self._blackout_state,
            "blackout_reference_monotonic_ns": (
                self._blackout_reference_monotonic_ns),
            "blackout_event_monotonic_ns": self._blackout_event_monotonic_ns,
            "updated_monotonic_ns": time.monotonic_ns(),
        }

    def record(self, event: str, **fields: Any) -> None:
        document = {
            "schema_version": "e2a.agent_event.v2.5",
            "run_id": self.config.run_id,
            "trial_id": self.config.trial_id,
            "pair_slot_id": self.config.pair_slot_id,
            "condition": self.config.condition,
            "event": event,
            "phase": self._phase,
            "plan_id": self._plan_id,
            "wall_time_utc": datetime.now(timezone.utc).isoformat(),
            "wall_time_ns": time.time_ns(),
            "monotonic_time_ns": time.monotonic_ns(),
            **fields,
        }
        line = json.dumps(document, sort_keys=True, allow_nan=False)
        with self._lock:
            with self._events_path.open("a", encoding="utf-8") as stream:
                stream.write(line + "\n")
            self._shm.write(self._shared_document(event))

    def status(self, payload: Mapping[str, Any]) -> None:
        status = str(payload.get("status", ""))
        self._phase = _STATUS_TO_PHASE.get(status, self._phase)
        if status == "CARRY_MOVE_START":
            # Stop pair-frozen spatial refresh at the treatment boundary.
            # BLACKOUT_EFFECTIVE_END resumes the same frozen geometry so the
            # experiment remains a temporary perception dropout.
            self._blackout_refresh_suppressed = True
        self.record("EXECUTION_STATUS_RECEIVED", raw=dict(payload), status=status)

    def terminal_failure(
        self, *, final_status: str, failed_step: Any, reason: Any
    ) -> None:
        """End only the E2a recorder when retry handling cannot continue."""
        fields = {
            "status": "ABORTED",
            "final_status": str(final_status),
            "failed_step": None if failed_step is None else str(failed_step),
            "reason": None if reason is None else str(reason),
            "source": "E2A_AGENT_TERMINAL_HANDSHAKE",
        }
        self._phase = "TERMINAL_FAILURE"
        self.record("E2A_TERMINAL_FAILURE", **fields)
        document = {
            "schema_version": "e2a.agent_terminal.v2.5",
            "run_id": self.config.run_id,
            "trial_id": self.config.trial_id,
            "condition": self.config.condition,
            "wall_time_utc": datetime.now(timezone.utc).isoformat(),
            "wall_time_ns": time.time_ns(),
            "monotonic_time_ns": time.monotonic_ns(),
            **fields,
        }
        temporary = self._terminal_path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, self._terminal_path)

    def arm_blackout_schedule(self, reference_monotonic_ns: int) -> None:
        if self._blackout_reference_monotonic_ns is not None:
            return
        self._blackout_reference_monotonic_ns = int(reference_monotonic_ns)
        for blackout_index, onset_sec in enumerate(
                self.config.blackout_onsets_sec, 1):
            start_ns = int(reference_monotonic_ns + onset_sec * 1.0e9)
            end_ns = int(
                start_ns + self.config.blackout_duration_sec * 1.0e9)
            self.record(
                "BLACKOUT_REQUESTED",
                blackout_index=blackout_index,
                scheduled_onset_sec=float(onset_sec),
                scheduled_start_monotonic_ns=start_ns,
                scheduled_end_monotonic_ns=end_ns,
                blackout_duration_sec=self.config.blackout_duration_sec,
                recovery_shield_sec=self.config.recovery_shield_sec,
                scheduler_clock="python.time.monotonic_ns",
                ttl_clock_contract="std::chrono::steady_clock",
            )

    def blackout_effective_start(
        self, blackout_index: int, scheduled_start_monotonic_ns: int,
        deadline_monotonic_ns: int,
    ) -> None:
        if blackout_index < 1 or blackout_index > len(BLACKOUT_ONSETS_SEC):
            raise ValueError("E2A_BLACKOUT_INDEX_OUT_OF_RANGE")
        self._blackout_index = int(blackout_index)
        self._blackout_state = "EFFECTIVE"
        self._blackout_event_monotonic_ns = time.monotonic_ns()
        self._blackout_refresh_suppressed = True
        self._post_blackout_refresh_active = False
        self._post_blackout_refresh_event_pending = False
        self.record(
            "BLACKOUT_EFFECTIVE_START",
            blackout_index=int(blackout_index),
            scheduled_onset_sec=float(
                self.config.blackout_onsets_sec[blackout_index - 1]),
            scheduled_start_monotonic_ns=int(scheduled_start_monotonic_ns),
            deadline_monotonic_ns=int(deadline_monotonic_ns),
            blackout_duration_sec=self.config.blackout_duration_sec,
            scheduler_clock="python.time.monotonic_ns",
            ttl_clock_contract="std::chrono::steady_clock",
        )

    def blackout_effective_end(
        self, blackout_index: int, scheduled_end_monotonic_ns: int,
    ) -> None:
        if self._blackout_index != blackout_index:
            raise ValueError("E2A_BLACKOUT_END_INDEX_MISMATCH")
        self._blackout_state = "RECOVERY"
        self._blackout_event_monotonic_ns = time.monotonic_ns()
        self._blackout_refresh_suppressed = False
        self._post_blackout_refresh_active = True
        self._post_blackout_refresh_event_pending = True
        self._post_blackout_refresh_index = int(blackout_index)
        self.record(
            "BLACKOUT_EFFECTIVE_END",
            blackout_index=int(blackout_index),
            scheduled_end_monotonic_ns=int(scheduled_end_monotonic_ns),
            scheduler_clock="python.time.monotonic_ns",
            ttl_clock_contract="std::chrono::steady_clock",
        )

    def identity_binding(self, **fields: Any) -> None:
        assignments = fields.get("assignments")
        if not isinstance(assignments, list):
            raise ValueError("E2A_IDENTITY_ASSIGNMENTS_NOT_ARRAY")
        object_ids = {str(row.get("object_id")) for row in assignments
                      if isinstance(row, Mapping)}
        if object_ids != _E2A_REQUIRED_OBJECT_IDS:
            raise ValueError("E2A_IDENTITY_ASSIGNMENTS_INCOMPLETE")
        document = {
            "schema_version": "e2a.identity_binding.v2.5",
            "run_id": self.config.run_id,
            "trial_id": self.config.trial_id,
            "pair_slot_id": self.config.pair_slot_id,
            "condition": self.config.condition,
            **fields,
        }
        document["binding_sha256"] = canonical_sha256(document)
        self._identity_path.write_text(
            json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8")
        self.record("E2A_PREBOUND_TARGET_DESTINATION_READY", **fields)

    def command(self, command: Mapping[str, Any]) -> dict[str, Any]:
        command = dict(command)
        task_type = command.get("task_type")
        if task_type == "PICK_AND_PLACE":
            if not exact_frozen_policy_fields(command):
                raise ValueError("E2A_PLANNER_COMMAND_POLICY_FIELDS_NOT_FROZEN")
        elif task_type == "CARRY_ONLY":
            if (command.get("policy_ttl") != self.config.policy_ttl_sec
                    or command.get("target", {}).get(
                        "kinematics", {}).get("keep_upright") is not True):
                raise ValueError("E2A_RETRY_POLICY_FIELDS_NOT_FROZEN")
        else:
            raise ValueError("E2A_UNSUPPORTED_TASK_TYPE")
        target = command.get("target", {})
        destination = command.get("destination", {})
        if str(target.get("tag", "")).lower().split("_")[0] != "banana":
            raise ValueError("E2A_TARGET_NOT_BANANA")
        if str(destination.get("tag", "")).lower().split("_")[0] != "plate":
            raise ValueError("E2A_DESTINATION_NOT_PLATE")
        self._plan_id = str(command.get("command_id"))
        if task_type == "PICK_AND_PLACE" and self.config.frozen_command_path:
            frozen_path = self.config.frozen_command_path
            frozen_path.parent.mkdir(parents=True, exist_ok=True)
            if frozen_path.exists():
                frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
                if not isinstance(frozen, dict):
                    raise ValueError("E2A_FROZEN_COMMAND_ROOT_NOT_OBJECT")
                frozen = _rebind_frozen_identities(frozen, command)
                frozen["command_id"] = command["command_id"]
                if not exact_frozen_policy_fields(frozen):
                    raise ValueError("E2A_FROZEN_COMMAND_POLICY_INVALID")
                pair_body_sha256 = canonical_sha256(_canonical_pair_body(frozen))
                command = frozen
                self.record(
                    "FROZEN_PLANNER_COMMAND_REPLAYED",
                    frozen_command_path=str(frozen_path),
                    canonical_pair_body_sha256=pair_body_sha256,
                    runtime_identity_bindings=_command_identity_bindings(command))
            else:
                _command_identity_bindings(command)
                temporary = frozen_path.with_suffix(frozen_path.suffix + ".tmp")
                temporary.write_text(
                    json.dumps(command, indent=2, sort_keys=True, allow_nan=False)
                    + "\n", encoding="utf-8")
                os.replace(temporary, frozen_path)
                pair_body_sha256 = canonical_sha256(_canonical_pair_body(command))
                self.record(
                    "FROZEN_PLANNER_COMMAND_CAPTURED",
                    frozen_command_path=str(frozen_path),
                    canonical_pair_body_sha256=pair_body_sha256,
                    runtime_identity_bindings=_command_identity_bindings(command))
        command_path = (self._command_path if task_type == "PICK_AND_PLACE"
                        else self.config.output_dir / "retry_command.json")
        command_path.write_text(
            json.dumps(dict(command), indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8")
        if task_type == "PICK_AND_PLACE":
            refresh = []
            for obstacle in command.get("obstacles", []):
                if not isinstance(obstacle, dict):
                    continue
                tag = str(obstacle.get("tag", "")).lower()
                if (obstacle.get("action") == "REMOVE"
                        or tag.split("_", 1)[0] in {"banana", "plate"}):
                    continue
                frozen = copy.deepcopy(obstacle)
                frozen["action"] = "MOVE"
                refresh.append(frozen)
            self._frozen_spatial_refresh = refresh
        self.record(
            "PLANNER_COMMAND_VALIDATED" if task_type == "PICK_AND_PLACE"
            else "RETRY_COMMAND_VALIDATED",
            command=dict(command))
        return command

    def frozen_spatial_refresh(self) -> dict[str, Any] | None:
        """Return pair-frozen geometry outside the temporary blackout."""
        if not self._frozen_spatial_refresh:
            return None
        if self._blackout_refresh_suppressed:
            return None
        if self._phase in {
                "PLACE_DESCEND_COMPLETE", "RETREAT", "HOME",
                "TERMINAL_SUCCESS", "TERMINAL_FAILURE"}:
            return None
        obstacles = copy.deepcopy(self._frozen_spatial_refresh)
        if self._post_blackout_refresh_active:
            for obstacle in obstacles:
                obstacle["action"] = "ADD"
                obstacle["source"] = "e2a_post_blackout_frozen_refresh"
        return {"obstacles": obstacles}

    def spatial_refresh_published(self, payload: Mapping[str, Any]) -> None:
        """Record the first spatial publish after the blackout actually ends."""
        if not self._post_blackout_refresh_event_pending:
            return
        with self._lock:
            if not self._post_blackout_refresh_event_pending:
                return
            self._post_blackout_refresh_event_pending = False
        obstacles = payload.get("obstacles", [])
        self.record(
            "POST_BLACKOUT_REFRESH_PUBLISHED",
            blackout_index=self._post_blackout_refresh_index,
            obstacle_count=len(obstacles) if isinstance(obstacles, list) else 0,
            tags=[str(item.get("tag", "")) for item in obstacles
                  if isinstance(item, Mapping)],
            requested_action="ADD",
        )

    def close(self) -> None:
        self.record("AGENT_E2A_CLOSED")
        self._shm.close()
