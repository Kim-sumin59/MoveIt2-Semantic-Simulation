"""Pure-Python protocol helpers for the E2a paired Object-TTL experiment.

This module intentionally has no ROS, Isaac Sim, MoveIt, NumPy, or model
dependencies.  It is imported by the E2a runner, the Isaac-side observer, and
unit tests so every component validates exactly the same activation envelope.
Nothing in this module is activated by importing it.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
from typing import Any, Iterable, Mapping, Sequence


E2A_SCHEMA_VERSION = "e2a.trial.v2.5"
E2A_PROTOCOL_VERSION = "E2A_RECURRENT_GT_V2_5"
E2A_CONFIG_ENV = "MOVEIT2_SEMANTIC_CONTRACT_E2A_CONFIG"
E2A_ENABLED_ENV = "MOVEIT2_SEMANTIC_CONTRACT_E2A_EXPERIMENT_ENABLED"
E2A_SCENE_SEED_ENV = "MOVEIT2_SEMANTIC_CONTRACT_E2A_SCENE_SEED"

Q2S1_OBSTACLE_COUNT = 3
Q2S1_X_BOUNDS_M = (0.2, 0.6)
Q2S1_Y_BOUNDS_M = (-0.15, 0.15)
Q2S1_MIN_CENTER_DISTANCE_M = 0.15
Q2S1_MAX_PLACEMENT_ATTEMPTS = 10_000

FROZEN_TASK_TYPE = "PICK_AND_PLACE"
FROZEN_TARGET = "banana"
FROZEN_DESTINATION = "plate"
FROZEN_KEEP_UPRIGHT = True
FROZEN_POLICY_TTL_SEC = 90
BLACKOUT_DURATION_SEC = 1.6
RECOVERY_SHIELD_SEC = 2.0
BLACKOUT_ONSETS_SEC = (0.0, 3.6, 7.2)
SCHEDULED_BLACKOUT_COUNT = len(BLACKOUT_ONSETS_SEC)

_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_TRIAL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


def nearest_rank_percentile_ns(
        values: Sequence[int], percentile: float) -> int | None:
    """Return an exact nearest-rank percentile for non-negative durations."""
    if not values:
        return None
    if not 0.0 < percentile <= 1.0:
        raise ValueError("percentile must be in (0,1]")
    if any(isinstance(value, bool) or int(value) < 0 for value in values):
        raise ValueError("duration values must be non-negative integers")
    ordered = sorted(int(value) for value in values)
    rank = max(1, int(math.ceil(percentile * len(ordered))))
    return ordered[rank - 1]


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"E2A_DUPLICATE_JSON_KEY:{key}")
        result[key] = value
    return result


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def load_json_strict(path: str | os.PathLike[str]) -> dict[str, Any]:
    source = Path(path).expanduser().resolve()
    with source.open("r", encoding="utf-8") as stream:
        value = json.load(stream, object_pairs_hook=_reject_duplicate_keys)
    if not isinstance(value, dict):
        raise ValueError("E2A_CONFIG_ROOT_MUST_BE_OBJECT")
    return value


def _finite_number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"E2A_{field.upper()}_MUST_BE_NUMBER")
    converted = float(value)
    if not math.isfinite(converted):
        raise ValueError(f"E2A_{field.upper()}_MUST_BE_FINITE")
    return converted


@dataclass(frozen=True)
class E2ATrialConfig:
    source_path: Path
    run_id: str
    trial_id: str
    pair_slot_id: str
    condition: str
    scene_seed: int
    output_dir: Path
    shared_memory_name: str
    frozen_command_path: Path | None
    config_sha256: str
    blackout_duration_sec: float = BLACKOUT_DURATION_SEC
    blackout_onsets_sec: tuple[float, ...] = BLACKOUT_ONSETS_SEC
    recovery_shield_sec: float = RECOVERY_SHIELD_SEC
    keep_upright: bool = FROZEN_KEEP_UPRIGHT
    policy_ttl_sec: int = FROZEN_POLICY_TTL_SEC

    @property
    def ttl_disabled(self) -> bool:
        return self.condition == "OFF"


def load_trial_config(
    path: str | os.PathLike[str], *, require_enabled: bool = True
) -> E2ATrialConfig:
    document = load_json_strict(path)
    allowed = {
        "schema_version",
        "protocol_version",
        "enabled",
        "run_id",
        "trial_id",
        "pair_slot_id",
        "condition",
        "scene_seed",
        "output_dir",
        "shared_memory_name",
        "frozen_command_path",
        "blackout_duration_sec",
        "blackout_onsets_sec",
        "recovery_shield_sec",
        "keep_upright",
        "policy_ttl_sec",
        "config_sha256",
    }
    unknown = sorted(set(document) - allowed)
    if unknown:
        raise ValueError(f"E2A_CONFIG_UNKNOWN_FIELDS:{','.join(unknown)}")
    if document.get("schema_version") != E2A_SCHEMA_VERSION:
        raise ValueError("E2A_SCHEMA_VERSION_MISMATCH")
    if document.get("protocol_version") != E2A_PROTOCOL_VERSION:
        raise ValueError("E2A_PROTOCOL_VERSION_MISMATCH")
    if not isinstance(document.get("enabled"), bool):
        raise ValueError("E2A_ENABLED_MUST_BE_BOOLEAN")
    if require_enabled and not document["enabled"]:
        raise ValueError("E2A_EXPERIMENT_NOT_ENABLED")

    expected_hash = document.get("config_sha256")
    if not isinstance(expected_hash, str) or not re.fullmatch(
        r"[0-9a-f]{64}", expected_hash
    ):
        raise ValueError("E2A_CONFIG_SHA256_INVALID")
    hash_body = dict(document)
    hash_body.pop("config_sha256", None)
    actual_hash = canonical_sha256(hash_body)
    if actual_hash != expected_hash:
        raise ValueError(
            f"E2A_CONFIG_SHA256_MISMATCH:expected={expected_hash}:actual={actual_hash}"
        )

    run_id = document.get("run_id")
    trial_id = document.get("trial_id")
    pair_slot_id = document.get("pair_slot_id")
    if not isinstance(run_id, str) or not _RUN_ID_RE.fullmatch(run_id):
        raise ValueError("E2A_RUN_ID_INVALID")
    if not isinstance(trial_id, str) or not _TRIAL_ID_RE.fullmatch(trial_id):
        raise ValueError("E2A_TRIAL_ID_INVALID")
    if not isinstance(pair_slot_id, str) or not _TRIAL_ID_RE.fullmatch(
        pair_slot_id
    ):
        raise ValueError("E2A_PAIR_SLOT_ID_INVALID")

    condition = document.get("condition")
    if condition not in {"OFF", "ON"}:
        raise ValueError("E2A_CONDITION_MUST_BE_OFF_OR_ON")
    scene_seed = document.get("scene_seed")
    if (
        isinstance(scene_seed, bool)
        or not isinstance(scene_seed, int)
        or scene_seed < 0
        or scene_seed > (2**63 - 1)
    ):
        raise ValueError("E2A_SCENE_SEED_INVALID")

    blackout = _finite_number(
        document.get("blackout_duration_sec"), "blackout_duration_sec"
    )
    if abs(blackout - BLACKOUT_DURATION_SEC) > 1.0e-12:
        raise ValueError("E2A_BLACKOUT_DURATION_NOT_FROZEN_1_6")
    onsets_raw = document.get("blackout_onsets_sec")
    if not isinstance(onsets_raw, list):
        raise ValueError("E2A_BLACKOUT_ONSETS_MUST_BE_ARRAY")
    onsets = tuple(
        _finite_number(value, f"blackout_onsets_sec_{index}")
        for index, value in enumerate(onsets_raw)
    )
    if len(onsets) != SCHEDULED_BLACKOUT_COUNT or any(
            abs(actual - expected) > 1.0e-12
            for actual, expected in zip(onsets, BLACKOUT_ONSETS_SEC)):
        raise ValueError("E2A_BLACKOUT_ONSETS_NOT_FROZEN_0_3_6_7_2")
    if any(right <= left for left, right in zip(onsets, onsets[1:])):
        raise ValueError("E2A_BLACKOUT_ONSETS_NOT_STRICTLY_INCREASING")
    shield = _finite_number(
        document.get("recovery_shield_sec"), "recovery_shield_sec")
    if abs(shield - RECOVERY_SHIELD_SEC) > 1.0e-12:
        raise ValueError("E2A_RECOVERY_SHIELD_NOT_FROZEN_2_0")
    for left, right in zip(onsets, onsets[1:]):
        if abs((right - left - blackout) - shield) > 1.0e-12:
            raise ValueError("E2A_BLACKOUT_SCHEDULE_SHIELD_MISMATCH")
    if document.get("keep_upright") is not FROZEN_KEEP_UPRIGHT:
        raise ValueError("E2A_KEEP_UPRIGHT_MUST_BE_TRUE")
    policy_ttl = document.get("policy_ttl_sec")
    if isinstance(policy_ttl, bool) or policy_ttl != FROZEN_POLICY_TTL_SEC:
        raise ValueError("E2A_POLICY_TTL_MUST_BE_90")

    output_dir_raw = document.get("output_dir")
    if not isinstance(output_dir_raw, str) or not output_dir_raw:
        raise ValueError("E2A_OUTPUT_DIR_INVALID")
    output_dir = Path(output_dir_raw).expanduser().resolve()
    shared_name = document.get("shared_memory_name")
    if not isinstance(shared_name, str) or not re.fullmatch(
        r"[A-Za-z0-9_.-]{1,128}", shared_name
    ):
        raise ValueError("E2A_SHARED_MEMORY_NAME_INVALID")

    frozen_path_raw = document.get("frozen_command_path")
    frozen_path: Path | None
    if frozen_path_raw is None:
        frozen_path = None
    elif isinstance(frozen_path_raw, str) and frozen_path_raw:
        frozen_path = Path(frozen_path_raw).expanduser().resolve()
    else:
        raise ValueError("E2A_FROZEN_COMMAND_PATH_INVALID")

    return E2ATrialConfig(
        source_path=Path(path).expanduser().resolve(),
        run_id=run_id,
        trial_id=trial_id,
        pair_slot_id=pair_slot_id,
        condition=condition,
        scene_seed=scene_seed,
        output_dir=output_dir,
        shared_memory_name=shared_name,
        frozen_command_path=frozen_path,
        config_sha256=actual_hash,
        blackout_duration_sec=blackout,
        blackout_onsets_sec=onsets,
        recovery_shield_sec=shield,
        keep_upright=True,
        policy_ttl_sec=FROZEN_POLICY_TTL_SEC,
    )


def build_trial_config_document(
    *,
    run_id: str,
    trial_id: str,
    pair_slot_id: str,
    condition: str,
    scene_seed: int,
    output_dir: str | os.PathLike[str],
    shared_memory_name: str,
    frozen_command_path: str | os.PathLike[str] | None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "schema_version": E2A_SCHEMA_VERSION,
        "protocol_version": E2A_PROTOCOL_VERSION,
        "enabled": True,
        "run_id": run_id,
        "trial_id": trial_id,
        "pair_slot_id": pair_slot_id,
        "condition": condition,
        "scene_seed": scene_seed,
        "output_dir": str(Path(output_dir).expanduser().resolve()),
        "shared_memory_name": shared_memory_name,
        "frozen_command_path": (
            str(Path(frozen_command_path).expanduser().resolve())
            if frozen_command_path is not None
            else None
        ),
        "blackout_duration_sec": BLACKOUT_DURATION_SEC,
        "blackout_onsets_sec": list(BLACKOUT_ONSETS_SEC),
        "recovery_shield_sec": RECOVERY_SHIELD_SEC,
        "keep_upright": FROZEN_KEEP_UPRIGHT,
        "policy_ttl_sec": FROZEN_POLICY_TTL_SEC,
    }
    body["config_sha256"] = canonical_sha256(body)
    return body


def active_blackout_index(
    elapsed_sec: float,
    *,
    onsets_sec: Sequence[float] = BLACKOUT_ONSETS_SEC,
    duration_sec: float = BLACKOUT_DURATION_SEC,
) -> int | None:
    """Return the one-based blackout episode for half-open intervals.

    The helper is deliberately pure so the recurrent schedule can be tested
    without importing ROS or Isaac Sim.  A trial that terminates early simply
    never enters later scheduled intervals.
    """
    elapsed = _finite_number(elapsed_sec, "elapsed_sec")
    duration = _finite_number(duration_sec, "duration_sec")
    if duration <= 0.0:
        raise ValueError("E2A_BLACKOUT_DURATION_MUST_BE_POSITIVE")
    previous = -math.inf
    for index, value in enumerate(onsets_sec, 1):
        onset = _finite_number(value, f"onset_{index}")
        if onset <= previous:
            raise ValueError("E2A_BLACKOUT_ONSETS_NOT_STRICTLY_INCREASING")
        previous = onset
        if onset <= elapsed < onset + duration:
            return index
    return None


def generate_q2s1_obstacle_positions(
    scene_seed: int,
    *,
    count: int = Q2S1_OBSTACLE_COUNT,
    min_distance_m: float = Q2S1_MIN_CENTER_DISTANCE_M,
    max_attempts: int = Q2S1_MAX_PLACEMENT_ATTEMPTS,
) -> tuple[list[tuple[float, float]], list[int]]:
    """Generate Q2S1 obstacle XY positions using a local deterministic RNG."""
    if isinstance(scene_seed, bool) or not isinstance(scene_seed, int):
        raise ValueError("E2A_SCENE_SEED_INVALID")
    if count <= 0 or max_attempts <= 0:
        raise ValueError("E2A_PLACEMENT_ARGUMENT_INVALID")
    rng = random.Random(scene_seed)
    positions: list[tuple[float, float]] = []
    attempts_per_object: list[int] = []
    for object_index in range(count):
        for attempt in range(1, max_attempts + 1):
            position = (
                rng.uniform(*Q2S1_X_BOUNDS_M),
                rng.uniform(*Q2S1_Y_BOUNDS_M),
            )
            if all(
                math.hypot(
                    position[0] - existing[0],
                    position[1] - existing[1],
                )
                >= min_distance_m
                for existing in positions
            ):
                positions.append(position)
                attempts_per_object.append(attempt)
                break
        else:
            raise RuntimeError(
                "E2A_Q2S1_PLACEMENT_EXHAUSTED:"
                f"object_index={object_index}:max_attempts={max_attempts}"
            )
    return positions, attempts_per_object


def minimum_pairwise_center_distance(
    positions: Sequence[Sequence[float]],
) -> float:
    if len(positions) < 2:
        return math.inf
    return min(
        math.hypot(
            float(positions[i][0]) - float(positions[j][0]),
            float(positions[i][1]) - float(positions[j][1]),
        )
        for i in range(len(positions))
        for j in range(i + 1, len(positions))
    )


def primary_contact_from_separations(separations: Iterable[Any]) -> bool:
    for value in separations:
        try:
            converted = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(converted) and converted <= 0.0:
            return True
    return False


def canonical_collider_pair(path0: str, path1: str) -> tuple[str, str]:
    if not path0 or not path1:
        raise ValueError("E2A_COLLIDER_PATH_EMPTY")
    return tuple(sorted((str(path0), str(path1))))


def exact_frozen_policy_fields(command: Mapping[str, Any]) -> bool:
    try:
        return (
            command["task_type"] == FROZEN_TASK_TYPE
            and command["policy_ttl"] == FROZEN_POLICY_TTL_SEC
            and command["target"]["kinematics"]["keep_upright"] is True
        )
    except (KeyError, TypeError):
        return False
