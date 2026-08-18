"""Pure helpers shared by the production VLA agent and offline evaluations."""

from __future__ import annotations

import math
import json
import os
import re
from pathlib import Path
from typing import Iterable, Optional


PALIGEMMA_MODEL_ID = "google/paligemma-3b-mix-224"
GROUNDING_DINO_MODEL_ID = "IDEA-Research/grounding-dino-base"

NAMING_PROMPT = "<image> What is this object?"
UPRIGHT_PROMPT = (
    "<image> Is this a vessel designed to hold liquid? Answer one word only. yes or no."
)
PALIGEMMA_GENERATION_ARGUMENTS = {"max_new_tokens": 50}

PRODUCTION_ROBOT_KEYWORDS = frozenset(
    {
        "robot", "arm", "gripper", "joint", "link", "mechanism",
        "machine", "manipulator", "tool", "crane", "white", "panda",
    }
)
PRODUCTION_BAD_NAME_TOKENS = frozenset(
    {
        "yes", "no", "it", "a", "an", "the", "object", "item",
        "thing", "unanswerable", "", "identify", "what", "is", "this",
        "image",
    }
)
PRODUCTION_PARSER_VERSION = "q4-production-parser-v1"

COMMAND_SCHEMA_VERSION = 1
MAX_COMMAND_POLICY_TTL_SECONDS = (1 << 31) - 1
MAX_JSON_PAYLOAD_BYTES = 1024 * 1024
MAX_JSON_NESTING_DEPTH = 16
MAX_SPATIAL_OBSTACLE_COUNT = 128
COMMAND_ACTION_TO_TASK_TYPE = {
    "pick": "PICK",
    "pick_and_place": "PICK_AND_PLACE",
    "pour": "POUR",
    "slide": "SLIDE",
    "move_to": "MOVE_TO",
    "carry_only": "CARRY_ONLY",
}


def resolve_runtime_path(
    explicit_value: object,
    environment_name: Optional[str],
    default_value: object,
    *,
    must_exist: bool = False,
) -> Path:
    """Resolve CLI/ROS override, then environment, then compatible default."""
    if explicit_value is not None:
        value = str(explicit_value).strip()
        if not value:
            raise ValueError("runtime path override must be non-empty")
    else:
        value = ""
        if environment_name:
            value = os.environ.get(environment_name, "").strip()
        if not value:
            value = str(default_value).strip()
    if not value:
        raise ValueError("runtime path must be non-empty")
    path = Path(value).expanduser().resolve()
    if must_exist and not path.exists():
        raise FileNotFoundError(f"required runtime path does not exist: {path}")
    return path


def _require_pose(value: object, field_name: str) -> None:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{field_name} must be a three-element array")
    if any(
        isinstance(item, bool) or not isinstance(item, (int, float)) or
        not math.isfinite(float(item))
        for item in value
    ):
        raise ValueError(f"{field_name} must contain only finite numbers")


def _reject_unknown_fields(
    value: dict, allowed_fields: frozenset[str], field_name: str
) -> None:
    for key in value:
        if key not in allowed_fields:
            raise ValueError(f"{field_name} contains unknown field {key!r}")


def validate_json_payload_bounds(value: object, field_name: str) -> None:
    """Bound JSON-compatible payload size and nesting before publication."""
    def visit(current: object, depth: int, active: set[int]) -> None:
        if isinstance(current, (dict, list)):
            if depth > MAX_JSON_NESTING_DEPTH:
                raise ValueError(
                    f"{field_name} exceeds maximum JSON nesting depth")
            identity = id(current)
            if identity in active:
                raise ValueError(f"{field_name} contains a container cycle")
            active.add(identity)
            children = (
                current.values() if isinstance(current, dict) else current)
            for child in children:
                visit(child, depth + 1, active)
            active.remove(identity)

    visit(value, 1, set())
    try:
        serialized = json.dumps(
            value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} is not bounded JSON: {exc}") from exc
    if len(serialized.encode("utf-8")) > MAX_JSON_PAYLOAD_BYTES:
        raise ValueError(f"{field_name} exceeds maximum serialized size")


def validate_spatial_payload(obstacles: object) -> None:
    """Validate obstacle updates without changing legacy fallback semantics."""
    validate_json_payload_bounds(obstacles, "obstacles")
    if not isinstance(obstacles, list):
        raise ValueError("obstacles must be an array")
    if len(obstacles) > MAX_SPATIAL_OBSTACLE_COUNT:
        raise ValueError("obstacles exceeds maximum item count")

    for index, item in enumerate(obstacles):
        prefix = f"obstacles[{index}]"
        if not isinstance(item, dict):
            raise ValueError(f"{prefix} must be an object")
        _reject_unknown_fields(
            item,
            frozenset({
                "tag", "uid", "action", "source", "risk", "bbox_3d",
                "temporal",
            }),
            prefix,
        )
        for field_name in ("tag", "source", "risk"):
            if field_name in item and not isinstance(item[field_name], str):
                raise ValueError(f"{prefix}.{field_name} must be a string")

        action = item.get("action")
        if "action" in item:
            if not isinstance(action, str):
                raise ValueError(f"{prefix}.action must be a string")
            if action not in {"ADD", "MOVE", "REMOVE"}:
                raise ValueError(f"{prefix}.action is unsupported")

        if "temporal" in item:
            temporal = item["temporal"]
            if not isinstance(temporal, dict):
                raise ValueError(f"{prefix}.temporal must be an object")
            _reject_unknown_fields(
                temporal, frozenset({"ttl"}), f"{prefix}.temporal")
            if "ttl" in temporal and not isinstance(temporal["ttl"], str):
                raise ValueError(f"{prefix}.temporal.ttl must be a string")

        if action == "REMOVE":
            continue
        bbox = item.get("bbox_3d")
        if not isinstance(bbox, list) or len(bbox) < 6:
            raise ValueError(
                f"{prefix}.bbox_3d must contain at least six numbers")
        for value_index, value in enumerate(bbox[:6]):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                raise ValueError(
                    f"{prefix}.bbox_3d must contain only finite numbers")
            if value_index >= 3 and float(value) <= 0.0:
                raise ValueError(
                    f"{prefix}.bbox_3d dimensions must be positive")


def validate_command_payload(payload: object) -> None:
    """Validate canonical schema-v1 and the pre-schema Q2S2b payload."""
    validate_json_payload_bounds(payload, "command payload")
    if not isinstance(payload, dict):
        raise ValueError("command payload must be a JSON object")
    _reject_unknown_fields(
        payload,
        frozenset({
            "schema_version", "action", "command_id", "safety_margin_m",
            "task_type", "mode", "policy_mode", "policy_ttl", "target",
            "destination", "obstacles", "skip_monitor", "kinematics",
        }),
        "command payload",
    )

    legacy = "schema_version" not in payload
    if legacy:
        if "action" in payload or "command_id" in payload:
            raise ValueError("partial schema-v1 metadata is not allowed")
    else:
        schema_version = payload.get("schema_version")
        if type(schema_version) is not int or schema_version != COMMAND_SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version: {schema_version!r}")
        action = payload.get("action")
        if action not in COMMAND_ACTION_TO_TASK_TYPE:
            raise ValueError(f"unsupported action: {action!r}")
        command_id = payload.get("command_id")
        if not isinstance(command_id, str) or not command_id.strip():
            raise ValueError("command_id must be a non-empty string")

    task_type = payload.get("task_type")
    supported_task_types = set(COMMAND_ACTION_TO_TASK_TYPE.values())
    if task_type not in supported_task_types:
        raise ValueError(f"unsupported task_type: {task_type!r}")
    if not legacy and COMMAND_ACTION_TO_TASK_TYPE[payload["action"]] != task_type:
        raise ValueError("action and task_type do not match")

    target = payload.get("target")
    if not isinstance(target, dict):
        raise ValueError("target must be an object")
    object_fields = frozenset({
        "tag", "uid", "pose", "approach_direction", "dynamics",
        "kinematics",
    })
    _reject_unknown_fields(target, object_fields, "target")
    target_tag = target.get("tag")
    if not isinstance(target_tag, str) or not target_tag.strip():
        raise ValueError("target.tag must be a non-empty string")
    _require_pose(target.get("pose"), "target.pose")

    destination = payload.get("destination")
    if task_type in {"PICK_AND_PLACE", "POUR", "SLIDE", "CARRY_ONLY"}:
        if not isinstance(destination, dict):
            raise ValueError(f"destination is required for {task_type}")
        destination_tag = destination.get("tag")
        if not isinstance(destination_tag, str) or not destination_tag.strip():
            raise ValueError("destination.tag must be a non-empty string")
        _require_pose(destination.get("pose"), "destination.pose")
    if isinstance(destination, dict):
        _reject_unknown_fields(destination, object_fields, "destination")
        destination_dynamics = destination.get("dynamics")
        if isinstance(destination_dynamics, dict):
            _reject_unknown_fields(
                destination_dynamics,
                frozenset({"speed_limit"}),
                "destination.dynamics",
            )
        destination_kinematics = destination.get("kinematics")
        if isinstance(destination_kinematics, dict):
            _reject_unknown_fields(
                destination_kinematics,
                frozenset({"keep_upright"}),
                "destination.kinematics",
            )

    dynamics = target.get("dynamics")
    if not isinstance(dynamics, dict):
        raise ValueError("target.dynamics must be an object")
    _reject_unknown_fields(
        dynamics, frozenset({"speed_limit"}), "target.dynamics")
    speed = dynamics.get("speed_limit")
    if (
        isinstance(speed, bool) or not isinstance(speed, (int, float)) or
        not math.isfinite(float(speed)) or
        not 0.0 < float(speed) <= 1.0
    ):
        raise ValueError("target.dynamics.speed_limit must be finite and in (0, 1]")

    kinematics = target.get("kinematics")
    if isinstance(kinematics, dict):
        _reject_unknown_fields(
            kinematics, frozenset({"keep_upright"}), "target.kinematics")
    if not isinstance(kinematics, dict) or not isinstance(
        kinematics.get("keep_upright"), bool
    ):
        raise ValueError("target.kinematics.keep_upright must be boolean")

    top_level_kinematics = payload.get("kinematics")
    if isinstance(top_level_kinematics, dict):
        _reject_unknown_fields(
            top_level_kinematics,
            frozenset({"keep_upright"}),
            "kinematics",
        )

    policy_ttl = payload.get("policy_ttl")
    if (
        isinstance(policy_ttl, bool)
        or not isinstance(policy_ttl, int)
        or policy_ttl < 0
        or policy_ttl > MAX_COMMAND_POLICY_TTL_SECONDS
    ):
        raise ValueError("policy_ttl must be a nonnegative 32-bit integer")

    if "skip_monitor" in payload:
        if not isinstance(payload["skip_monitor"], bool):
            raise ValueError("skip_monitor must be boolean")
        if payload["skip_monitor"]:
            raise ValueError("skip_monitor must be false for external commands")
    if not legacy:
        validate_safety_margin_m(payload.get("safety_margin_m"))
    elif "safety_margin_m" in payload:
        validate_safety_margin_m(payload["safety_margin_m"])
    if "obstacles" in payload:
        validate_spatial_payload(payload["obstacles"])


def reduced_retry_speed_scaling(current_speed: object) -> float:
    """Return the existing half-speed retry policy after strict validation."""
    if (
        isinstance(current_speed, bool) or
        not isinstance(current_speed, (int, float)) or
        not math.isfinite(float(current_speed)) or
        not 0.0 < float(current_speed) <= 1.0
    ):
        raise ValueError("current speed scaling must be finite and in (0, 1]")
    return max(float(current_speed) * 0.5, 0.05)


def parse_manual_collision_observation(value: object) -> bool:
    """Parse one explicit human-observed Q2S1 collision label."""
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"true", "yes", "y", "1"}:
        return True
    if normalized in {"false", "no", "n", "0"}:
        return False
    raise ValueError("collision observation must be true or false")


def validate_safety_margin_m(value: object) -> float:
    """Validate the shared per-side collision safety margin in meters."""
    if (
        isinstance(value, bool) or not isinstance(value, (int, float)) or
        not math.isfinite(float(value)) or float(value) < 0.0
    ):
        raise ValueError("safety_margin_m must be a finite nonnegative number")
    return float(value)


def virtual_wall_collision_id(direction: object, target_tag: object) -> str:
    """Return the one collision-object ID shared by wall ADD and REMOVE."""
    normalized_direction = str(direction).strip().upper()
    normalized_tag = str(target_tag).strip()
    if normalized_direction not in {"LEFT", "RIGHT", "FRONT", "BACK"}:
        raise ValueError(f"unsupported virtual-wall direction: {direction!r}")
    if not normalized_tag:
        raise ValueError("virtual-wall target tag must be non-empty")
    return f"virtual_wall_{normalized_direction}_{normalized_tag}"


def build_virtual_wall_remove_obstacles(active_ids: Iterable[object]) -> list[dict]:
    """Build exact, idempotent REMOVE entries without touching other objects."""
    wall_ids = sorted({
        str(object_id) for object_id in active_ids
        if str(object_id).startswith("virtual_wall_")
    })
    return [{"tag": object_id, "action": "REMOVE"} for object_id in wall_ids]


def parse_whole_robot_distance_event(
    payload: object,
    target_obstacle_tag: object,
) -> Optional[dict]:
    """Return one target-specific whole-robot collision-geometry sample."""
    if not isinstance(payload, dict):
        raise ValueError("distance payload must be a JSON object")
    if payload.get("metric") != "ROBOT_MIN_DISTANCE":
        raise ValueError("unsupported distance metric")
    expected_scope = "whole_robot_collision_geometry"
    if payload.get("distance_scope") != expected_scope:
        raise ValueError("distance_scope must be whole_robot_collision_geometry")
    samples = payload.get("samples")
    if not isinstance(samples, list):
        raise ValueError("distance samples must be an array")
    target_tag = str(target_obstacle_tag).strip()
    if not target_tag:
        raise ValueError("target obstacle tag must be non-empty")

    for raw_sample in samples:
        if not isinstance(raw_sample, dict):
            raise ValueError("distance sample must be a JSON object")
        if raw_sample.get("obstacle_tag") != target_tag:
            continue
        valid = raw_sample.get("valid")
        if not isinstance(valid, bool):
            raise ValueError("distance sample valid flag must be boolean")
        sample = dict(raw_sample)
        sample["metric_scope"] = expected_scope
        if not valid:
            reason = sample.get("failure_reason")
            if not isinstance(reason, str) or not reason:
                raise ValueError("invalid distance sample requires failure_reason")
            return sample

        distance = sample.get("robot_min_distance_m")
        closest_link = sample.get("closest_robot_link")
        in_collision = sample.get("in_collision")
        if (
            isinstance(distance, bool) or
            not isinstance(distance, (int, float)) or
            not math.isfinite(float(distance))
        ):
            raise ValueError("robot_min_distance_m must be finite")
        if not isinstance(closest_link, str) or not closest_link:
            raise ValueError("closest_robot_link must be non-empty")
        if not isinstance(in_collision, bool):
            raise ValueError("in_collision must be boolean")
        sample["robot_min_distance_m"] = float(distance)
        return sample
    return None


def parse_cli_task_command(raw_command: object) -> tuple[str, str, Optional[str]]:
    """Parse one exact CLI task command without substring action matching."""
    normalized = re.sub(
        r"\bpick[-_]and[-_]place\b",
        "pick_and_place",
        str(raw_command).strip().lower(),
    )
    tokens = normalized.split()
    action_aliases = {
        "pick": "PICK",
        "grasp": "PICK",
        "잡아": "PICK",
        "집어": "PICK",
        "pick_and_place": "PICK_AND_PLACE",
        "놔": "PICK_AND_PLACE",
        "pour": "POUR",
        "부어": "POUR",
        "따라": "POUR",
        "slide": "SLIDE",
        "push": "SLIDE",
        "밀어": "SLIDE",
        "move": "MOVE_TO",
        "move_to": "MOVE_TO",
    }
    action_tokens = [token for token in tokens if token in action_aliases]
    if len(action_tokens) != 1:
        raise ValueError("command must contain exactly one supported action")

    action_token = action_tokens[0]
    action = action_aliases[action_token]
    arguments = [token for token in tokens if token != action_token]
    required_count = 2 if action in {"PICK_AND_PLACE", "POUR", "SLIDE"} else 1
    if len(arguments) != required_count:
        raise ValueError(
            f"{action} requires exactly {required_count} object argument(s)")
    destination = arguments[1] if required_count == 2 else None
    return action, arguments[0], destination


def parse_cli_bare_object_move_command(
    raw_command: object,
    visible_object_labels: Iterable[object],
) -> str:
    """Resolve one bare object name as MOVE_TO only when it is visible."""
    tokens = str(raw_command).strip().lower().split()
    if len(tokens) != 1:
        raise ValueError("bare object move command requires exactly one object name")

    target = tokens[0]
    for raw_label in visible_object_labels:
        label = str(raw_label).strip().lower()
        base_label = label.split("_", 1)[0]
        if target == label or target == base_label:
            return target
    raise ValueError(f"visible object target not found: {target!r}")


def parse_cli_coordinate_command(raw_command: object) -> tuple[str, list[float]]:
    """Parse an exact coordinate command without substring fallback."""
    tokens = str(raw_command).strip().lower().split()
    action_aliases = {
        "move": "MOVE_TO",
        "move_to": "MOVE_TO",
        "pick": "PICK",
        "grasp": "PICK",
    }
    if len(tokens) == 3:
        action = "MOVE_TO"
        coordinate_tokens = tokens
    elif len(tokens) == 4 and tokens[0] in action_aliases:
        action = action_aliases[tokens[0]]
        coordinate_tokens = tokens[1:]
    else:
        raise ValueError("coordinate command requires an exact action and xyz")
    try:
        coordinates = [float(value) for value in coordinate_tokens]
    except ValueError as error:
        raise ValueError("coordinate command xyz must be numeric") from error
    if not all(math.isfinite(value) for value in coordinates):
        raise ValueError("coordinate command xyz must be finite")
    return action, coordinates


def parse_production_name(
    raw_output: object,
    robot_keywords: Iterable[str] = PRODUCTION_ROBOT_KEYWORDS,
) -> str:
    """Apply the exact first-token naming semantics used by production."""
    name_raw = str(raw_output).strip().lower()
    name = re.split(r"[\s,.\-]+", name_raw)[0]
    if name in PRODUCTION_BAD_NAME_TOKENS or len(name) < 2:
        return "unknown"
    if any(keyword in name for keyword in robot_keywords):
        return "unknown"
    return name


def parse_production_upright(raw_output: object) -> tuple[str, str, bool]:
    """Return normalized raw text, production last split item, and bool result.

    Deliberately retains the production punctuation edge case: a trailing
    delimiter can make the final split item empty.
    """
    normalized = str(raw_output).strip().lower()
    word = re.split(r"[\s,.\-\n]+", normalized.strip())[-1]
    return normalized, word, word == "yes"


def parse_production_fragility(raw_output: object) -> str:
    """Map a recognized material to a level; unknown output fails safe."""
    normalized = str(raw_output).strip().lower()
    word = re.split(r"[\s,.\-]+", normalized)[-1]
    levels = {
        "glass": "Level 1",
        "ceramic": "Level 2",
        "metal": "Level 3",
        "concrete": "Level 4",
    }
    return levels.get(word, "Level 1")


def normalize_name_for_counting(raw_output: object) -> str:
    """Mechanical analysis normalization without semantic aliases."""
    return re.sub(r"\s+", " ", str(raw_output).strip().lower())


def classify_upright_for_analysis(raw_output: object) -> tuple[str | None, str | None, bool]:
    """Classify the last non-empty production-delimited token for analysis."""
    normalized = str(raw_output).strip().lower()
    tokens = [token for token in re.split(r"[\s,.\-\n]+", normalized) if token]
    last_word = tokens[-1] if tokens else ""
    if last_word == "yes":
        return last_word, "yes", True
    if last_word == "no":
        return last_word, "no", True
    return last_word, "invalid", False


def decode_generated_answer(decoded: object, prompt: str) -> str:
    """Strip the echoed PaliGemma prompt exactly as production does."""
    decoded_text = str(decoded)
    prompt_text = prompt.replace("<image>", "").strip()
    if decoded_text.startswith(prompt_text):
        answer = decoded_text[len(prompt_text):].strip()
    else:
        answer = decoded_text.split("?")[-1].strip() if "?" in decoded_text else decoded_text.strip()
    return answer if answer else "UNANSWERABLE"
