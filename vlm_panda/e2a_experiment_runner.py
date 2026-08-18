"""Frozen-manifest process orchestrator for E2a recurrent-occlusion trials.

E2a replaces the legacy Q2S1 result, while the frozen execution artifact keeps
the separate ``E2A_RECURRENT_GT_V2_5`` identifier for provenance.

The runner starts only its own process groups, never calls a broad ``pkill``,
and refuses a ROS domain that already contains nodes.  Existing experiment
recorders are deliberately not launched.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import shlex
import signal
import shutil
import subprocess
import sys
import time
from typing import Any

from e2a_protocol import (
    BLACKOUT_DURATION_SEC,
    BLACKOUT_ONSETS_SEC,
    RECOVERY_SHIELD_SEC,
    SCHEDULED_BLACKOUT_COUNT,
    build_trial_config_document,
    canonical_sha256,
    load_trial_config,
)
from e2a_shared_state import E2ASharedState


VLM_ROOT = Path(__file__).resolve().parent
ISAAC_ROOT = VLM_ROOT.parent


def _default_moveit_root() -> Path:
    for name in ("ws_moveit", "MoveIt2-Semantic-Contract"):
        candidate = ISAAC_ROOT.parent / name
        if (candidate / "src/panda_vla_adapter").is_dir():
            return candidate
    return ISAAC_ROOT.parent / "ws_moveit"


WS_ROOT = Path(os.environ.get(
    "MOVEIT2_SEMANTIC_CONTRACT_MOVEIT_ROOT", _default_moveit_root())).expanduser()
ISAACLAB_LAUNCHER = Path(os.environ.get(
    "MOVEIT2_SEMANTIC_CONTRACT_ISAACLAB_LAUNCHER", ISAAC_ROOT / "isaaclab.sh")).expanduser()
ISAACLAB_RUNTIME_ROOT = ISAACLAB_LAUNCHER.parent
DEFAULT_RESULTS_ROOT = Path(os.environ.get(
    "E2A_RESULTS_ROOT",
    Path(os.environ.get("MOVEIT2_SEMANTIC_CONTRACT_RUNTIME_ROOT", VLM_ROOT / "results"))
    / "e2a_recurrent_gt_v2_5")).expanduser()
ENV_SNAPSHOT = (
    VLM_ROOT / "configs" / "environment_snapshots"
    / "convey_env_bootstrap_test_20260815" / "comparison.json")
ENV_SNAPSHOT_ROOT = ENV_SNAPSHOT.parent
ISAAC_SETUP_ENV = Path(os.environ.get(
    "MOVEIT2_SEMANTIC_CONTRACT_ISAAC_SETUP_ENV",
    os.environ.get("MOVEIT2_SEMANTIC_CONTRACT_ISAAC_SIM_ROOT", "") + "/setup_conda_env.sh"))
CONTAINER = os.environ.get("MOVEIT2_SEMANTIC_CONTRACT_MOVEIT_CONTAINER", "moveit2_gpu_container")
CONTAINER_WORKSPACE = os.environ.get(
    "MOVEIT2_SEMANTIC_CONTRACT_MOVEIT_CONTAINER_WORKSPACE", "/root/ws_moveit")
CONTAINER_ROS_ROLLING_SETUP = os.environ.get(
    "MOVEIT2_SEMANTIC_CONTRACT_CONTAINER_ROS_ROLLING_SETUP", "/opt/ros/rolling/setup.bash")
_agent_python_default = os.environ.get("MOVEIT2_SEMANTIC_CONTRACT_AGENT_PYTHON", "")
if not _agent_python_default and os.environ.get("MOVEIT2_SEMANTIC_CONTRACT_CONDA_ROOT"):
    _agent_python_default = str(
        Path(os.environ["MOVEIT2_SEMANTIC_CONTRACT_CONDA_ROOT"]) / "envs" /
        os.environ.get("MOVEIT2_SEMANTIC_CONTRACT_AGENT_CONDA_ENV", "env_isaaclab") / "bin/python3")
AGENT_PYTHON = Path(_agent_python_default or sys.executable).expanduser()
HOST_ROS_PYTHON = Path(os.environ.get(
    "MOVEIT2_SEMANTIC_CONTRACT_HOST_ROS_PYTHON", "/usr/bin/python3")).expanduser()
TERMINAL_TIMEOUT_SEC = 240.0
SEED_INELIGIBLE_EXIT_CODE = 42
OOM_STABILIZATION_TIMEOUT_SEC = 300.0
OOM_GPU_FREE_FRACTION = 0.90
OOM_HOST_AVAILABLE_BYTES = 16 * 1024**3
SOURCE_FILES = (
    VLM_ROOT / "panda_bridge.py",
    VLM_ROOT / "experiments_Q1.py",
    VLM_ROOT / "experiments_Q2.py",
    VLM_ROOT / "experiments_Q4.py",
    VLM_ROOT / "vla_agent.py",
    VLM_ROOT / "vla_policy_helpers.py",
    VLM_ROOT / "vlm_stereo_sim.py",
    VLM_ROOT / "vlm_cfg.py",
    VLM_ROOT / "vlm_cfg_q2s1.py",
    VLM_ROOT / "e2a_protocol.py",
    VLM_ROOT / "e2a_shared_state.py",
    VLM_ROOT / "e2a_agent_recorder.py",
    VLM_ROOT / "e2a_isaac_observer.py",
    VLM_ROOT / "e2a_ros_recorder.py",
    VLM_ROOT / "e2a_experiment_runner.py",
    VLM_ROOT / "e2a_analyze.py",
    WS_ROOT / "src/panda_vla_adapter/src/vla_adapter.cpp",
    WS_ROOT / "src/panda_vla_adapter/include/vla_moveit_adapter/vla_adapter.hpp",
    WS_ROOT / "src/panda_vla_adapter/launch/panda_moveit.launch.py",
)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8")


def _append_jsonl(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(
            value, sort_keys=True, allow_nan=False) + "\n")


def _jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(
                f"E2A_JSONL_ROW_NOT_OBJECT:{path}:{line_number}")
        rows.append(value)
    return rows


def _write_assigned_seed_manifest(
        run_dir: Path, pairs: list[dict[str, Any]],
        schedule: list[dict[str, Any]]) -> None:
    """Freeze assignment once, before any robot execution is observed."""
    path = run_dir / "accepted_seed_manifest.jsonl"
    if path.exists():
        raise FileExistsError(f"E2A_ASSIGNED_SEED_MANIFEST_EXISTS:{path}")
    order_by_pair = {
        pair["pair_slot_id"]: [
            row["condition"] for row in schedule
            if row["pair_slot_id"] == pair["pair_slot_id"]]
        for pair in pairs
    }
    for row in pairs:
        _append_jsonl(path, {
            "schema_version": "e2a.assigned_seed.v2.5",
            "run_id": run_dir.name,
            "pair_slot_id": row["pair_slot_id"],
            "assigned_scene_seed": int(row["scene_seed"]),
            "accepted_scene_seed": int(row["scene_seed"]),
            "condition_order": order_by_pair[row["pair_slot_id"]],
            "assignment_status": "FROZEN_BEFORE_ROBOT_EXECUTION",
            "outcome_based_replacement_allowed": False,
        })


def _target_approach_recovery_detected(trial_dir: Path) -> bool:
    """Detect only the exact pre-grasp target Approach recovery event."""
    for row in _jsonl(trial_dir / "adapter_events.jsonl"):
        payload = row.get("payload", {})
        if not isinstance(payload, dict):
            continue
        if (payload.get("event") == "APPROACH_RECOVERY_TRIGGERED"
                and payload.get("blocked_step") == "Approach"):
            return True
    return False


def _post_assignment_execution_flag(trial_dir: Path) -> str | None:
    """Describe a pre-carry execution outcome without excluding the seed."""
    if _target_approach_recovery_detected(trial_dir):
        return "TARGET_PRE_GRASP_APPROACH_RECOVERY"
    status_rows = _jsonl(trial_dir / "execution_status.jsonl")
    payloads = [row.get("payload", {}) for row in status_rows]
    payloads = [row for row in payloads if isinstance(row, dict)]
    if any(row.get("status") == "CARRY_MOVE_START" for row in payloads):
        return None
    terminal = next((row for row in reversed(payloads)
                     if row.get("status") in {
                         "SUCCESS", "ABORTED", "TIMEOUT", "CANCELED",
                         "CANCELLED", "REJECTED", "RECORDER_TIMEOUT"}), None)
    if (terminal is not None
            and terminal.get("status") == "ABORTED"
            and terminal.get("reason") == "OBSTACLE_BLOCKED"
            and terminal.get("failed_step") in {"Approach", "Grasp Descend"}):
        step = str(terminal["failed_step"]).upper().replace(" ", "_")
        return f"PRE_CARRY_{step}_OBSTACLE_BLOCKED"
    return None


def _archive_rejected_candidate(
        run_dir: Path, pair_id: str, candidate_index: int,
        scene_seed: int) -> list[str]:
    """Preserve a rejected pair candidate outside the final analysis tree."""
    destination = (
        run_dir / "excluded_trials" / pair_id
        / f"candidate_{candidate_index:02d}_seed_{scene_seed}")
    destination.mkdir(parents=True, exist_ok=False)
    archived: list[str] = []
    for condition in ("off", "on"):
        source = run_dir / "trials" / f"{pair_id}_{condition}"
        if not source.exists():
            continue
        target = destination / condition
        shutil.move(str(source), str(target))
        archived.append(str(target.relative_to(run_dir)))
    return archived


def _llvm_oom_detected(trial_dir: Path) -> bool:
    """Return true only for the exact Isaac/LLVM infrastructure OOM."""
    needle = "LLVM ERROR: out of memory"
    logs = trial_dir / "logs"
    if logs.is_dir():
        for path in logs.glob("*.log"):
            if needle in path.read_text(encoding="utf-8", errors="replace"):
                return True
    result = trial_dir / "runner_result.json"
    if result.is_file() and needle in result.read_text(
            encoding="utf-8", errors="replace"):
        return True
    return False


def _moveit_sigsegv_detected(trial_dir: Path) -> bool:
    """Detect an infrastructure-only move_group SIGSEGV before a terminal result."""
    terminal_statuses = {
        "SUCCESS", "ABORTED", "TIMEOUT", "CANCELED", "CANCELLED", "REJECTED",
    }
    for row in _jsonl(trial_dir / "execution_status.jsonl"):
        payload = row.get("payload", {})
        if isinstance(payload, dict) and payload.get("status") in terminal_statuses:
            return False
    moveit_log = trial_dir / "logs" / "moveit.log"
    if not moveit_log.is_file():
        return False
    text = moveit_log.read_text(encoding="utf-8", errors="replace")
    return "process has died" in text and "exit code -11" in text


def _moveit_preterminal_stall_detected(trial_dir: Path) -> bool:
    """Detect a recorder-timeout caused by a pre-terminal OMPL stall.

    This is intentionally narrower than a generic timeout.  A trial is an
    infrastructure stall only when no task terminal status exists, the
    recorder emitted its fixed 240-s timeout, and MoveIt entered the endpoint
    stabilization OMPL planner without ever producing a planning response.
    """
    terminal_statuses = {
        "SUCCESS", "ABORTED", "TIMEOUT", "CANCELED", "CANCELLED", "REJECTED",
    }
    payloads: list[dict[str, Any]] = []
    for row in _jsonl(trial_dir / "execution_status.jsonl"):
        payload = row.get("payload", {})
        if isinstance(payload, dict):
            payloads.append(payload)
    if any(row.get("status") in terminal_statuses for row in payloads):
        return False
    if not any(row.get("status") == "RECORDER_TIMEOUT" for row in payloads):
        return False

    moveit_log = trial_dir / "logs" / "moveit.log"
    if not moveit_log.is_file():
        return False
    text = moveit_log.read_text(encoding="utf-8", errors="replace")
    marker = "Carry Only Place Approach Endpoint Stabilization (OMPL)"
    if marker not in text or "Calling Planner 'OMPL'" not in text:
        return False
    tail = text[text.rfind(marker):]
    return (
        "Calling Planner 'OMPL'" in tail
        and "Motion plan was computed" not in tail
        and "Task [" not in tail
    )


def _archive_infrastructure_retry(
        run_dir: Path, pair_id: str, condition: str, candidate_index: int,
        scene_seed: int, retry_index: int, *, retry_kind: str = "oom") -> str:
    """Preserve an infrastructure attempt outside the analysis tree."""
    if retry_kind not in {"oom", "moveit_sigsegv", "moveit_stall"}:
        raise ValueError("E2A_UNKNOWN_INFRASTRUCTURE_RETRY_KIND")
    source = run_dir / "trials" / f"{pair_id}_{condition.lower()}"
    if not source.is_dir():
        raise FileNotFoundError(f"E2A_INFRASTRUCTURE_TRIAL_DIR_MISSING:{source}")
    target = (
        run_dir / "infrastructure_retries" / pair_id
        / f"candidate_{candidate_index:02d}_seed_{scene_seed}"
        / condition.lower() / f"{retry_kind}_retry_{retry_index:02d}")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(f"E2A_INFRASTRUCTURE_ARCHIVE_EXISTS:{target}")
    shutil.move(str(source), str(target))
    return str(target.relative_to(run_dir))


def _host_available_bytes() -> int:
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("E2A_MEMAVAILABLE_UNRESOLVED")


def _gpu_memory_mib() -> tuple[int, int]:
    result = subprocess.run([
        "nvidia-smi", "--query-gpu=memory.total,memory.free",
        "--format=csv,noheader,nounits"], stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, timeout=10.0, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"E2A_NVIDIA_SMI_FAILED:{result.returncode}:"
            f"{result.stdout.strip()}")
    first = result.stdout.splitlines()[0]
    total, free = (int(part.strip()) for part in first.split(","))
    return total, free


def _wait_for_oom_stabilization(run_dir: Path, context: dict[str, Any]) -> None:
    """Wait for resources after cleanup; never classify OOM as trial failure."""
    deadline = time.monotonic() + OOM_STABILIZATION_TIMEOUT_SEC
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        try:
            gpu_total_mib, gpu_free_mib = _gpu_memory_mib()
            host_available = _host_available_bytes()
            last = {
                "gpu_total_mib": gpu_total_mib,
                "gpu_free_mib": gpu_free_mib,
                "gpu_free_fraction": gpu_free_mib / gpu_total_mib,
                "host_available_bytes": host_available,
            }
            if (last["gpu_free_fraction"] >= OOM_GPU_FREE_FRACTION
                    and host_available >= OOM_HOST_AVAILABLE_BYTES):
                _append_jsonl(run_dir / "resource_recovery.jsonl", {
                    "schema_version": "e2a.resource_recovery.v2.3",
                    **context,
                    **last,
                    "status": "STABILIZED_FOR_SAME_SEED_RETRY",
                    "recorded_utc": datetime.now(timezone.utc).isoformat(),
                })
                return
        except Exception as error:
            last = {"probe_error": f"{type(error).__name__}:{error}"}
        time.sleep(5.0)
    _append_jsonl(run_dir / "resource_recovery.jsonl", {
        "schema_version": "e2a.resource_recovery.v2.3",
        **context,
        **last,
        "status": "STABILIZATION_TIMEOUT",
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
    })
    raise RuntimeError("E2A_OOM_RESOURCE_STABILIZATION_TIMEOUT")


def _seed(master_seed: int, namespace: str, index: int) -> int:
    digest = hashlib.sha256(
        f"E2A_V2_3:{master_seed}:{namespace}:{index}".encode()).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def _source_hashes() -> dict[str, str]:
    hashes = {}
    for path in SOURCE_FILES:
        if not path.is_file():
            raise FileNotFoundError(f"E2A_REQUIRED_SOURCE_MISSING:{path}")
        hashes[str(path.resolve())] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def _external_runtime_dependency_hashes(
        *, require_present: bool) -> dict[str, str | None]:
    """Record local launch dependencies without making prepare host-specific.

    ``setup_conda_env.sh`` belongs to an Isaac Sim installation and cannot be
    versioned with the MoveIt2 Semantic Contract source tree.  It is still frozen when present and
    rechecked before a trial actually starts, but manifest-only operations must
    remain runnable on a machine that has not installed Isaac Sim yet.
    """
    path = ISAAC_SETUP_ENV
    key = str(path.expanduser().resolve())
    if not path.is_file():
        if require_present:
            raise FileNotFoundError(
                "E2A_ISAAC_SETUP_ENV_MISSING: set MOVEIT2_SEMANTIC_CONTRACT_ISAAC_SETUP_ENV or "
                "MOVEIT2_SEMANTIC_CONTRACT_ISAAC_SIM_ROOT in .moveit2_semantic_contract.env: " + str(path))
        return {key: None}
    return {key: hashlib.sha256(path.read_bytes()).hexdigest()}


def _verify_source_manifest(run_dir: Path) -> None:
    frozen = json.loads((run_dir / "source_manifest.json").read_text())
    current = _source_hashes()
    if current != frozen["sha256"]:
        changed = sorted(set(current) | set(frozen["sha256"]))
        changed = [path for path in changed
                   if current.get(path) != frozen["sha256"].get(path)]
        raise RuntimeError(f"E2A_SOURCE_MANIFEST_MISMATCH:{changed}")


def _verify_external_runtime_dependencies(run_dir: Path) -> None:
    frozen = json.loads((run_dir / "source_manifest.json").read_text())
    expected = frozen.get("external_runtime_dependencies", {})
    current = _external_runtime_dependency_hashes(require_present=True)
    if expected != current or any(value is None for value in expected.values()):
        raise RuntimeError(
            "E2A_EXTERNAL_RUNTIME_DEPENDENCY_NOT_FROZEN:"
            + json.dumps({"expected": expected, "current": current},
                         sort_keys=True))


def prepare_run(
        results_root: Path, run_id: str, master_seed: int, *,
        freeze_assignments: bool = True) -> Path:
    run_dir = (results_root / run_id).resolve()
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"E2A_RUN_DIR_NOT_EMPTY:{run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    pairs = []
    randomization = []
    for batch_index in range(5):
        first_conditions = ["OFF"] * 3 + ["ON"] * 3
        random.Random(_seed(master_seed, "batch_order", batch_index)).shuffle(
            first_conditions)
        for within_batch, first in enumerate(first_conditions):
            pair_index = batch_index * 6 + within_batch + 1
            pair_id = f"pair_{pair_index:03d}"
            scene_seed = _seed(master_seed, "final_scene", pair_index)
            second = "ON" if first == "OFF" else "OFF"
            pairs.append({
                "pair_slot_id": pair_id,
                "batch_index": batch_index + 1,
                "within_batch_index": within_batch + 1,
                "scene_seed": scene_seed,
                "conditions": ["OFF", "ON"],
            })
            randomization.extend([
                {"sequence": len(randomization) + 1, "pair_slot_id": pair_id,
                 "condition": first, "scene_seed": scene_seed},
                {"sequence": len(randomization) + 2, "pair_slot_id": pair_id,
                 "condition": second, "scene_seed": scene_seed},
            ])
    reserve = [
        {"reserve_id": f"reserve_{index:02d}",
         "scene_seed": _seed(master_seed, "reserve_scene", index)}
        for index in range(1, 11)
    ]
    pilot = [
        {"pilot_id": f"pilot_{index:02d}",
         "scene_seed": _seed(master_seed, "pilot_scene", index)}
        for index in range(1, 7)
    ]
    all_seeds = {
        *(row["scene_seed"] for row in pairs),
        *(row["scene_seed"] for row in reserve),
        *(row["scene_seed"] for row in pilot),
    }
    if len(all_seeds) != len(pairs) + len(reserve) + len(pilot):
        raise RuntimeError("E2A_PRIMARY_RESERVE_PILOT_SEED_COLLISION")
    pair_document = {
        "schema_version": "e2a.pair_manifest.v2.5",
        "run_id": run_id,
        "master_seed": master_seed,
        "pairs": pairs,
        "reserve_seeds": reserve,
        "excluded_pilot_seeds": pilot,
    }
    pair_document["manifest_sha256"] = canonical_sha256(pair_document)
    random_document = {
        "schema_version": "e2a.randomization.v2.5",
        "run_id": run_id,
        "batch_size_pairs": 6,
        "schedule": randomization,
    }
    random_document["manifest_sha256"] = canonical_sha256(random_document)
    _write_json(run_dir / "pair_slot_manifest.json", pair_document)
    _write_json(run_dir / "randomization_manifest.json", random_document)
    if freeze_assignments:
        _write_assigned_seed_manifest(run_dir, pairs, randomization)
    _write_json(run_dir / "blackout_schedule_manifest.json", {
        "schema_version": "e2a.blackout_schedule.v2.5",
        "run_id": run_id,
        "reference_event": "INITIAL_PICK_AND_PLACE_CARRY_MOVE_START",
        "interval_semantics": "HALF_OPEN",
        "scheduled_blackout_count": SCHEDULED_BLACKOUT_COUNT,
        "blackout_onsets_sec": list(BLACKOUT_ONSETS_SEC),
        "blackout_duration_sec": BLACKOUT_DURATION_SEC,
        "recovery_shield_sec": RECOVERY_SHIELD_SEC,
        "forced_replan": False,
    })
    _write_json(run_dir / "environment_manifest.json", {
        "schema_version": "e2a.environment_reference.v2.5",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "reference_snapshot": str(ENV_SNAPSHOT),
        "reference_snapshot_sha256": hashlib.sha256(
            ENV_SNAPSHOT.read_bytes()).hexdigest(),
        "isaac_root": str(ISAAC_ROOT),
        "moveit_workspace": str(WS_ROOT),
        "container": CONTAINER,
        "legacy_recorders_launched": [],
    })
    source_hashes = _source_hashes()
    _write_json(run_dir / "source_manifest.json", {
        "schema_version": "e2a.source_manifest.v2.5",
        "sha256": source_hashes,
        "external_runtime_dependencies": _external_runtime_dependency_hashes(
            require_present=False),
    })
    (run_dir / "source_hashes.sha256").write_text(
        "".join(f"{digest}  {path}\n" for path, digest in sorted(
            source_hashes.items())), encoding="utf-8")
    _write_json(run_dir / "contract_and_endpoint_spec.json", {
        "schema_version": "e2a.contract_and_endpoint.v2.5",
        "protocol_version": "E2A_RECURRENT_GT_V2_5",
        "task": {
            "task_type": "PICK_AND_PLACE",
            "target_semantic_name": "banana",
            "destination_semantic_name": "plate",
            "operator_enters_object_names_per_trial": False,
            "exact_cli_command": "banana 놔 plate",
            "recognized_uid_resolution": (
                "E2A_ISAAC_GT_TO_STABLE_TRACK_PREBIND"),
            "naming_vlm_used": False,
            "identity_binding_failure_policy": "PRE_COMMAND_TECHNICAL_INVALID",
            "required_uid_objects": [
                "banana", "plate", "mug", "spam_meat_can", "mustard"],
            "uid_pair_contract": (
                "TRIAL_LOCAL_RUNTIME_UID_REBOUND_BY_SCENE_OBJECT_ID"),
            "canonical_hash_excludes": [
                "command_id", "runtime_uid", "numeric_tag_suffix"],
        },
        "treatment": {
            "OFF_object_ttl_sec": 0.0,
            "ON_object_ttl_sec": 2.0,
            "treated_object_ids": ["mug", "spam_meat_can", "mustard"],
            "pair_invariant_permanent_task_object_ids": ["banana", "plate"],
            "keep_upright": True,
            "policy_ttl_sec": 90,
            "blackout_duration_sec": 1.6,
            "blackout_onsets_sec": list(BLACKOUT_ONSETS_SEC),
            "scheduled_blackout_count": SCHEDULED_BLACKOUT_COUNT,
            "recovery_shield_sec": RECOVERY_SHIELD_SEC,
            "post_carry_start_barrier_sec": 0.3,
        },
        "scene_geometry": {
            "banana_nominal_xy_m": [0.30, -0.40],
            "plate_nominal_xy_m": [0.40, 0.50],
            "non_target_x_bounds_m": [0.20, 0.60],
            "non_target_y_bounds_m": [-0.15, 0.15],
            "non_target_minimum_center_spacing_m": 0.15,
            "pick_approach_offset_m": 0.15,
        },
        "distance_diagnostic_not_surface_clearance": {
            "name": (
                "Diagnostic_Min_Link8_Origin_To_Obstacle_AABB_Centroid_"
                "During_First_Execution_m"),
            "robot_point": "panda_link8 frame origin",
            "obstacles": ["mug", "spam_meat_can", "mustard"],
            "obstacle_point": "union collider-AABB centroid",
            "window": "first affected carry execution",
            "inferential_role": "DESCRIPTIVE_DIAGNOSTIC_ONLY",
        },
        "primary_contact": {
            "source": "ISAAC_SIM_PHYSX_GROUND_TRUTH",
            "predicate": "finite(separation_m) AND separation_m <= 0.0",
        },
        "analysis": {
            "scheduled_pairs": 30,
            "two_sided_alpha": 0.05,
            "SESOI_m": 0.05,
            "resampling_seed": 2026081503,
        },
        "scene_eligibility": {
            "criterion": "PRE_COMMAND_TECHNICAL_VALIDITY_ONLY",
            "checks": [
                "finite_pose", "object_generation", "settle",
                "aabb_overlap", "pair_scene_equality",
                "identity_binding"],
            "explicit_table_support_boundary_gate": False,
            "table_boundary_claim": "NOT_EVALUATED",
            "pairwise_exclusion": False,
            "post_command_execution_outcome_excluded": False,
            "replacement_policy": "NONE_AFTER_ASSIGNMENT_FREEZE",
            "rejected_raw_artifact_policy": (
                "PRESERVE_ALL_ASSIGNED_ATTEMPTS"),
            "maximum_replacement_seeds": 0,
        },
    })
    return run_dir


def _replace_schedule(
        run_dir: Path, pairs: list[dict[str, Any]],
        schedule: list[dict[str, Any]], *, run_purpose: str,
        reserve_seeds: list[dict[str, Any]] | None = None,
        repeat_source_run: Path | None = None) -> Path:
    """Replace only a newly prepared run's manifest with an excluded schedule."""
    pair_path = run_dir / "pair_slot_manifest.json"
    random_path = run_dir / "randomization_manifest.json"
    pair_document = json.loads(pair_path.read_text(encoding="utf-8"))
    pair_document["pairs"] = pairs
    if reserve_seeds is not None:
        pair_document["reserve_seeds"] = reserve_seeds
    pair_document["run_purpose"] = run_purpose
    if repeat_source_run is not None:
        pair_document["repeat_source_run"] = str(repeat_source_run.resolve())
    pair_document.pop("manifest_sha256", None)
    pair_document["manifest_sha256"] = canonical_sha256(pair_document)

    random_document = json.loads(random_path.read_text(encoding="utf-8"))
    random_document["schedule"] = schedule
    random_document["batch_size_pairs"] = len(pairs)
    random_document["run_purpose"] = run_purpose
    random_document.pop("manifest_sha256", None)
    random_document["manifest_sha256"] = canonical_sha256(random_document)
    _write_json(pair_path, pair_document)
    _write_json(random_path, random_document)

    contract_path = run_dir / "contract_and_endpoint_spec.json"
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    contract["run_purpose"] = run_purpose
    contract["analysis"]["scheduled_pairs"] = len(pairs)
    if repeat_source_run is not None:
        contract["repeat_source_run"] = str(repeat_source_run.resolve())
    _write_json(contract_path, contract)
    (run_dir / "PILOT_SCHEDULE_FROZEN").write_text(
        f"{run_purpose}: excluded from final hypothesis denominator.\n",
        encoding="utf-8")
    return run_dir


def prepare_pilot_run(
        results_root: Path, run_id: str, master_seed: int) -> Path:
    """Prepare the six excluded pilot pairs from the pre-frozen pilot seeds."""
    run_dir = prepare_run(
        results_root, run_id, master_seed, freeze_assignments=False)
    pair_document = json.loads(
        (run_dir / "pair_slot_manifest.json").read_text(encoding="utf-8"))
    pilot_seeds = pair_document["excluded_pilot_seeds"]
    if len(pilot_seeds) != 6:
        raise RuntimeError("E2A_PILOT_REQUIRES_EXACTLY_SIX_SEEDS")
    first_conditions = ["OFF"] * 3 + ["ON"] * 3
    random.Random(_seed(master_seed, "pilot_order", 0)).shuffle(
        first_conditions)
    pairs: list[dict[str, Any]] = []
    schedule: list[dict[str, Any]] = []
    for index, (seed_row, first) in enumerate(
            zip(pilot_seeds, first_conditions), 1):
        pair_id = f"pilot_{index:03d}"
        scene_seed = int(seed_row["scene_seed"])
        second = "ON" if first == "OFF" else "OFF"
        pairs.append({
            "pair_slot_id": pair_id,
            "batch_index": 1,
            "within_batch_index": index,
            "scene_seed": scene_seed,
            "conditions": ["OFF", "ON"],
            "excluded_from_final": True,
            "pilot_seed_id": seed_row["pilot_id"],
        })
        schedule.extend([
            {"sequence": len(schedule) + 1, "pair_slot_id": pair_id,
             "condition": first, "scene_seed": scene_seed},
            {"sequence": len(schedule) + 2, "pair_slot_id": pair_id,
             "condition": second, "scene_seed": scene_seed},
        ])
    output = _replace_schedule(
        run_dir, pairs, schedule, run_purpose="EXCLUDED_PILOT_6_PAIRS")
    _write_assigned_seed_manifest(output, pairs, schedule)
    return output


def prepare_repeat_run(
        results_root: Path, run_id: str, master_seed: int,
        pilot_source_run: Path) -> Path:
    """Prepare three OFF/ON repeats using accepted pilot seeds verbatim."""
    accepted = _jsonl(pilot_source_run / "accepted_seed_manifest.jsonl")
    if len(accepted) != 6:
        raise RuntimeError(
            f"E2A_REPEAT_REQUIRES_SIX_ACCEPTED_PILOT_PAIRS:{len(accepted)}")
    accepted.sort(key=lambda row: str(row["pair_slot_id"]))
    selected = accepted[:3]
    run_dir = prepare_run(
        results_root, run_id, master_seed, freeze_assignments=False)
    pairs: list[dict[str, Any]] = []
    schedule: list[dict[str, Any]] = []
    for index, source in enumerate(selected, 1):
        pair_id = f"repeat_{index:03d}"
        scene_seed = int(source["accepted_scene_seed"])
        source_order = list(source["condition_order"])
        first, second = reversed(source_order)
        pairs.append({
            "pair_slot_id": pair_id,
            "batch_index": 1,
            "within_batch_index": index,
            "scene_seed": scene_seed,
            "conditions": ["OFF", "ON"],
            "excluded_from_final": True,
            "repeat_of_pair_slot_id": source["pair_slot_id"],
        })
        schedule.extend([
            {"sequence": len(schedule) + 1, "pair_slot_id": pair_id,
             "condition": first, "scene_seed": scene_seed},
            {"sequence": len(schedule) + 2, "pair_slot_id": pair_id,
             "condition": second, "scene_seed": scene_seed},
        ])
    output = _replace_schedule(
        run_dir, pairs, schedule, run_purpose="EXCLUDED_PILOT_REPEAT_3_PAIRS",
        reserve_seeds=[], repeat_source_run=pilot_source_run)
    _write_assigned_seed_manifest(output, pairs, schedule)
    return output


class OwnedProcess:
    def __init__(self, name: str, command: list[str], cwd: Path,
                 env: dict[str, str], log_path: Path, *, stdin=False,
                 pre_stop_command: list[str] | None = None) -> None:
        self.name = name
        self._pre_stop_command = pre_stop_command
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = log_path.open("wb")
        self.log_path = log_path
        self.process = subprocess.Popen(
            command, cwd=str(cwd), env=env,
            stdin=subprocess.PIPE if stdin else subprocess.DEVNULL,
            stdout=self._log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    def send(self, line: str) -> None:
        if self.process.stdin is None:
            raise RuntimeError(f"E2A_PROCESS_HAS_NO_STDIN:{self.name}")
        self.process.stdin.write((line.rstrip("\n") + "\n").encode())
        self.process.stdin.flush()

    def stop(self, timeout: float = 12.0) -> None:
        if self._pre_stop_command is not None:
            subprocess.run(
                self._pre_stop_command,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=8.0,
                check=False,
            )
        if self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGINT)
            try:
                self.process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGTERM)
                try:
                    self.process.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    os.killpg(self.process.pid, signal.SIGKILL)
                    self.process.wait(timeout=5.0)
        self._log.close()


def _role_env(role: str, domain_id: int,
              config_path: Path) -> dict[str, str]:
    """Recreate one verified terminal environment without cross-role leakage."""
    path = ENV_SNAPSHOT_ROOT / f"{role}.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    important = document["environment"]["important"]
    env = dict(os.environ)
    isolated_names = {
        "AMENT_PREFIX_PATH", "CMAKE_PREFIX_PATH", "COLCON_PREFIX_PATH",
        "CONDA_DEFAULT_ENV", "CONDA_PREFIX", "CONDA_PROMPT_MODIFIER",
        "CONDA_SHLVL", "LD_LIBRARY_PATH", "LD_PRELOAD", "PYTHONHOME",
        "PYTHONPATH", "ROS_DISTRO", "ROS_PYTHON_VERSION", "ROS_VERSION",
        "VIRTUAL_ENV",
    }
    for name in list(env):
        if name in isolated_names or name.startswith("CONDA_PREFIX_"):
            env.pop(name, None)
    env.update({
        str(key): os.path.expandvars(os.path.expanduser(str(value)))
        for key, value in important.items()
    })
    env.update({
        "ROS_DOMAIN_ID": str(domain_id),
        "ROS_LOCALHOST_ONLY": "0",
        "RMW_IMPLEMENTATION": "rmw_fastrtps_cpp",
        "MOVEIT2_SEMANTIC_CONTRACT_E2A_CONFIG": str(config_path),
        "MOVEIT2_SEMANTIC_CONTRACT_E2A_EXPERIMENT_ENABLED": "1",
        "PYTHONUNBUFFERED": "1",
    })
    if role == "terminal1":
        env["TERM"] = "xterm-256color"
    return env


def _assert_empty_domain(domain_id: int, config_path: Path) -> None:
    env = _role_env("terminal2", domain_id, config_path)
    result = subprocess.run(
        ["/opt/ros/humble/bin/ros2", "node", "list", "--no-daemon"],
        env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        timeout=8.0, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"E2A_ROS_DOMAIN_PROBE_FAILED:{domain_id}:"
            f"{result.returncode}:{result.stdout.strip()}")
    nodes = [line.strip() for line in result.stdout.splitlines()
             if line.strip().startswith("/")]
    if nodes:
        raise RuntimeError(f"E2A_ROS_DOMAIN_NOT_EMPTY:{domain_id}:{nodes}")


def _wait_text(path: Path, needle: str, timeout: float,
               process: OwnedProcess | None = None,
               additional_processes: tuple[OwnedProcess, ...] = ()) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists() and needle in path.read_text(
                encoding="utf-8", errors="replace"):
            return
        watched = ((process,) if process is not None else ()) + additional_processes
        for watched_process in watched:
            if watched_process.process.poll() is not None:
                raise RuntimeError(
                    "E2A_PROCESS_EXITED_BEFORE_READINESS:"
                    f"{watched_process.name}:"
                    f"{watched_process.process.returncode}:"
                    f"{path.name}:{needle}")
        time.sleep(0.25)
    raise TimeoutError(f"E2A_READINESS_TIMEOUT:{path.name}:{needle}")


def _trial_from_manifest(run_dir: Path, pair_id: str,
                         condition: str) -> tuple[int, int]:
    manifest = json.loads((run_dir / "randomization_manifest.json").read_text())
    matches = [item for item in manifest["schedule"]
               if item["pair_slot_id"] == pair_id
               and item["condition"] == condition]
    if len(matches) != 1:
        raise ValueError("E2A_TRIAL_NOT_IN_FROZEN_MANIFEST")
    return int(matches[0]["scene_seed"]), int(matches[0]["sequence"])


def run_trial(run_dir: Path, pair_id: str, condition: str,
              domain_id: int, *, scene_seed_override: int | None = None,
              candidate_index: int = 0,
              seed_source: str = "PRIMARY") -> int:
    condition = condition.upper()
    if condition not in {"OFF", "ON"}:
        raise ValueError("condition must be OFF or ON")
    _external_runtime_dependency_hashes(require_present=True)
    if not AGENT_PYTHON.is_file():
        raise FileNotFoundError(
            "E2A_AGENT_PYTHON_MISSING: set MOVEIT2_SEMANTIC_CONTRACT_AGENT_PYTHON or "
            "MOVEIT2_SEMANTIC_CONTRACT_CONDA_ROOT/MOVEIT2_SEMANTIC_CONTRACT_AGENT_CONDA_ENV in .moveit2_semantic_contract.env: "
            + str(AGENT_PYTHON))
    if not HOST_ROS_PYTHON.is_file():
        raise FileNotFoundError(
            "E2A_HOST_ROS_PYTHON_MISSING: set MOVEIT2_SEMANTIC_CONTRACT_HOST_ROS_PYTHON in "
            ".moveit2_semantic_contract.env: " + str(HOST_ROS_PYTHON))
    _verify_source_manifest(run_dir)
    _verify_external_runtime_dependencies(run_dir)
    primary_scene_seed, sequence = _trial_from_manifest(
        run_dir, pair_id, condition)
    scene_seed = (primary_scene_seed if scene_seed_override is None
                  else int(scene_seed_override))
    trial_id = f"{pair_id}_{condition.lower()}"
    trial_dir = (run_dir / "trials" / trial_id).resolve()
    if trial_dir.exists() and any(trial_dir.iterdir()):
        raise FileExistsError(f"E2A_TRIAL_DIR_NOT_EMPTY:{trial_dir}")
    trial_dir.mkdir(parents=True)
    shared_name = f"moveit2_semantic_contract_e2a_{os.getpid()}_{sequence}"
    config_path = trial_dir / "trial_config.json"
    config = build_trial_config_document(
        run_id=run_dir.name, trial_id=trial_id, pair_slot_id=pair_id,
        condition=condition, scene_seed=scene_seed, output_dir=trial_dir,
        shared_memory_name=shared_name,
        frozen_command_path=(
            run_dir / "frozen_inputs" / pair_id
            / f"candidate_{candidate_index:02d}" / "planner_command.json"))
    _write_json(config_path, config)
    validated = load_trial_config(config_path)
    _assert_empty_domain(domain_id, config_path)
    base = _role_env("terminal2", domain_id, config_path)
    isaac_env = _role_env("terminal1", domain_id, config_path)
    host_ros = _role_env("terminal2", domain_id, config_path)
    recorder_env = _role_env("terminal5", domain_id, config_path)
    agent_env = _role_env("terminal4", domain_id, config_path)
    agent_env.update({
        "VLA_HF_LOCAL_ONLY": "1", "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    })
    processes: list[OwnedProcess] = []
    shm = E2ASharedState(shared_name, create=True)
    result = 1
    lifecycle_stage = "TRIAL_DIRECTORY_CREATED"
    command_activated = False
    try:
        lifecycle_stage = "ISAAC_STARTING"
        sim = OwnedProcess("isaac", [
            "/bin/bash", "-c",
            'source "$1" && shift && exec "$@"', "e2a-isaac",
            str(ISAAC_SETUP_ENV), str(ISAACLAB_LAUNCHER), "-p",
            str(VLM_ROOT / "vlm_stereo_sim.py"), "--enable_cameras",
            "--scenario", "Q2S1", "--e2a-config", str(config_path),
        ], ISAACLAB_RUNTIME_ROOT, isaac_env, trial_dir / "logs" / "isaac.log")
        processes.append(sim)
        _wait_text(sim.log_path, "Q2S1 시나리오 환경 세팅 완료", 120.0, sim)
        _wait_text(
            trial_dir / "scene_readiness.json", '"ready": true', 60.0, sim)

        lifecycle_stage = "BRIDGE_STARTING"
        bridge = OwnedProcess("bridge", [
            str(HOST_ROS_PYTHON), "vlm_panda/panda_bridge.py",
        ], ISAAC_ROOT, host_ros, trial_dir / "logs" / "bridge.log")
        processes.append(bridge)
        _wait_text(
            bridge.log_path, "Isaac-MoveIt2 Action Bridge Ready", 45.0,
            bridge)

        lifecycle_stage = "MOVEIT_STARTING"
        ttl_disabled = "true" if condition == "OFF" else "false"
        start_rviz = (
            "true" if os.environ.get("MOVEIT2_SEMANTIC_CONTRACT_E2A_SHOW_MOVEIT", "0") == "1"
            else "false")
        docker_command = (
            f"source {shlex.quote(CONTAINER_ROS_ROLLING_SETUP)} && "
            f"source {shlex.quote(CONTAINER_WORKSPACE + '/install/setup.bash')} && "
            "exec ros2 launch panda_vla_adapter panda_moveit.launch.py "
            f"start_rviz:={start_rviz} "
            f"ttl_disabled:={ttl_disabled} enable_forced_replan:=false "
            "e2a_experiment_enabled:=true "
            f"e2a_run_id:={validated.run_id} "
            f"e2a_config_sha256:={validated.config_sha256}"
        )
        moveit_env = [
            "--env", f"ROS_DOMAIN_ID={domain_id}",
            "--env", "ROS_LOCALHOST_ONLY=" + os.environ.get(
                "MOVEIT2_SEMANTIC_CONTRACT_ROS_LOCALHOST_ONLY", "0"),
            "--env", "RMW_IMPLEMENTATION=" + os.environ.get(
                "MOVEIT2_SEMANTIC_CONTRACT_RMW_IMPLEMENTATION", "rmw_fastrtps_cpp"),
        ]
        moveit = OwnedProcess("moveit", [
            "docker", "exec", *moveit_env, CONTAINER,
            "bash", "-lc", docker_command,
        ], WS_ROOT, base, trial_dir / "logs" / "moveit.log",
            pre_stop_command=[
                "docker", "exec", CONTAINER, "bash", "-lc",
                (
                    "pids=$(pgrep -f '[e]2a_run_id:="
                    f"{validated.run_id}') || exit 0; "
                    "for pid in $pids; do pkill -INT -P $pid || true; done; "
                    "for pid in $pids; do kill -INT $pid || true; done; "
                    "sleep 1; "
                    "for pid in $pids; do pkill -TERM -P $pid || true; done; "
                    "for pid in $pids; do kill -TERM $pid || true; done"
                ),
            ])
        processes.append(moveit)
        _wait_text(
            moveit.log_path,
            "Ready to take commands for planning group hand", 90.0, moveit)

        lifecycle_stage = "RECORDER_STARTING"
        recorder = OwnedProcess("recorder", [
            str(HOST_ROS_PYTHON), "vlm_panda/e2a_ros_recorder.py",
            "--config", str(config_path), "--timeout-sec",
            str(TERMINAL_TIMEOUT_SEC),
        ], ISAAC_ROOT, recorder_env, trial_dir / "logs" / "recorder.log")
        processes.append(recorder)
        _wait_text(
            trial_dir / "ros_recorder_ready.json", run_dir.name, 30.0,
            recorder)

        lifecycle_stage = "AGENT_STARTING"
        agent = OwnedProcess("agent", [
            str(AGENT_PYTHON),
            "vlm_panda/vla_agent.py",
        ], ISAAC_ROOT, agent_env, trial_dir / "logs" / "agent.log", stdin=True)
        processes.append(agent)
        _wait_text(agent.log_path, "VLAFastAgent ready", 180.0, agent)
        lifecycle_stage = "WAITING_FOR_PREBOUND_SCENE_IDENTITIES"
        _wait_text(trial_dir / "agent_events.jsonl",
                   "E2A_PREBOUND_TARGET_DESTINATION_READY", 180.0, agent,
                   additional_processes=(sim, bridge, moveit, recorder))
        lifecycle_stage = "COMMAND_ACTIVATING"
        agent.send("banana 놔 plate")
        command_activated = True
        lifecycle_stage = "COMMAND_ACTIVATED"

        result = recorder.process.wait(timeout=TERMINAL_TIMEOUT_SEC + 15.0)
        lifecycle_stage = "TERMINAL_RECORDED"
        integrity_path = trial_dir / "isaac_observer_integrity.json"
        _wait_text(integrity_path, '"finalized": true', 15.0, sim)
        integrity = json.loads(integrity_path.read_text(encoding="utf-8"))
        post_assignment_execution_flag = _post_assignment_execution_flag(
            trial_dir)
        observer_stream_valid = (
            bool(integrity.get("finalized"))
            and int(integrity.get("queue_drops", -1)) == 0
            and bool(integrity.get("contact_observer_active"))
            and int(integrity.get("rigid_body_state_record_count", 0)) > 0
            and bool(integrity.get("callback_p99_budget_pass")))
        if not observer_stream_valid:
            raise RuntimeError(
                "E2A_ISAAC_OBSERVER_INVALID:"
                + json.dumps(integrity, sort_keys=True))
        _write_json(trial_dir / "runner_result.json", {
            "schema_version": "e2a.runner_result.v2.5",
            "run_id": validated.run_id,
            "trial_id": validated.trial_id,
            "condition": condition,
            "scene_seed": scene_seed,
            "primary_scene_seed": primary_scene_seed,
            "seed_source": seed_source,
            "candidate_index": candidate_index,
            "sequence": sequence,
            "ros_domain_id": domain_id,
            "lifecycle_stage": lifecycle_stage,
            "command_activated": command_activated,
            "pre_command_technical_invalid": False,
            "post_assignment_execution_flag": (
                post_assignment_execution_flag),
            "post_assignment_execution_outcome_excluded": False,
            "seed_replacement_allowed": False,
            "observer_stream_valid": observer_stream_valid,
            "contact_positive_control_observed": bool(
                integrity.get("robot_target_positive_control_observed")),
            "recorder_exit_code": result,
            "owned_process_pids": {
                process.name: process.process.pid for process in processes},
        })
        return result
    except Exception as error:
        _write_json(trial_dir / "runner_result.json", {
            "schema_version": "e2a.runner_result.v2.5",
            "run_id": validated.run_id,
            "trial_id": validated.trial_id,
            "condition": condition,
            "scene_seed": scene_seed,
            "primary_scene_seed": primary_scene_seed,
            "seed_source": seed_source,
            "candidate_index": candidate_index,
            "sequence": sequence,
            "ros_domain_id": domain_id,
            "lifecycle_stage": lifecycle_stage,
            "command_activated": command_activated,
            "pre_command_technical_invalid": not command_activated,
            "status": ("PRE_COMMAND_TECHNICAL_INVALID"
                       if not command_activated
                       else "POST_ACTIVATION_INCOMPLETE"),
            "post_assignment_execution_outcome_excluded": False,
            "seed_replacement_allowed": False,
            "error": f"{type(error).__name__}:{error}",
            "owned_process_pids": {
                process.name: process.process.pid for process in processes},
        })
        raise
    finally:
        for process in reversed(processes):
            process.stop()
        shm.close()
        shm.unlink()


def _run_frozen_schedule_v2_3_legacy(
        run_dir: Path, domain_id: int,
        start_sequence: int, end_sequence: int | None) -> int:
    """Archived pre-v2.5 implementation; never called by the CLI."""
    raise RuntimeError("E2A_V2_3_OUTCOME_REPLACEMENT_PATH_DISABLED")
    contract_path = run_dir / "contract_and_endpoint_spec.json"
    contract = (json.loads(contract_path.read_text(encoding="utf-8"))
                if contract_path.is_file() else {})
    run_purpose = str(contract.get("run_purpose", "FINAL_30_PAIRS"))
    freeze = run_dir / (
        "PILOT_SCHEDULE_FROZEN"
        if run_purpose.startswith("EXCLUDED_PILOT")
        else "PROTOCOL_FROZEN")
    if not freeze.is_file():
        if freeze.name == "PROTOCOL_FROZEN":
            raise RuntimeError("E2A_FINAL_RUN_REQUIRES_PROTOCOL_FROZEN")
        raise RuntimeError(
            "E2A_PILOT_RUN_REQUIRES_PILOT_SCHEDULE_FROZEN")
    _verify_source_manifest(run_dir)
    document = json.loads(
        (run_dir / "randomization_manifest.json").read_text(encoding="utf-8"))
    selected = [
        row for row in document["schedule"]
        if int(row["sequence"]) >= start_sequence
        and (end_sequence is None or int(row["sequence"]) <= end_sequence)
    ]
    if not selected:
        raise ValueError("E2A_SELECTED_SCHEDULE_EMPTY")
    pair_order: list[str] = []
    for row in selected:
        if row["pair_slot_id"] not in pair_order:
            pair_order.append(row["pair_slot_id"])
    schedule_by_pair: dict[str, list[dict[str, Any]]] = {}
    for pair_id in pair_order:
        rows = [row for row in selected if row["pair_slot_id"] == pair_id]
        rows.sort(key=lambda row: int(row["sequence"]))
        if (len(rows) != 2
                or {row["condition"] for row in rows} != {"OFF", "ON"}):
            raise ValueError(
                "E2A_SEED_REPLACEMENT_REQUIRES_COMPLETE_PAIR:"
                f"{pair_id}")
        schedule_by_pair[pair_id] = rows
    pair_manifest = json.loads(
        (run_dir / "pair_slot_manifest.json").read_text(encoding="utf-8"))
    reserve = list(pair_manifest["reserve_seeds"])
    reserve_cursor = 0
    attempts_path = run_dir / "attempts.jsonl"
    replacement_path = run_dir / "seed_replacement_manifest.jsonl"
    accepted_path = run_dir / "accepted_seed_manifest.jsonl"
    for pair_id in pair_order:
        rows = schedule_by_pair[pair_id]
        primary_seed = int(rows[0]["scene_seed"])
        scene_seed = primary_seed
        candidate_index = 0
        seed_source = "PRIMARY"
        reserve_id: str | None = None
        while True:
            rejected = False
            rejected_condition: str | None = None
            rejected_reason: str | None = None
            for row in rows:
                oom_retry_index = 0
                while True:
                    attempt = {
                        "schema_version": "e2a.attempt.v2.3",
                        "run_id": run_dir.name,
                        "sequence": int(row["sequence"]),
                        "pair_slot_id": pair_id,
                        "condition": row["condition"],
                        "primary_scene_seed": primary_seed,
                        "scene_seed": scene_seed,
                        "seed_source": seed_source,
                        "reserve_id": reserve_id,
                        "candidate_index": candidate_index,
                        "infrastructure_retry_index": oom_retry_index,
                        "started_utc": datetime.now(timezone.utc).isoformat(),
                        "status": "STARTED",
                    }
                    _append_jsonl(attempts_path, attempt)
                    try:
                        code = run_trial(
                            run_dir, pair_id, row["condition"], domain_id,
                            scene_seed_override=scene_seed,
                            candidate_index=candidate_index,
                            seed_source=seed_source)
                        break
                    except Exception as error:
                        trial_dir = (
                            run_dir / "trials"
                            / f"{pair_id}_{row['condition'].lower()}")
                        if _llvm_oom_detected(trial_dir):
                            oom_retry_index += 1
                            archived = _archive_infrastructure_retry(
                                run_dir, pair_id, row["condition"],
                                candidate_index, scene_seed, oom_retry_index)
                            context = {
                                "run_id": run_dir.name,
                                "pair_slot_id": pair_id,
                                "condition": row["condition"],
                                "scene_seed": scene_seed,
                                "candidate_index": candidate_index,
                                "infrastructure_retry_index": oom_retry_index,
                                "archived_trial_path": archived,
                            }
                            _append_jsonl(attempts_path, {
                                **attempt,
                                "finished_utc": datetime.now(
                                    timezone.utc).isoformat(),
                                "status": "INFRASTRUCTURE_LLVM_OOM_RETRY",
                                "error": f"{type(error).__name__}:{error}",
                                "archived_trial_path": archived,
                                "seed_outcome_counted": False,
                            })
                            _wait_for_oom_stabilization(run_dir, context)
                            continue
                        _append_jsonl(attempts_path, {
                            **attempt,
                            "finished_utc": datetime.now(
                                timezone.utc).isoformat(),
                            "status": "INFRASTRUCTURE_EXCEPTION",
                            "error": f"{type(error).__name__}:{error}",
                        })
                        raise
                if code == SEED_INELIGIBLE_EXIT_CODE:
                    rejected = True
                    rejected_condition = row["condition"]
                    result_document = json.loads((
                        run_dir / "trials"
                        / f"{pair_id}_{row['condition'].lower()}"
                        / "runner_result.json").read_text(encoding="utf-8"))
                    rejected_reason = str(
                        result_document["seed_ineligibility_reason"])
                    status = "SEED_INELIGIBLE_PRE_CARRY_APPROACH"
                else:
                    status = "COMPLETED" if code == 0 else "TERMINAL_NONZERO"
                _append_jsonl(attempts_path, {
                    **attempt,
                    "finished_utc": datetime.now(timezone.utc).isoformat(),
                    "status": status,
                    "exit_code": code,
                })
                if rejected:
                    break
                if code != 0:
                    return code
            if not rejected:
                _append_jsonl(accepted_path, {
                    "schema_version": "e2a.accepted_seed.v2.3",
                    "run_id": run_dir.name,
                    "pair_slot_id": pair_id,
                    "primary_scene_seed": primary_seed,
                    "accepted_scene_seed": scene_seed,
                    "seed_source": seed_source,
                    "reserve_id": reserve_id,
                    "candidate_index": candidate_index,
                    "condition_order": [row["condition"] for row in rows],
                    "accepted_utc": datetime.now(timezone.utc).isoformat(),
                })
                break

            archived = _archive_rejected_candidate(
                run_dir, pair_id, candidate_index, scene_seed)
            if reserve_cursor >= len(reserve):
                _append_jsonl(replacement_path, {
                    "schema_version": "e2a.seed_replacement.v2.3",
                    "run_id": run_dir.name,
                    "pair_slot_id": pair_id,
                    "rejected_scene_seed": scene_seed,
                    "candidate_index": candidate_index,
                    "trigger_condition": rejected_condition,
                    "reason": rejected_reason,
                    "archived_trial_paths": archived,
                    "replacement_status": "RESERVE_EXHAUSTED",
                    "recorded_utc": datetime.now(timezone.utc).isoformat(),
                })
                raise RuntimeError("E2A_RESERVE_SEEDS_EXHAUSTED")
            replacement = reserve[reserve_cursor]
            reserve_cursor += 1
            next_seed = int(replacement["scene_seed"])
            _append_jsonl(replacement_path, {
                "schema_version": "e2a.seed_replacement.v2.3",
                "run_id": run_dir.name,
                "pair_slot_id": pair_id,
                "primary_scene_seed": primary_seed,
                "rejected_scene_seed": scene_seed,
                "rejected_seed_source": seed_source,
                "rejected_reserve_id": reserve_id,
                "candidate_index": candidate_index,
                "trigger_condition": rejected_condition,
                "reason": rejected_reason,
                "archived_trial_paths": archived,
                "replacement_scene_seed": next_seed,
                "replacement_reserve_id": replacement["reserve_id"],
                "condition_order_preserved": [
                    row["condition"] for row in rows],
                "recorded_utc": datetime.now(timezone.utc).isoformat(),
            })
            candidate_index += 1
            scene_seed = next_seed
            seed_source = "PRE_FROZEN_RESERVE"
            reserve_id = str(replacement["reserve_id"])
    return 0


def run_frozen_schedule(run_dir: Path, domain_id: int,
                        start_sequence: int, end_sequence: int | None) -> int:
    """Run the frozen assignment without outcome-based seed replacement.

    Execution outcomes after command activation remain in the assigned
    denominator.  Exact LLVM OOM and pre-terminal move_group SIGSEGV
    infrastructure failures are archived and retried using the same pair,
    condition, and already-assigned scene seed.  A narrowly identified
    pre-terminal OMPL stall after the fixed recorder timeout is handled the
    same way; terminal robot outcomes are never retried.
    """
    contract_path = run_dir / "contract_and_endpoint_spec.json"
    contract = (json.loads(contract_path.read_text(encoding="utf-8"))
                if contract_path.is_file() else {})
    run_purpose = str(contract.get("run_purpose", "FINAL_30_PAIRS"))
    freeze = run_dir / (
        "PILOT_SCHEDULE_FROZEN"
        if run_purpose.startswith("EXCLUDED_PILOT")
        else "PROTOCOL_FROZEN")
    if not freeze.is_file():
        if freeze.name == "PROTOCOL_FROZEN":
            raise RuntimeError("E2A_FINAL_RUN_REQUIRES_PROTOCOL_FROZEN")
        raise RuntimeError(
            "E2A_PILOT_RUN_REQUIRES_PILOT_SCHEDULE_FROZEN")
    _verify_source_manifest(run_dir)

    randomization = json.loads(
        (run_dir / "randomization_manifest.json").read_text(
            encoding="utf-8"))
    selected = [
        row for row in randomization["schedule"]
        if int(row["sequence"]) >= start_sequence
        and (end_sequence is None
             or int(row["sequence"]) <= end_sequence)]
    if not selected:
        raise ValueError("E2A_SELECTED_SCHEDULE_EMPTY")

    pair_ids = list(dict.fromkeys(
        str(row["pair_slot_id"]) for row in selected))
    for pair_id in pair_ids:
        rows = [row for row in selected if row["pair_slot_id"] == pair_id]
        if (len(rows) != 2
                or {row["condition"] for row in rows} != {"OFF", "ON"}):
            raise ValueError(
                "E2A_RUN_REQUIRES_COMPLETE_FROZEN_PAIR:" + pair_id)

    assigned_rows = _jsonl(run_dir / "accepted_seed_manifest.jsonl")
    assigned_by_pair = {
        str(row["pair_slot_id"]): row for row in assigned_rows}
    if len(assigned_by_pair) != len(assigned_rows):
        raise RuntimeError("E2A_DUPLICATE_ASSIGNED_PAIR")
    if (run_dir / "seed_replacement_manifest.jsonl").exists():
        raise RuntimeError("E2A_V2_5_FORBIDS_SEED_REPLACEMENT_MANIFEST")

    attempts_path = run_dir / "attempts.jsonl"
    for row in selected:
        pair_id = str(row["pair_slot_id"])
        assigned = assigned_by_pair.get(pair_id)
        if assigned is None:
            raise RuntimeError("E2A_ASSIGNED_PAIR_MISSING:" + pair_id)
        frozen_seed = int(row["scene_seed"])
        assigned_seed = int(assigned.get(
            "assigned_scene_seed", assigned["accepted_scene_seed"]))
        if assigned_seed != frozen_seed:
            raise RuntimeError("E2A_ASSIGNED_SEED_MISMATCH:" + pair_id)
        if bool(assigned.get("outcome_based_replacement_allowed", True)):
            raise RuntimeError(
                "E2A_ASSIGNED_MANIFEST_ALLOWS_OUTCOME_REPLACEMENT")

        infrastructure_retry_index = 0
        while True:
            attempt = {
                "schema_version": "e2a.attempt.v2.5",
                "run_id": run_dir.name,
                "sequence": int(row["sequence"]),
                "pair_slot_id": pair_id,
                "condition": row["condition"],
                "assigned_scene_seed": frozen_seed,
                "seed_source": "FROZEN_BEFORE_ROBOT_EXECUTION",
                "infrastructure_retry_index": infrastructure_retry_index,
                "started_utc": datetime.now(timezone.utc).isoformat(),
                "status": "STARTED",
            }
            _append_jsonl(attempts_path, attempt)
            try:
                code = run_trial(
                    run_dir, pair_id, row["condition"], domain_id,
                    scene_seed_override=frozen_seed,
                    candidate_index=0,
                    seed_source="FROZEN_BEFORE_ROBOT_EXECUTION")
            except Exception as error:
                trial_dir = (
                    run_dir / "trials"
                    / f"{pair_id}_{str(row['condition']).lower()}")
                llvm_oom = _llvm_oom_detected(trial_dir)
                moveit_sigsegv = _moveit_sigsegv_detected(trial_dir)
                moveit_stall = _moveit_preterminal_stall_detected(trial_dir)
                if llvm_oom or moveit_sigsegv or moveit_stall:
                    infrastructure_retry_index += 1
                    retry_kind = (
                        "oom" if llvm_oom else
                        "moveit_sigsegv" if moveit_sigsegv else
                        "moveit_stall")
                    archived = _archive_infrastructure_retry(
                        run_dir, pair_id, row["condition"], 0,
                        frozen_seed, infrastructure_retry_index,
                        retry_kind=retry_kind)
                    context = {
                        "run_id": run_dir.name,
                        "pair_slot_id": pair_id,
                        "condition": row["condition"],
                        "scene_seed": frozen_seed,
                        "candidate_index": 0,
                        "infrastructure_retry_index": infrastructure_retry_index,
                        "infrastructure_retry_kind": retry_kind,
                        "archived_trial_path": archived,
                    }
                    _append_jsonl(attempts_path, {
                        **attempt,
                        "finished_utc": datetime.now(
                            timezone.utc).isoformat(),
                        "status": (
                            "INFRASTRUCTURE_LLVM_OOM_RETRY" if llvm_oom
                            else "INFRASTRUCTURE_MOVEIT_SIGSEGV_RETRY"
                            if moveit_sigsegv
                            else "INFRASTRUCTURE_MOVEIT_STALL_RETRY"),
                        "error": f"{type(error).__name__}:{error}",
                        "archived_trial_path": archived,
                        "assigned_outcome_counted": False,
                        "replacement_seed_used": False,
                    })
                    if llvm_oom:
                        _wait_for_oom_stabilization(run_dir, context)
                    else:
                        # run_trial() has already cleaned up every owned
                        # process.  A short bounded pause lets DDS discovery
                        # remove the crashed launch graph before the same-seed
                        # attempt asserts that the domain is empty.
                        time.sleep(3.0)
                    continue
                _append_jsonl(attempts_path, {
                    **attempt,
                    "finished_utc": datetime.now(
                        timezone.utc).isoformat(),
                    "status": "INFRASTRUCTURE_EXCEPTION",
                    "error": f"{type(error).__name__}:{error}",
                    "assigned_outcome_counted": False,
                    "replacement_seed_used": False,
                })
                raise
            status = "ASSIGNED_OUTCOME_RETAINED"
            if code != 0:
                status = "ASSIGNED_TERMINAL_NONZERO_RETAINED"
            _append_jsonl(attempts_path, {
                **attempt,
                "finished_utc": datetime.now(timezone.utc).isoformat(),
                "status": status,
                "exit_code": code,
                "assigned_outcome_counted": True,
                "replacement_seed_used": False,
            })
            if code != 0:
                return code
            break
    return 0


def freeze_final_protocol(
        run_dir: Path, pilot_run: Path, repeat_run: Path) -> Path:
    """Create PROTOCOL_FROZEN only after excluded pilot gates pass."""
    freeze_path = run_dir / "PROTOCOL_FROZEN"
    if freeze_path.exists():
        raise FileExistsError("E2A_PROTOCOL_ALREADY_FROZEN")
    trials_dir = run_dir / "trials"
    if trials_dir.exists() and any(trials_dir.iterdir()):
        raise RuntimeError("E2A_CANNOT_FREEZE_AFTER_FINAL_EXECUTION_STARTED")
    final_contract = json.loads((
        run_dir / "contract_and_endpoint_spec.json").read_text(
            encoding="utf-8"))
    if int(final_contract["analysis"]["scheduled_pairs"]) != 30:
        raise RuntimeError("E2A_FINAL_FREEZE_REQUIRES_30_ASSIGNED_PAIRS")

    def load_gate(source: Path, expected_pairs: int) -> dict[str, Any]:
        summary_path = source / "analysis_summary_v2_5.json"
        if not summary_path.is_file():
            raise FileNotFoundError(
                "E2A_PILOT_ANALYSIS_MISSING:" + str(summary_path))
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        expected_trials = expected_pairs * 2
        checks = {
            "scheduled_pairs": summary.get("scheduled_pairs") == expected_pairs,
            "observed_trials": summary.get("observed_trials") == expected_trials,
            "complete_pairs": summary.get("complete_pairs") == expected_pairs,
            "full_three_blackout_exposure": (
                summary.get("full_three_blackout_exposure_trials") ==
                expected_trials),
            "clock_crosswalk": (
                summary.get("clock_crosswalk_complete_trials") ==
                expected_trials),
            "recovery_chain": (
                summary.get("recovery_chain_complete_trials") ==
                expected_trials),
            "recovery_before_next_blackout": (
                summary.get("recovery_before_next_blackout_trials") ==
                expected_trials),
            "analysis_complete": summary.get("final_run_complete") is True,
        }
        return {
            "run_dir": str(source.resolve()),
            "expected_pairs": expected_pairs,
            "checks": checks,
            "pass": all(checks.values()),
            "summary_sha256": hashlib.sha256(
                summary_path.read_bytes()).hexdigest(),
        }

    pilot_gate = load_gate(pilot_run, 6)
    repeat_gate = load_gate(repeat_run, 3)
    final_source = json.loads((
        run_dir / "source_manifest.json").read_text(encoding="utf-8"))
    pilot_source = json.loads((
        pilot_run / "source_manifest.json").read_text(encoding="utf-8"))
    repeat_source = json.loads((
        repeat_run / "source_manifest.json").read_text(encoding="utf-8"))
    source_equal = (
        final_source["sha256"] == pilot_source["sha256"]
        == repeat_source["sha256"])
    no_replacement_artifacts = all(
        not (source / "seed_replacement_manifest.jsonl").exists()
        for source in (run_dir, pilot_run, repeat_run))
    gate = {
        "schema_version": "e2a.protocol_freeze_gate.v2.5",
        "run_id": run_dir.name,
        "pilot": pilot_gate,
        "repeat": repeat_gate,
        "source_manifests_equal": source_equal,
        "seed_replacement_artifacts_absent": no_replacement_artifacts,
        "final_assignment_manifest_present": (
            run_dir / "accepted_seed_manifest.jsonl").is_file(),
        "pass": (
            pilot_gate["pass"] and repeat_gate["pass"]
            and source_equal and no_replacement_artifacts
            and (run_dir / "accepted_seed_manifest.jsonl").is_file()),
        "evaluated_utc": datetime.now(timezone.utc).isoformat(),
    }
    _write_json(run_dir / "pilot_recovery_gate.json", gate)
    if not gate["pass"]:
        raise RuntimeError(
            "E2A_PROTOCOL_FREEZE_GATE_FAILED:"
            + json.dumps(gate, sort_keys=True))
    freeze_path.write_text(
        "E2A_RECURRENT_GT_V2_5: pilot, repeat, source, clock, recovery, "
        "and no-replacement gates passed.\n",
        encoding="utf-8")
    return freeze_path


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    prepare.add_argument("--run-id", required=True)
    prepare.add_argument("--master-seed", type=int, required=True)
    prepare_pilot = sub.add_parser("prepare-pilot")
    prepare_pilot.add_argument(
        "--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    prepare_pilot.add_argument("--run-id", required=True)
    prepare_pilot.add_argument("--master-seed", type=int, required=True)
    prepare_repeat = sub.add_parser("prepare-repeat")
    prepare_repeat.add_argument(
        "--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    prepare_repeat.add_argument("--run-id", required=True)
    prepare_repeat.add_argument("--master-seed", type=int, required=True)
    prepare_repeat.add_argument(
        "--pilot-source-run", type=Path, required=True)
    freeze_final = sub.add_parser("freeze-final")
    freeze_final.add_argument("--run-dir", type=Path, required=True)
    freeze_final.add_argument("--pilot-run", type=Path, required=True)
    freeze_final.add_argument("--repeat-run", type=Path, required=True)
    trial = sub.add_parser("run-trial")
    trial.add_argument("--run-dir", type=Path, required=True)
    trial.add_argument("--pair", required=True)
    trial.add_argument("--condition", choices=["OFF", "ON", "off", "on"], required=True)
    trial.add_argument("--ros-domain-id", type=int, required=True)
    trial.add_argument("--i-understand-this-starts-simulation", action="store_true")
    schedule = sub.add_parser("run-schedule")
    schedule.add_argument("--run-dir", type=Path, required=True)
    schedule.add_argument("--ros-domain-id", type=int, required=True)
    schedule.add_argument("--start-sequence", type=int, default=1)
    schedule.add_argument("--end-sequence", type=int)
    schedule.add_argument(
        "--i-understand-this-starts-simulation", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare":
        output = prepare_run(args.results_root, args.run_id, args.master_seed)
        print(output)
        return 0
    if args.command == "prepare-pilot":
        output = prepare_pilot_run(
            args.results_root, args.run_id, args.master_seed)
        print(output)
        return 0
    if args.command == "prepare-repeat":
        output = prepare_repeat_run(
            args.results_root, args.run_id, args.master_seed,
            args.pilot_source_run.resolve())
        print(output)
        return 0
    if args.command == "freeze-final":
        output = freeze_final_protocol(
            args.run_dir.resolve(), args.pilot_run.resolve(),
            args.repeat_run.resolve())
        print(output)
        return 0
    if not args.i_understand_this_starts_simulation:
        parser.error(
            f"{args.command} requires --i-understand-this-starts-simulation")
    if not 1 <= args.ros_domain_id <= 232:
        parser.error("ROS domain must be in [1,232]")
    if args.command == "run-schedule":
        if not 1 <= args.start_sequence <= 60:
            parser.error("start sequence must be in [1,60]")
        if (args.end_sequence is not None and
                not args.start_sequence <= args.end_sequence <= 60):
            parser.error("end sequence must be in [start,60]")
        return run_frozen_schedule(
            args.run_dir.resolve(), args.ros_domain_id,
            args.start_sequence, args.end_sequence)
    return run_trial(
        args.run_dir.resolve(), args.pair, args.condition,
        args.ros_domain_id)


if __name__ == "__main__":
    raise SystemExit(main())
