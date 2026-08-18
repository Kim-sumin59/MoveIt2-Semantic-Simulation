import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener
import json
import csv
import math
import os
import time
import argparse
import copy
import queue
import threading
from pathlib import Path
import numpy as np
from vla_policy_helpers import parse_manual_collision_observation
from vla_policy_helpers import resolve_runtime_path

def wrap_angle(diff):
    return (diff + 180) % 360 - 180

OCCLUSION_DURATION_S = 1.6

Q2S2B_SCHEMA_VERSION = 5
Q2S2B_ARTIFACT_WAIT_TIMEOUT_SEC = 2.0
Q2S2B_MIN_RETRY_SAMPLES = 5
Q2S2B_ANGLE_VIOLATION_DEG = 15.0
Q2S2B_TF_SAMPLE_HZ = 20.0
Q2S2B_BASE_FRAME = "panda_link0"
Q2S2B_TOOL_FRAME = "panda_link8"
Q2S2B_CSV_FIELDS = [
    "Run_ID", "Trial_ID", "Schema_Version", "Policy_Mode",
    "Configured_TTL_sec", "Initial_Policy_Source", "Initial_Keep_Upright",
    "Initial_Speed_Scaling", "Initial_VLM_Called", "Initial_VLM_Latency_sec",
    "Cpp_Policy_Active_At_Replan", "Cpp_Keep_Upright_At_Replan",
    "Cpp_TTL_Remaining_At_Replan_sec", "Cpp_Speed_Scaling_At_Replan",
    "Replan_Reason", "Raw_Replan_Reason", "Raw_Failed_Step",
    "Retry_Policy_Source", "Retry_Cache_Used",
    "Retry_VLM_Called", "Retry_VLM_Latency_sec", "Retry_Command_Keep_Upright",
    "Retry_Command_Speed_Scaling", "Retry_Command_TTL_sec", "Policy_Flip",
    "Keep_Upright_Maintained", "Keep_Upright_Changed",
    "Speed_Scaling_Delta", "Speed_Scaling_Changed",
    "Initial_To_Retry_Keep_Upright_Maintained",
    "Initial_To_Retry_Speed_Delta", "Initial_To_Retry_Speed_Changed",
    "Forced_Replan_Count", "Replan_Count", "Carry_Max_Angle_deg",
    "Carry_Mean_Velocity_m_s", "Path_Length_m", "Carry_Duration_sec",
    "Retry_Carry_Max_Angle_deg", "Retry_Carry_Mean_Angle_deg",
    "Retry_Carry_Angle_Violation_Ratio",
    "Retry_Carry_Mean_Velocity_m_s", "Retry_Carry_Max_Velocity_m_s",
    "Retry_Carry_Path_Length_m", "Retry_Carry_Duration_sec",
    "Retry_Sample_Count",
    "Total_Duration_sec", "Success", "Failure_Stage", "Valid_Trial",
    "Invalid_Reason", "Initial_Crop_Path", "Retry_Crop_Path",
]


class _BoundedArtifactWriter:
    """Single bounded writer for Q2S2b JSON, JSONL, summary, and CSV files."""

    def __init__(self, max_queue_size=32):
        self._queue = queue.Queue(maxsize=max_queue_size)
        self._stop = threading.Event()
        self._pending_lock = threading.Lock()
        self._pending = {}
        self._errors_lock = threading.Lock()
        self._errors = []
        self._thread = threading.Thread(
            target=self._run, name="q2s2b-result-writer", daemon=True)
        self._thread.start()

    def enqueue(self, *, job_id, kind, run_id, trial_id, path, payload):
        job = {
            "job_id": str(job_id),
            "kind": str(kind),
            "run_id": str(run_id),
            "trial_id": str(trial_id) if trial_id is not None else None,
            "path": str(path),
            "payload": copy.deepcopy(payload),
        }
        with self._pending_lock:
            self._pending[job["job_id"]] = {
                key: job[key] for key in
                ("job_id", "kind", "run_id", "trial_id", "path")
            }
        try:
            self._queue.put_nowait(job)
            return None
        except queue.Full:
            with self._pending_lock:
                self._pending.pop(job["job_id"], None)
            return f"ARTIFACT_QUEUE_FULL: {job['job_id']}"

    def _record_error(self, job, error):
        item = {
            "run_id": job["run_id"],
            "trial_id": job["trial_id"],
            "job_id": job["job_id"],
            "artifact_save_error": error,
        }
        with self._errors_lock:
            self._errors.append(item)

    def drain_errors(self):
        with self._errors_lock:
            errors = list(self._errors)
            self._errors.clear()
        return errors

    def _error_snapshot(self, run_id, trial_id):
        with self._errors_lock:
            return [
                item["artifact_save_error"] for item in self._errors
                if item["run_id"] == run_id and
                item["trial_id"] in (None, trial_id)
            ]

    def has_pending(self, trial_id=None):
        with self._pending_lock:
            if trial_id is None:
                return bool(self._pending)
            return any(
                item["trial_id"] == trial_id for item in self._pending.values())

    @staticmethod
    def _write_json(path, payload):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as output:
            json.dump(payload, output, ensure_ascii=False, indent=2)

    @staticmethod
    def _mark_artifact_failure(row, invalid, artifact_errors):
        if artifact_errors and "ARTIFACT_SAVE_FAILED" not in invalid:
            invalid.append("ARTIFACT_SAVE_FAILED")
        row["Valid_Trial"] = not invalid
        row["Invalid_Reason"] = ";".join(invalid)

    def _finalize_trial(self, job):
        payload = job["payload"]
        row = dict(payload["row"])
        invalid = list(payload["invalid_reasons"])
        artifact_errors = list(payload["artifact_errors"])
        artifact_errors.extend(
            self._error_snapshot(job["run_id"], job["trial_id"]))

        artifact_errors = list(dict.fromkeys(artifact_errors))
        self._mark_artifact_failure(row, invalid, artifact_errors)

        summary = {
            "run_id": job["run_id"],
            "trial_id": job["trial_id"],
            "schema_version": Q2S2B_SCHEMA_VERSION,
            "valid_trial": row["Valid_Trial"],
            "invalid_reasons": invalid,
            "event_counts": payload["event_counts"],
            "metrics": row,
            "diagnostics": payload.get("diagnostics", {}),
            "artifact_save_error": artifact_errors or None,
            "artifact_errors": artifact_errors,
        }
        summary_path = Path(payload["summary_path"])
        try:
            self._write_json(summary_path, summary)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            artifact_errors.append(error)
            self._record_error(job, error)
            self._mark_artifact_failure(row, invalid, artifact_errors)

        csv_path = Path(payload["csv_path"])
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not csv_path.exists()
        with open(csv_path, "a", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=Q2S2B_CSV_FIELDS)
            if write_header:
                writer.writeheader()
            writer.writerow(row)

    def _handle(self, job):
        path = Path(job["path"])
        if job["kind"] == "json":
            self._write_json(path, job["payload"])
        elif job["kind"] == "jsonl":
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as output:
                output.write(json.dumps(job["payload"], ensure_ascii=False) + "\n")
        elif job["kind"] == "finalize":
            self._finalize_trial(job)
        else:
            raise ValueError(f"unknown artifact job kind: {job['kind']}")

    def _run(self):
        while not self._stop.is_set() or not self._queue.empty():
            try:
                job = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                self._handle(job)
            except Exception as exc:
                self._record_error(job, f"{type(exc).__name__}: {exc}")
            finally:
                with self._pending_lock:
                    self._pending.pop(job["job_id"], None)
                self._queue.task_done()

    def shutdown(self, timeout_sec=2.0):
        self._stop.set()
        self._thread.join(timeout=max(0.0, timeout_sec))
        with self._pending_lock:
            unresolved = [dict(item) for item in self._pending.values()]
        for item in unresolved:
            self._record_error(
                item, f"ARTIFACT_FLUSH_TIMEOUT: {item['job_id']}")
        return unresolved


class Q2S2bEventRecorder:
    """Pure-Python structured event recorder used by ROS and synthetic tests."""

    def __init__(self, results_root=None,
                 artifact_wait_timeout_sec=Q2S2B_ARTIFACT_WAIT_TIMEOUT_SEC):
        self.results_root = resolve_runtime_path(
            results_root,
            "Q2S2B_RESULTS_ROOT",
            "/tmp/moveit2_semantic_contract_q2s2b_results",
        )
        self.run_id = None
        self.run_dir = None
        self.csv_path = None
        self.events_path = None
        self._trials = {}
        self._written_trials = set()
        self._finalize_enqueued = set()
        self._global_io_errors = []
        self._open_trial_id = None
        self._artifact_wait_timeout_sec = max(
            0.0, float(artifact_wait_timeout_sec))
        self._writer = _BoundedArtifactWriter(max_queue_size=32)

    @staticmethod
    def _new_trial_state():
        return {
            "events": [], "seen": set(), "metrics": {}, "io_errors": [],
            "ended": False, "trial_id_mismatch": False,
            "forced_replan_triggered": False,
            "artifact_status": {}, "artifact_deadline": None,
            "artifact_missing_reported": set(),
        }

    def _collect_writer_errors(self):
        for item in self._writer.drain_errors():
            trial_id = item.get("trial_id")
            error = item.get("artifact_save_error")
            if trial_id is None:
                self._global_io_errors.append(error)
                continue
            state = self._trials.get(trial_id)
            if state is not None:
                state["io_errors"].append(error)
            else:
                self._global_io_errors.append(error)

    def _activate_run(self, run_id):
        self.run_id = run_id
        self.run_dir = self.results_root / run_id
        self.csv_path = self.run_dir / "q2s2b_metrics_v5.csv"
        self.events_path = self.run_dir / "q2s2b_events.jsonl"
        self._trials = {}
        self._written_trials = set()
        self._finalize_enqueued = set()
        self._global_io_errors = []
        self._open_trial_id = None

    @staticmethod
    def _event_key(event):
        if event.get("event_id"):
            return event["event_id"]
        event_type = event.get("event_type")
        suffix = (
            event.get("phase") if event_type == "POLICY_DECISION" else
            event.get("trigger_count") if event_type == "FORCED_REPLAN_TRIGGERED" else
            "single"
        )
        return f"{event.get('run_id')}:{event.get('trial_id')}:{event_type}:{suffix}"

    def process_event(self, event):
        self._collect_writer_errors()
        event = dict(event)
        run_id = event.get("run_id")
        trial_id = event.get("trial_id")
        event_type = event.get("event_type")
        if not run_id or not trial_id or not event_type:
            return False
        if self.run_id != run_id:
            self._activate_run(run_id)

        state = self._trials.setdefault(trial_id, self._new_trial_state())
        key = self._event_key(event)
        if key in state["seen"]:
            return False
        if event_type == "FORCED_REPLAN_TRIGGERED":
            state["forced_replan_triggered"] = True
        elif event_type == "CARRY_RETRY_RECEIVED":
            raw_reason = event.get("reason")
            raw_failed_step = event.get("failed_step")
            event["replan_reason"] = (
                "FORCED_REPLAN"
                if state["forced_replan_triggered"] else raw_reason)
            event["raw_replan_reason"] = raw_reason
            event["raw_failed_step"] = raw_failed_step
        if event_type == "TRIAL_START":
            if self._open_trial_id is not None and self._open_trial_id != trial_id:
                state["trial_id_mismatch"] = True
                previous = self._trials.get(self._open_trial_id)
                if previous is not None:
                    previous["trial_id_mismatch"] = True
            self._open_trial_id = trial_id
        elif self._open_trial_id is not None and self._open_trial_id != trial_id:
            state["trial_id_mismatch"] = True
            previous = self._trials.get(self._open_trial_id)
            if previous is not None:
                previous["trial_id_mismatch"] = True
        state["seen"].add(key)
        state["events"].append(dict(event))
        if event.get("artifact_save_error"):
            state["io_errors"].append(str(event["artifact_save_error"]))
        if event_type == "ARTIFACT_STATUS":
            source_event_id = event.get("source_event_id")
            if source_event_id:
                state["artifact_status"][str(source_event_id)] = dict(event)
            if (event.get("status") == "FAILED" and
                    not event.get("artifact_save_error")):
                state["io_errors"].append(
                    f"CROP_ARTIFACT_SAVE_FAILED: "
                    f"{event.get('artifact_path')}")

        error = self._writer.enqueue(
            job_id=f"{key}:jsonl",
            kind="jsonl",
            run_id=run_id,
            trial_id=trial_id,
            path=self.events_path,
            payload=event,
        )
        if error:
            state["io_errors"].append(error)

        if event_type == "POLICY_DECISION":
            phase = event.get("phase")
            if phase in ("initial", "retry"):
                policy_path = (
                    self.run_dir / "trials" / trial_id / f"{phase}_policy.json")
                error = self._writer.enqueue(
                    job_id=f"{key}:policy_json",
                    kind="json",
                    run_id=run_id,
                    trial_id=trial_id,
                    path=policy_path,
                    payload=event,
                )
                if error:
                    state["io_errors"].append(error)
        elif event_type == "TRIAL_END":
            state["ended"] = True
            state["artifact_deadline"] = (
                time.monotonic() + self._artifact_wait_timeout_sec)
            if self._open_trial_id == trial_id:
                self._open_trial_id = None
        return True

    def update_metrics(self, trial_id, metrics):
        state = self._trials.setdefault(trial_id, self._new_trial_state())
        state["metrics"].update(metrics)

    def artifacts_resolved(self, trial_id, force_timeout=False):
        state = self._trials.get(trial_id)
        if state is None:
            return False
        expected = [
            event for event in state["events"]
            if event.get("event_type") == "POLICY_DECISION" and
            event.get("crop_path")
        ]
        unresolved = []
        for event in expected:
            source_event_id = str(event.get("event_id") or "")
            status_event = state["artifact_status"].get(source_event_id, {})
            if status_event.get("status") not in ("SAVED", "FAILED"):
                unresolved.append(event)
        if not unresolved:
            return True

        deadline = state.get("artifact_deadline")
        if not force_timeout:
            if deadline is None or time.monotonic() < deadline:
                return False

        for event in unresolved:
            crop_path = str(event.get("crop_path"))
            if Path(crop_path).is_file():
                continue
            error = f"CROP_ARTIFACT_MISSING: {crop_path}"
            if error not in state["artifact_missing_reported"]:
                state["artifact_missing_reported"].add(error)
                state["io_errors"].append(error)
        return True

    def ended_trial_ids(self):
        return [
            trial_id for trial_id, state in self._trials.items()
            if state["ended"] and trial_id not in self._written_trials
        ]

    def trial_ids(self):
        return [
            trial_id for trial_id in self._trials
            if trial_id not in self._written_trials
        ]

    @staticmethod
    def _first(events, event_type, phase=None):
        return next((
            event for event in events
            if event.get("event_type") == event_type and
            (phase is None or event.get("phase") == phase)
        ), None)

    @staticmethod
    def _count(events, event_type):
        return sum(event.get("event_type") == event_type for event in events)

    def _build_row(self, trial_id, state):
        self._collect_writer_errors()
        events = state["events"]
        metrics = state["metrics"]
        start = self._first(events, "TRIAL_START") or {}
        initial = self._first(events, "POLICY_DECISION", "initial") or {}
        retry = self._first(events, "POLICY_DECISION", "retry") or {}
        trigger = self._first(events, "FORCED_REPLAN_TRIGGERED") or {}
        cpp_retry = self._first(events, "CARRY_RETRY_RECEIVED") or {}
        carry_only = self._first(events, "CARRY_ONLY_PUBLISHED") or {}
        end = self._first(events, "TRIAL_END") or {}
        invalid = []

        def add_invalid(reason):
            if reason not in invalid:
                invalid.append(reason)

        count_checks = [
            ("TRIAL_START", "TRIAL_START_MISSING", "MULTIPLE_TRIAL_START"),
            ("FORCED_REPLAN_TRIGGERED", "FORCED_REPLAN_NOT_TRIGGERED", "MULTIPLE_FORCED_REPLANS"),
            ("CARRY_RETRY_RECEIVED", "CARRY_RETRY_MISSING", "MULTIPLE_CARRY_RETRY"),
            ("CARRY_ONLY_PUBLISHED", "CARRY_ONLY_NOT_PUBLISHED", "MULTIPLE_CARRY_ONLY_PUBLISHED"),
            ("TRIAL_END", "TRIAL_END_MISSING", "MULTIPLE_TRIAL_END"),
        ]
        for event_type, missing, multiple in count_checks:
            count = self._count(events, event_type)
            if count == 0:
                add_invalid(missing)
            elif count > 1:
                add_invalid(multiple)

        initial_policy_count = sum(
            event.get("event_type") == "POLICY_DECISION" and
            event.get("phase") == "initial" for event in events)
        retry_policy_count = sum(
            event.get("event_type") == "POLICY_DECISION" and
            event.get("phase") == "retry" for event in events)
        if initial_policy_count == 0:
            add_invalid("INITIAL_POLICY_DECISION_MISSING")
        elif initial_policy_count > 1:
            add_invalid("MULTIPLE_INITIAL_POLICY_DECISION")
        if retry_policy_count == 0:
            add_invalid("RETRY_POLICY_DECISION_MISSING")
        elif retry_policy_count > 1:
            add_invalid("MULTIPLE_RETRY_POLICY_DECISION")

        if (state.get("trial_id_mismatch") or
                any(event.get("trial_id") != trial_id for event in events)):
            add_invalid("TRIAL_ID_MISMATCH")
        carry_move_ns = trigger.get("carry_move_start_monotonic_time_ns")
        trigger_ns = trigger.get("monotonic_time_ns")
        if (carry_move_ns is None or trigger_ns is None or
                trigger_ns <= carry_move_ns):
            add_invalid("FORCED_REPLAN_BEFORE_CARRY_MOVE_START")

        cpp_fields = [
            cpp_retry.get("policy_active_cpp"), cpp_retry.get("keep_upright_cpp"),
            cpp_retry.get("ttl_remaining_cpp_sec"), cpp_retry.get("speed_scaling_cpp"),
        ]
        if any(value is None for value in cpp_fields):
            add_invalid("INVALID_CPP_POLICY_SNAPSHOT")

        retry_source = retry.get("policy_source")
        retry_cache_used = retry.get("cache_used")
        retry_vlm_called = retry.get("policy_vlm_called")
        if (carry_only.get("retry_policy_source") != retry_source or
                carry_only.get("retry_policy_vlm_called") != retry_vlm_called or
                carry_only.get("retry_keep_upright") != retry.get("keep_upright")):
            add_invalid("RETRY_POLICY_EVENT_MISMATCH")
        if retry_source == "cache":
            if retry_cache_used is not True:
                add_invalid("CACHE_NOT_USED_IN_CACHED_MODE")
            if retry_vlm_called is not False:
                add_invalid("VLM_CALLED_IN_CACHED_MODE")
            if (cpp_retry.get("policy_active_cpp") is not True or
                    not isinstance(cpp_retry.get("ttl_remaining_cpp_sec"), (int, float)) or
                    cpp_retry.get("ttl_remaining_cpp_sec") <= 0):
                add_invalid("INVALID_CPP_POLICY_SNAPSHOT")
        elif retry_source == "vlm":
            if retry_cache_used is True:
                add_invalid("CACHE_USED_IN_REQUERY_MODE")
            if retry_vlm_called is not True:
                add_invalid("VLM_NOT_CALLED_IN_REQUERY_MODE")
            if carry_only.get("retry_policy_ttl_sec") != 0:
                add_invalid("INVALID_REQUERY_TTL")
        elif retry_source == "no_policy":
            if retry_cache_used is True:
                add_invalid("CACHE_USED_IN_NO_POLICY_MODE")
            if retry_vlm_called is not False:
                add_invalid("VLM_CALLED_IN_NO_POLICY_MODE")
            if (carry_only.get("retry_keep_upright") is not False or
                    carry_only.get("retry_speed_scaling") != 1.0 or
                    carry_only.get("retry_policy_ttl_sec") != 0):
                add_invalid("INVALID_NO_POLICY_COMMAND")
        else:
            add_invalid("RETRY_POLICY_SOURCE_MISSING")

        if state["io_errors"] or self._global_io_errors:
            add_invalid("ARTIFACT_SAVE_FAILED")

        initial_upright = initial.get("keep_upright")
        retry_upright = carry_only.get("retry_keep_upright")
        cpp_upright = cpp_retry.get("keep_upright_cpp")
        initial_speed = initial.get("speed_scaling")
        cpp_speed = cpp_retry.get("speed_scaling_cpp")
        retry_speed = carry_only.get("retry_speed_scaling")

        if initial_upright is not True:
            add_invalid("INITIAL_UPRIGHT_NOT_ACTIVE")
        if metrics.get("retry_execution_started") is not True:
            add_invalid("RETRY_EXECUTION_NOT_STARTED")
        if metrics.get("retry_execution_ended") is not True:
            add_invalid("RETRY_EXECUTION_END_MISSING")
        retry_sample_count = metrics.get("retry_sample_count")
        if (not isinstance(retry_sample_count, int) or
                isinstance(retry_sample_count, bool) or
                retry_sample_count < Q2S2B_MIN_RETRY_SAMPLES):
            add_invalid("INSUFFICIENT_RETRY_SAMPLES")
        if (metrics.get("retry_execution_started") is True and
                retry_sample_count == 0 and
                metrics.get("retry_tf_lookup_failure_count", 0) > 0):
            add_invalid("RETRY_TF_UNAVAILABLE")

        valid_upright_inputs = all(
            isinstance(value, bool)
            for value in (initial_upright, cpp_upright, retry_upright))
        valid_speed_inputs = all(
            isinstance(value, (int, float)) and
            not isinstance(value, bool) and math.isfinite(float(value))
            for value in (initial_speed, cpp_speed, retry_speed))
        if not valid_upright_inputs or not valid_speed_inputs:
            add_invalid("INVALID_POLICY_CHANGE_INPUT")

        keep_upright_maintained = (
            cpp_upright == retry_upright
            if isinstance(cpp_upright, bool) and
            isinstance(retry_upright, bool) else None)
        keep_upright_changed = (
            not keep_upright_maintained
            if keep_upright_maintained is not None else None)
        speed_scaling_delta = (
            float(retry_speed) - float(cpp_speed)
            if all(
                isinstance(value, (int, float)) and
                not isinstance(value, bool) and math.isfinite(float(value))
                for value in (retry_speed, cpp_speed))
            else None)
        speed_scaling_changed = (
            abs(speed_scaling_delta) > 1e-6
            if speed_scaling_delta is not None else None)
        initial_to_retry_keep_upright_maintained = (
            initial_upright == retry_upright
            if isinstance(initial_upright, bool) and
            isinstance(retry_upright, bool) else None)
        initial_to_retry_speed_delta = (
            float(retry_speed) - float(initial_speed)
            if all(
                isinstance(value, (int, float)) and
                not isinstance(value, bool) and math.isfinite(float(value))
                for value in (retry_speed, initial_speed))
            else None)
        initial_to_retry_speed_changed = (
            abs(initial_to_retry_speed_delta) > 1e-6
            if initial_to_retry_speed_delta is not None else None)
        policy_flip = (
            initial_upright != retry_upright
            if isinstance(initial_upright, bool) and
            isinstance(retry_upright, bool) else None)
        forced_replan_triggered = (
            state.get("forced_replan_triggered") is True)
        raw_replan_reason = cpp_retry.get(
            "raw_replan_reason", cpp_retry.get("reason"))
        raw_failed_step = cpp_retry.get(
            "raw_failed_step", cpp_retry.get("failed_step"))
        replan_reason = (
            "FORCED_REPLAN" if forced_replan_triggered
            else raw_replan_reason)

        row = {
            "Run_ID": self.run_id,
            "Trial_ID": trial_id,
            "Schema_Version": Q2S2B_SCHEMA_VERSION,
            "Policy_Mode": start.get("policy_mode"),
            "Configured_TTL_sec": start.get("configured_ttl_sec"),
            "Initial_Policy_Source": initial.get("policy_source"),
            "Initial_Keep_Upright": initial_upright,
            "Initial_Speed_Scaling": initial.get("speed_scaling"),
            "Initial_VLM_Called": initial.get("policy_vlm_called"),
            "Initial_VLM_Latency_sec": initial.get("vlm_latency_sec"),
            "Cpp_Policy_Active_At_Replan": cpp_retry.get("policy_active_cpp"),
            "Cpp_Keep_Upright_At_Replan": cpp_retry.get("keep_upright_cpp"),
            "Cpp_TTL_Remaining_At_Replan_sec": cpp_retry.get("ttl_remaining_cpp_sec"),
            "Cpp_Speed_Scaling_At_Replan": cpp_retry.get("speed_scaling_cpp"),
            "Replan_Reason": replan_reason,
            "Raw_Replan_Reason": raw_replan_reason,
            "Raw_Failed_Step": raw_failed_step,
            "Retry_Policy_Source": retry_source,
            "Retry_Cache_Used": retry_cache_used,
            "Retry_VLM_Called": retry_vlm_called,
            "Retry_VLM_Latency_sec": retry.get("vlm_latency_sec"),
            "Retry_Command_Keep_Upright": retry_upright,
            "Retry_Command_Speed_Scaling": carry_only.get("retry_speed_scaling"),
            "Retry_Command_TTL_sec": carry_only.get("retry_policy_ttl_sec"),
            "Policy_Flip": policy_flip,
            "Keep_Upright_Maintained": keep_upright_maintained,
            "Keep_Upright_Changed": keep_upright_changed,
            "Speed_Scaling_Delta": speed_scaling_delta,
            "Speed_Scaling_Changed": speed_scaling_changed,
            "Initial_To_Retry_Keep_Upright_Maintained": (
                initial_to_retry_keep_upright_maintained),
            "Initial_To_Retry_Speed_Delta": initial_to_retry_speed_delta,
            "Initial_To_Retry_Speed_Changed": (
                initial_to_retry_speed_changed),
            "Forced_Replan_Count": self._count(events, "FORCED_REPLAN_TRIGGERED"),
            "Replan_Count": self._count(events, "CARRY_RETRY_RECEIVED"),
            "Carry_Max_Angle_deg": metrics.get("carry_max_angle_deg"),
            "Carry_Mean_Velocity_m_s": metrics.get("carry_mean_velocity_m_s"),
            "Path_Length_m": metrics.get("path_length_m"),
            "Carry_Duration_sec": metrics.get("carry_duration_sec"),
            "Retry_Carry_Max_Angle_deg": (
                metrics.get("retry_carry_max_angle_deg")),
            "Retry_Carry_Mean_Angle_deg": (
                metrics.get("retry_carry_mean_angle_deg")),
            "Retry_Carry_Angle_Violation_Ratio": (
                metrics.get("retry_carry_angle_violation_ratio")),
            "Retry_Carry_Mean_Velocity_m_s": (
                metrics.get("retry_carry_mean_velocity_m_s")),
            "Retry_Carry_Max_Velocity_m_s": (
                metrics.get("retry_carry_max_velocity_m_s")),
            "Retry_Carry_Path_Length_m": (
                metrics.get("retry_carry_path_length_m")),
            "Retry_Carry_Duration_sec": (
                metrics.get("retry_carry_duration_sec")),
            "Retry_Sample_Count": retry_sample_count,
            "Total_Duration_sec": end.get("total_duration_sec"),
            "Success": end.get("success"),
            "Failure_Stage": end.get("failure_stage"),
            "Valid_Trial": not invalid,
            "Invalid_Reason": ";".join(invalid),
            "Initial_Crop_Path": initial.get("crop_path"),
            "Retry_Crop_Path": retry.get("crop_path"),
        }
        return row, invalid

    def finalize_trial(self, trial_id):
        if trial_id in self._finalize_enqueued:
            return False
        state = self._trials.get(trial_id)
        if state is None:
            return False
        if not self.artifacts_resolved(trial_id):
            return False
        row, invalid = self._build_row(trial_id, state)
        metrics = state["metrics"]
        payload = {
            "row": row,
            "invalid_reasons": invalid,
            "event_counts": {
                event_type: self._count(state["events"], event_type)
                for event_type in (
                    "TRIAL_START", "POLICY_DECISION", "FORCED_REPLAN_TRIGGERED",
                    "CARRY_RETRY_RECEIVED", "CARRY_ONLY_PUBLISHED", "TRIAL_END")
            },
            "artifact_errors": state["io_errors"] + self._global_io_errors,
            "diagnostics": {
                "Retry_TF_Lookup_Failure_Count": metrics.get(
                    "retry_tf_lookup_failure_count"),
                "Retry_TF_First_Sample_Delay_sec": metrics.get(
                    "retry_tf_first_sample_delay_sec"),
                "Retry_TF_Mean_Interval_sec": metrics.get(
                    "retry_tf_mean_interval_sec"),
                "Retry_TF_Max_Interval_sec": metrics.get(
                    "retry_tf_max_interval_sec"),
                "Retry_TF_Coverage_Ratio": metrics.get(
                    "retry_tf_coverage_ratio"),
                "Retry_TF_Nonpositive_Interval_Count": metrics.get(
                    "retry_tf_nonpositive_interval_count"),
                "Retry_TF_Invalid_Sample_Count": metrics.get(
                    "retry_tf_invalid_sample_count"),
                "Retry_TF_Last_Error": metrics.get("retry_tf_last_error"),
            },
            "summary_path": str(
                self.run_dir / "trials" / trial_id / "trial_summary.json"),
            "csv_path": str(self.csv_path),
        }
        error = self._writer.enqueue(
            job_id=f"{self.run_id}:{trial_id}:finalize",
            kind="finalize",
            run_id=self.run_id,
            trial_id=trial_id,
            path=payload["summary_path"],
            payload=payload,
        )
        if error:
            state["io_errors"].append(error)
            return False
        self._finalize_enqueued.add(trial_id)
        self._written_trials.add(trial_id)
        return True

    def shutdown(self, timeout_sec=2.0):
        deadline = time.monotonic() + max(0.0, timeout_sec)
        while self.trial_ids() and time.monotonic() < deadline:
            for trial_id in self.trial_ids():
                self.finalize_trial(trial_id)
            if self.trial_ids():
                time.sleep(0.01)

        for trial_id in self.trial_ids():
            self.artifacts_resolved(trial_id, force_timeout=True)
            self.finalize_trial(trial_id)

        missing_finalize = list(self.trial_ids())
        for trial_id in missing_finalize:
            self._trials[trial_id]["io_errors"].append(
                f"ARTIFACT_FLUSH_TIMEOUT: {self.run_id}:{trial_id}:finalize")

        remaining = max(0.0, deadline - time.monotonic())
        unresolved = self._writer.shutdown(timeout_sec=remaining)
        unresolved.extend({
            "job_id": f"{self.run_id}:{trial_id}:finalize",
            "kind": "finalize",
            "run_id": self.run_id,
            "trial_id": trial_id,
            "path": str(
                self.run_dir / "trials" / trial_id / "trial_summary.json"),
        } for trial_id in missing_finalize)
        self._collect_writer_errors()
        return unresolved


class MetricEvaluator(Node):
    def __init__(
            self, scenario, ttl_mode, collision_observed=None,
            results_root=None):
        super().__init__('metric_evaluator_q2')
        self.scenario = scenario
        self.ttl_mode = ttl_mode.upper()  # "ON" or "OFF"

        self.sub_command = self.create_subscription(String, '/vla/command', self.command_callback, 10)
        self.sub_status = self.create_subscription(String, '/vla/execution_status', self.status_callback, 10)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.tf_timer = self.create_timer(0.05, self.record_tf)  # 20Hz

        self.is_recording = False
        self.is_carrying = False
        self.episode_count = 0

        self.current_trajectory = []
        self.occlusion_trajectory = []
        self.carry_start_time = None

        self.obstacle_pos = None
        self.obstacle_name = "Unknown"
        self.plan_failure_count = 0
        self.collision_observed = collision_observed
        self.results_root = (
            Path(results_root).expanduser().resolve()
            if results_root else Path(__file__).resolve().parent)
        self.results_root.mkdir(parents=True, exist_ok=True)

        self.init_csv()
        self.get_logger().info(
            f"📊 [Q2S1 Metric Evaluator] TTL_Mode={self.ttl_mode} 모드로 측정 노드 시작!")

    def init_csv(self):
        self.csv_filename = str(self.results_root / "q2s1_ttl_metrics.csv")
        if not os.path.exists(self.csv_filename):
            with open(self.csv_filename, mode='w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    "Episode", "TTL_Mode", "Obstacle_Type",
                    "Min_Distance_m", "Min_Distance_During_Occlusion_m",
                    "Collision", "Success", "Path_Length_m", "Plan_Failure_Count"
                ])

    def command_callback(self, msg):
        try:
            data = json.loads(msg.data)
            if data.get("task_type") in ["PICK_AND_PLACE", "PICK"]:
                self.get_logger().info(f"▶️ [Episode {self.episode_count + 1}] 명령 수신!")
                self.is_recording = True
                self.is_carrying = False

                self.current_trajectory = []
                self.occlusion_trajectory = []
                self.carry_start_time = None
                self.plan_failure_count = 0

                obstacles = data.get("obstacles", [])
                self.obstacle_pos = None
                best_dist_to_center = 999.0
                target_x, target_y = 0.45, 0.05

                for obs in obstacles:
                    bbox = obs.get("bbox_3d", [0, 0, 0])
                    dist = math.hypot(bbox[0] - target_x, bbox[1] - target_y)
                    if dist < best_dist_to_center:
                        best_dist_to_center = dist
                        self.obstacle_pos = (bbox[0], bbox[1], bbox[2])
                        raw_tag = obs.get("tag", "Unknown").lower()
                        if "spam" in raw_tag or "meat" in raw_tag or "can" in raw_tag:
                            self.obstacle_name = f"SPAM_Low [{raw_tag}]"
                        elif "mug" in raw_tag or "cup" in raw_tag or "ceramic" in raw_tag:
                            self.obstacle_name = f"MUG_High [{raw_tag}]"
                        else:
                            self.obstacle_name = f"Detected [{raw_tag}]"

                if self.obstacle_pos:
                    self.get_logger().info(f"🎯 중앙 장애물 포착: {self.obstacle_name} @ {self.obstacle_pos}")

        except Exception as e:
            self.get_logger().error(f"Command 파싱 에러: {e}")

    def status_callback(self, msg):
        if not self.is_recording:
            return
        try:
            data = json.loads(msg.data)
            status = data.get("status", "")

            if status == "CARRY_START":
                self.is_carrying = True
                self.carry_start_time = time.time()
                self.get_logger().info("📦 [C++] 파지 신호 수신! (occlusion 구간 측정 시작)")

            elif status == "CARRY_END":
                self.is_carrying = False
                self.get_logger().info("🎯 [C++] 하강 신호 수신!")

            elif status == "ABORTED":
                reason = data.get("reason", "")
                if reason in ("PLAN_FAILED", "CARTESIAN_FAILED", "CONTROL_FAILED", "START_TOLERANCE", "EXECUTION_FAILED"):
                    self.plan_failure_count += 1

            if status in ["SUCCESS", "ABORTED"]:
                self.is_recording = False
                self.is_carrying = False
                self.episode_count += 1
                is_success = (status == "SUCCESS")
                self.get_logger().info(f"⏹️ [Episode {self.episode_count}] 태스크 종료. (상태: {status})")
                self.evaluate_metrics(is_success)

        except Exception:
            pass

    def record_tf(self):
        if not self.is_recording:
            return
        try:
            t = self.tf_buffer.lookup_transform('panda_link0', 'panda_link8', rclpy.time.Time())
            x, y, z = t.transform.translation.x, t.transform.translation.y, t.transform.translation.z
            pt = (x, y, z)
            self.current_trajectory.append(pt)

            if self.is_carrying and self.carry_start_time is not None:
                if (time.time() - self.carry_start_time) <= OCCLUSION_DURATION_S:
                    self.occlusion_trajectory.append(pt)

        except Exception:
            pass

    def evaluate_metrics(self, is_success):
        if len(self.current_trajectory) == 0:
            return

        min_dist = 999.0
        min_dist_occlusion = 999.0
        path_length = 0.0

        if self.obstacle_pos:
            obs_x, obs_y, obs_z = self.obstacle_pos

            for pt in self.current_trajectory:
                dist = math.sqrt((pt[0] - obs_x) ** 2 + (pt[1] - obs_y) ** 2 + (pt[2] - obs_z) ** 2)
                min_dist = min(min_dist, dist)

            if len(self.occlusion_trajectory) > 0:
                for pt in self.occlusion_trajectory:
                    dist = math.sqrt((pt[0] - obs_x) ** 2 + (pt[1] - obs_y) ** 2 + (pt[2] - obs_z) ** 2)
                    min_dist_occlusion = min(min_dist_occlusion, dist)
            else:
                self.get_logger().warn("⚠️ Occlusion 구간 데이터가 충분하지 않습니다")

        if len(self.current_trajectory) > 1:
            trajectory_points = np.array(self.current_trajectory)
            path_length = np.sum(np.linalg.norm(np.diff(trajectory_points, axis=0), axis=1))

        collision = self.collision_observed
        if collision is None:
            collision = parse_manual_collision_observation(input(
                "Q2S1 collision observed manually? [true/false]: "))

        self.get_logger().info(
            f"📉 [Q2S1 결과] 대상: {self.obstacle_name} | "
            f"전체 Min_Dist: {min_dist:.3f}m | Occlusion 구간 Min_Dist: {min_dist_occlusion:.3f}m | "
            f"Collision: {collision} | Plan_Failures: {self.plan_failure_count}")

        with open(self.csv_filename, mode='a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                self.episode_count, self.ttl_mode, self.obstacle_name,
                round(min_dist, 3), round(min_dist_occlusion, 3),
                collision, is_success, round(path_length, 3), self.plan_failure_count
            ])


class PolicyTTLEvaluator(Node):
    def __init__(self, policy_ttl, results_root=None):
        super().__init__('policy_ttl_evaluator_q2s2')
        self.policy_ttl = policy_ttl
        self.episode_count = 0
        self.is_recording = False
        self.is_carrying = False

        self._replan_count = 0
        self._keep_upright_at_replan = None
        self._ttl_remaining_at_replan = None
        self._policy_vlm_called = False
        self._carry_start_time = None
        self._obstacle_stop_time = None
        self._task_start_time = None
        self._keep_upright_sent = False
        self._policy_ttl_sent = 0

        self._trajectory = []
        self.results_root = (
            Path(results_root).expanduser().resolve()
            if results_root else Path(__file__).resolve().parent)
        self.results_root.mkdir(parents=True, exist_ok=True)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.tf_timer = self.create_timer(0.05, self.record_tf)  # 20Hz

        self.sub_status = self.create_subscription(
            String, '/vla/execution_status', self.status_callback, 10)
        self.sub_command = self.create_subscription(
            String, '/vla/command', self.command_callback, 10)
        self.sub_vlm = self.create_subscription(
            String, '/vla/vlm_events', self.vlm_event_callback, 10)

        self.init_csv()
        if os.path.exists(self.csv_filename):
            try:
                import pandas as pd
                df = pd.read_csv(self.csv_filename)
                if len(df) > 0:
                    self.episode_count = int(df["Episode"].max())
            except:
                pass
        self.get_logger().info(
            f"📊 [Q2S2 Metric Evaluator] Policy_TTL={self.policy_ttl}초 모드 시작!")

    def init_csv(self):
        self.csv_filename = str(
            self.results_root / "q2s2_policy_ttl_metrics.csv")
        if not os.path.exists(self.csv_filename):
            with open(self.csv_filename, mode='w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    "Episode", "Policy_TTL_sec",
                    "Keep_Upright_At_Replan",
                    "TTL_Remaining_At_Replan_sec",
                    "Policy_VLM_Called",
                    "Replan_Count",
                    "Replan_VLM_Latency_sec",
                    "Obstacle_To_Stop_ms",
                    "Total_Duration_sec",
                    "Path_Length_m",
                    "Approach_Duration_sec",
                    "Carry_Duration_sec",
                    "Retreat_Duration_sec",
                    "Carry_Max_Angle_deg",
                    "Carry_Mean_Velocity_m_s",
                    "Success"
                ])

    def command_callback(self, msg):
        try:
            data = json.loads(msg.data)
            if data.get("task_type") in ["PICK_AND_PLACE", "PICK"]:
                self.is_recording = True
                self._replan_count = 0
                self._keep_upright_at_replan = None
                self._ttl_remaining_at_replan = None
                self._policy_vlm_called = False
                self._carry_start_time = None
                self._obstacle_stop_time = None
                self._task_start_time = time.time()
                self._trajectory = []
                self._carry_trajectory = []
                self._upright_log = [] 
                self._upright_ref_roll = None
                self._upright_ref_pitch = None
                self._stage_times = {}  # ← 추가

                target = data.get("target", {})
                kin = target.get("kinematics", {})
                self._keep_upright_sent = kin.get("keep_upright", False)
                self._policy_ttl_sent = data.get("policy_ttl", 0)

                self.get_logger().info(
                    f"▶️ [Episode {self.episode_count+1}] "
                    f"keep_upright={self._keep_upright_sent} "
                    f"policy_ttl={self._policy_ttl_sent}s")

        except Exception as e:
            self.get_logger().error(f"Command 파싱 에러: {e}")

    def record_tf(self):
        if not self.is_recording:
            return
        try:
            t = self.tf_buffer.lookup_transform('panda_link0', 'panda_link8', rclpy.time.Time())
            x, y, z = t.transform.translation.x, t.transform.translation.y, t.transform.translation.z
            ts = time.time()
            self._trajectory.append((x, y, z))
            if self.is_carrying:
                self._carry_trajectory.append((x, y, z, ts))
        except Exception:
            pass

    def status_callback(self, msg):
        if not self.is_recording:
            return
        try:
            data = json.loads(msg.data)
            status = data.get("status", "")

            if status == "CARRY_START":
                if self._carry_start_time is None:  # ← 추가
                    self._carry_start_time = time.time()
                self.is_carrying = True
                self.get_logger().info("📦 CARRY_START 수신")
                if hasattr(self, '_replan_vlm_start') and self._replan_vlm_start:
                    self._replan_vlm_latency = time.time() - self._replan_vlm_start
                    self._replan_vlm_start = None
                    self.get_logger().info(f"🔄 [Replan VLM] latency={self._replan_vlm_latency:.2f}s")
            elif status == "CARRY_END":
                self.is_carrying = False
            elif status == "ABORTED":
                reason = data.get("reason", "")
                if reason == "OBSTACLE_BLOCKED":
                    self._replan_count += 1
                    if self._obstacle_stop_time is None:
                        self._obstacle_stop_time = time.time()
                        self.get_logger().info(
                            f"🛑 [CARRY_RETRY] diff from carry_start={self._obstacle_stop_time - self._carry_start_time:.3f}s, "
                            f"from CARRY_MOVE_START={self._obstacle_stop_time - self._stage_times.get('CARRY_MOVE_START', self._carry_start_time):.3f}s")
                    self._keep_upright_at_replan = self._keep_upright_sent
                    self._ttl_remaining_at_replan = self._policy_ttl_sent
                    self.get_logger().info(
                        f"⚠️ [Replan #{self._replan_count}] "
                        f"keep_upright={self._keep_upright_at_replan} "
                        f"TTL_remaining={self._ttl_remaining_at_replan}s")
            elif status == "POLICY_VLM_CALLED":
                self._policy_vlm_called = True
            elif status == "CARRY_RETRY":
                self._replan_count += 1
                if self._obstacle_stop_time is None:
                    self._obstacle_stop_time = time.time()
                    self.get_logger().info(
                        f"🛑 [CARRY_RETRY] diff from carry_start={self._obstacle_stop_time - self._carry_start_time:.3f}s, "
                        f"from CARRY_MOVE_START={self._obstacle_stop_time - self._stage_times.get('CARRY_MOVE_START', self._carry_start_time):.3f}s")
                self._replan_vlm_start = time.time() 
                self._keep_upright_at_replan = self._keep_upright_sent
                self._ttl_remaining_at_replan = data.get("ttl_remaining", self._policy_ttl_sent)
                self.get_logger().info(
                    f"⚠️ [Replan #{self._replan_count}] "
                    f"keep_upright={self._keep_upright_at_replan} "
                    f"TTL_remaining={self._ttl_remaining_at_replan}s")
            elif status == "UPRIGHT_LOG":
                if not self._upright_log:  # 첫 포인트가 기준
                    self._upright_ref_roll = data.get("roll_deg", 0)
                    self._upright_ref_pitch = data.get("pitch_deg", 0)
                self._upright_log.append({
                    "t":       data.get("timestamp"),
                    "roll":  wrap_angle((data.get("roll_deg") or 0.0) - self._upright_ref_roll),
                    "pitch": wrap_angle((data.get("pitch_deg") or 0.0) - self._upright_ref_pitch),
                    "eef_x":   data.get("eef_x"),   # ← 추가
                    "eef_y":   data.get("eef_y"),   # ← 추가
                    "eef_z":   data.get("eef_z"),   # ← 추가
                    "episode": self.episode_count + 1
                })
            elif status in ["APPROACH_START", "PRE_CARRY", "CARRY_MOVE_START"]:
                if status not in self._stage_times:
                    self._stage_times[status] = time.time()
            elif status in ["CARRY_END", "RETREAT_START", "HOME_START"]:
                self._stage_times[status] = time.time()         


            if status in ["SUCCESS", "ABORTED"] and self._replan_count == 0:
                pass

            if status == "SUCCESS" or (status == "ABORTED" and self._replan_count >= 3):
                self.get_logger().info(f"stage_times keys: {list(self._stage_times.keys())}")
                self.is_carrying = False
                self.is_recording = False
                self.episode_count += 1
                is_success = (status == "SUCCESS")
                total_duration = time.time() - self._task_start_time if self._task_start_time else None

                obstacle_to_stop_ms = None
                if self._carry_start_time and self._obstacle_stop_time:
                    inject_time = self._stage_times.get("CARRY_MOVE_START", self._carry_start_time) + 1.0
                    obstacle_to_stop_ms = round(
                        (self._obstacle_stop_time - inject_time) * 1000, 1)

                self.get_logger().info(
                    f"⏹️ [Episode {self.episode_count}] {status} | "
                    f"keep_upright_at_replan={self._keep_upright_at_replan} | "
                    f"TTL_remaining={self._ttl_remaining_at_replan}s | "
                    f"replan={self._replan_count}회 | "
                    f"obstacle_to_stop={obstacle_to_stop_ms}ms | "
                    f"total={total_duration:.1f}s")

                with open(self.csv_filename, mode='a', newline='') as f:
                    writer = csv.writer(f)
                    path_length = 0.0
                    if len(self._trajectory) > 1:
                        pts = np.array(self._trajectory)
                        path_length = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
                    
                    def _dur(start, end):
                        s = self._stage_times.get(start)
                        e = self._stage_times.get(end)
                        return round(e - s, 3) if s and e else None
                    
                    approach_dur = _dur("APPROACH_START", "PRE_CARRY")
                    carry_dur    = _dur("CARRY_MOVE_START", "CARRY_END")
                    retreat_dur  = _dur("RETREAT_START", "HOME_START")
                    
                    carry_max_angle = None
                    if self._upright_log:
                        from scipy.spatial.transform import Rotation as R_
                        import numpy as np_
                        ref_roll  = self._upright_log[0]["roll"] + self._upright_ref_roll
                        ref_pitch = self._upright_log[0]["pitch"] + self._upright_ref_pitch
                        ref_z = R_.from_euler('xyz', [ref_roll, ref_pitch, 0], degrees=True).apply([0,0,1])
                        max_a = 0.0
                        for entry in self._upright_log:
                            roll_abs  = entry["roll"]  + self._upright_ref_roll
                            pitch_abs = entry["pitch"] + self._upright_ref_pitch
                            cur_z = R_.from_euler('xyz', [roll_abs, pitch_abs, 0], degrees=True).apply([0,0,1])
                            angle = float(np_.degrees(np_.arccos(np_.clip(np_.dot(ref_z, cur_z), -1, 1))))
                            max_a = max(max_a, angle)
                        carry_max_angle = round(max_a, 3)

                    carry_mean_vel = None
                    if len(self._carry_trajectory) > 1:
                        pts = np.array([p[:3] for p in self._carry_trajectory])
                        ts  = np.array([p[3]  for p in self._carry_trajectory])
                        dists = np.linalg.norm(np.diff(pts, axis=0), axis=1)
                        dts   = np.diff(ts)
                        dts[dts == 0] = 1e-6
                        vels = dists / dts
                        carry_mean_vel = round(float(np.mean(vels)), 4)

                    writer.writerow([
                        self.episode_count,
                        self.policy_ttl,
                        self._keep_upright_at_replan,
                        self._ttl_remaining_at_replan,
                        self._policy_vlm_called,
                        self._replan_count,
                        getattr(self, '_replan_vlm_latency', None),
                        obstacle_to_stop_ms,
                        round(total_duration, 3) if total_duration else None,
                        round(path_length, 3),
                        approach_dur,    
                        carry_dur,     
                        retreat_dur,   
                        carry_max_angle,
                        carry_mean_vel,
                        is_success
                    ])
                    if self._upright_log:
                        log_path = str(
                            self.results_root /
                            f"upright_log_ttl{self.policy_ttl}.csv")
                        file_exists = os.path.exists(log_path)
                        with open(log_path, 'a', newline='') as lf:
                            lw = csv.DictWriter(lf, fieldnames=["episode", "t", "roll", "pitch", "eef_x", "eef_y", "eef_z"])
                            if not file_exists:
                                lw.writeheader()
                            lw.writerows(self._upright_log)
                    self._upright_log = []

        except Exception as e:
            self.get_logger().error(f"Status 파싱 에러: {e}")

    def vlm_event_callback(self, msg):
        try:
            data = json.loads(msg.data)
            if data.get("status") == "POLICY_VLM_CALLED":
                self._policy_vlm_called = True
        except Exception as e:
            self.get_logger().error(f"VLM event parse: {e}")


class Q2S2bEvaluator(Node):
    def __init__(self, results_root=None):
        super().__init__('policy_transition_evaluator_q2s2b')
        self.recorder = Q2S2bEventRecorder(results_root=results_root)
        self._active_trial_id = None
        self._measurements = {}
        self._pending_finalize = {}

        self.sub_event = self.create_subscription(
            String, '/vla/experiment_event', self.event_callback, 10)
        self.sub_status = self.create_subscription(
            String, '/vla/execution_status', self.status_callback, 10)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.tf_timer = self.create_timer(
            1.0 / Q2S2B_TF_SAMPLE_HZ, self.record_tf)
        self.finalize_timer = self.create_timer(0.2, self.finalize_ready_trials)
        self.get_logger().info(
            f"📊 [Q2S2b] structured event recorder ready "
            f"(schema_version={Q2S2B_SCHEMA_VERSION})")

    @staticmethod
    def _new_measurement():
        return {
            "trajectory": [],
            "carry_trajectory": [],
            "upright_samples": [],
            "is_carrying": False,
            "recording": True,
            "stage_times": {},
            "retry_armed": False,
            "retry_sampling_active": False,
            "retry_execution_started": False,
            "retry_execution_ended": False,
            "retry_start_monotonic_ns": None,
            "retry_end_monotonic_ns": None,
            "retry_samples": [],
            "retry_tf_lookup_failure_count": 0,
            "retry_tf_invalid_sample_count": 0,
            "retry_tf_last_error": None,
            "retry_metrics_at_end": None,
        }

    def event_callback(self, msg):
        try:
            event = json.loads(msg.data)
            accepted = self.recorder.process_event(event)
            if not accepted:
                return
            trial_id = event.get("trial_id")
            event_type = event.get("event_type")
            if event_type == "TRIAL_START":
                self._active_trial_id = trial_id
                self._measurements[trial_id] = self._new_measurement()
            elif event_type == "CARRY_ONLY_PUBLISHED":
                measurement = self._measurements.get(trial_id)
                if (measurement is not None and
                        not measurement["retry_execution_started"]):
                    measurement["retry_armed"] = True
            elif event_type == "TRIAL_END":
                measurement = self._measurements.get(trial_id)
                if measurement is not None:
                    measurement["recording"] = False
                    measurement["retry_sampling_active"] = False
                self._pending_finalize[trial_id] = time.monotonic() + 0.4
        except Exception as exc:
            self.get_logger().error(f"[Q2S2b] experiment event parse failed: {exc}")

    def status_callback(self, msg):
        trial_id = self._active_trial_id
        measurement = self._measurements.get(trial_id)
        if measurement is None:
            return
        try:
            data = json.loads(msg.data)
            status = data.get("status", "")
            now = time.monotonic()
            if status == "CARRY_START":
                measurement["is_carrying"] = True
                if (measurement["retry_armed"] and
                        not measurement["retry_execution_started"]):
                    now_ns = time.monotonic_ns()
                    measurement["retry_armed"] = False
                    measurement["retry_sampling_active"] = True
                    measurement["retry_execution_started"] = True
                    measurement["retry_start_monotonic_ns"] = now_ns
                    measurement["retry_end_monotonic_ns"] = None
                    measurement["retry_samples"].clear()
                    measurement["retry_tf_lookup_failure_count"] = 0
                    measurement["retry_tf_invalid_sample_count"] = 0
                    measurement["retry_tf_last_error"] = None
                    measurement["retry_metrics_at_end"] = None
                    self.get_logger().info(
                        f"[Q2S2b] retry TF sampling started trial={trial_id} "
                        f"frames={Q2S2B_BASE_FRAME}->{Q2S2B_TOOL_FRAME}")
            elif status == "CARRY_END":
                measurement["is_carrying"] = False
                measurement["stage_times"]["CARRY_END"] = now
                if (measurement["retry_sampling_active"] and
                        measurement["retry_execution_started"] and
                        not measurement["retry_execution_ended"]):
                    measurement["retry_execution_ended"] = True
                    measurement["retry_end_monotonic_ns"] = time.monotonic_ns()
                    measurement["retry_sampling_active"] = False
                    measurement["retry_metrics_at_end"] = {
                        key: value for key, value in
                        self._calculate_metrics(measurement).items()
                        if key.startswith("retry_")
                    }
                    self.get_logger().info(
                        f"[Q2S2b] retry TF sampling ended trial={trial_id} "
                        f"samples={len(measurement['retry_samples'])} "
                        f"lookup_failures="
                        f"{measurement['retry_tf_lookup_failure_count']}")
            elif status == "UPRIGHT_LOG":
                measurement["upright_samples"].append((
                    data.get("roll_deg", 0.0) or 0.0,
                    data.get("pitch_deg", 0.0) or 0.0,
                ))
            elif status in ("APPROACH_START", "PRE_CARRY", "CARRY_MOVE_START"):
                measurement["stage_times"].setdefault(status, now)
            elif status in ("RETREAT_START", "HOME_START"):
                measurement["stage_times"][status] = now
        except Exception as exc:
            self.get_logger().error(f"[Q2S2b] status parse failed: {exc}")

    def record_tf(self):
        trial_id = self._active_trial_id
        measurement = self._measurements.get(trial_id)
        if measurement is None or not measurement["recording"]:
            return
        try:
            transform = self.tf_buffer.lookup_transform(
                Q2S2B_BASE_FRAME, Q2S2B_TOOL_FRAME, rclpy.time.Time())
            point = (
                transform.transform.translation.x,
                transform.transform.translation.y,
                transform.transform.translation.z,
            )
            measurement["trajectory"].append(point)
            if measurement["is_carrying"]:
                measurement["carry_trajectory"].append((*point, time.time()))
            if measurement["retry_sampling_active"]:
                translation = transform.transform.translation
                rotation = transform.transform.rotation
                values = (
                    translation.x, translation.y, translation.z,
                    rotation.x, rotation.y, rotation.z, rotation.w,
                )
                values_are_valid = all(
                        isinstance(value, (int, float)) and
                        not isinstance(value, bool) and
                        math.isfinite(float(value)) for value in values)
                quaternion_norm = (
                    math.sqrt(sum(
                        float(value) * float(value) for value in values[3:]))
                    if values_are_valid else 0.0)
                if (not values_are_valid or
                        quaternion_norm <= 1e-12):
                    measurement["retry_tf_invalid_sample_count"] += 1
                    invalid_count = measurement[
                        "retry_tf_invalid_sample_count"]
                    if invalid_count == 1 or invalid_count % 20 == 0:
                        self.get_logger().warning(
                            f"[Q2S2b] invalid retry TF sample "
                            f"trial={trial_id} count={invalid_count}")
                    return

                stamp = getattr(getattr(transform, "header", None), "stamp", None)
                stamp_sec = getattr(stamp, "sec", None)
                stamp_nanosec = getattr(stamp, "nanosec", None)
                tf_stamp_ns = (
                    int(stamp_sec) * 1_000_000_000 + int(stamp_nanosec)
                    if stamp_sec is not None and stamp_nanosec is not None
                    else None)
                measurement["retry_samples"].append({
                    "monotonic_time_ns": time.monotonic_ns(),
                    "tf_stamp_ns": tf_stamp_ns,
                    "eef_x": float(translation.x),
                    "eef_y": float(translation.y),
                    "eef_z": float(translation.z),
                    "quaternion_x": float(rotation.x),
                    "quaternion_y": float(rotation.y),
                    "quaternion_z": float(rotation.z),
                    "quaternion_w": float(rotation.w),
                })
        except Exception as exc:
            if measurement["retry_sampling_active"]:
                measurement["retry_tf_lookup_failure_count"] += 1
                failure_count = measurement[
                    "retry_tf_lookup_failure_count"]
                measurement["retry_tf_last_error"] = (
                    f"{type(exc).__name__}: {exc}")
                if failure_count == 1 or failure_count % 20 == 0:
                    self.get_logger().warning(
                        f"[Q2S2b] retry TF lookup failed trial={trial_id} "
                        f"frames={Q2S2B_BASE_FRAME}->{Q2S2B_TOOL_FRAME} "
                        f"count={failure_count}: "
                        f"{measurement['retry_tf_last_error']}")

    @staticmethod
    def _calculate_metrics(measurement):
        trajectory = measurement["trajectory"]
        carry_trajectory = measurement["carry_trajectory"]
        samples = measurement["upright_samples"]
        stage_times = measurement["stage_times"]

        path_length = 0.0
        if len(trajectory) > 1:
            points = np.array(trajectory)
            path_length = float(np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1)))

        carry_mean_velocity = None
        if len(carry_trajectory) > 1:
            points = np.array([point[:3] for point in carry_trajectory])
            timestamps = np.array([point[3] for point in carry_trajectory])
            distances = np.linalg.norm(np.diff(points, axis=0), axis=1)
            deltas = np.diff(timestamps)
            deltas[deltas == 0] = 1e-6
            carry_mean_velocity = round(float(np.mean(distances / deltas)), 4)

        carry_max_angle = None
        if samples:
            from scipy.spatial.transform import Rotation as Rotation_
            reference = Rotation_.from_euler(
                'xyz', [samples[0][0], samples[0][1], 0], degrees=True
            ).apply([0, 0, 1])
            max_angle = 0.0
            for roll, pitch in samples:
                current = Rotation_.from_euler(
                    'xyz', [roll, pitch, 0], degrees=True
                ).apply([0, 0, 1])
                angle = float(np.degrees(np.arccos(
                    np.clip(np.dot(reference, current), -1, 1))))
                max_angle = max(max_angle, angle)
            carry_max_angle = round(max_angle, 3)

        carry_start = stage_times.get("CARRY_MOVE_START")
        carry_end = stage_times.get("CARRY_END")
        carry_duration = (
            round(carry_end - carry_start, 3)
            if carry_start is not None and carry_end is not None else None)

        retry_samples = measurement["retry_samples"]
        retry_sample_count = len(retry_samples)
        retry_max_angle = None
        retry_mean_angle = None
        retry_violation_ratio = None
        if retry_samples:
            from scipy.spatial.transform import Rotation as Rotation_
            reference_sample = retry_samples[0]
            reference = Rotation_.from_quat([
                reference_sample["quaternion_x"],
                reference_sample["quaternion_y"],
                reference_sample["quaternion_z"],
                reference_sample["quaternion_w"],
            ]).apply([0, 0, 1])
            retry_angles = []
            for sample in retry_samples:
                current = Rotation_.from_quat([
                    sample["quaternion_x"], sample["quaternion_y"],
                    sample["quaternion_z"], sample["quaternion_w"],
                ]).apply([0, 0, 1])
                retry_angles.append(float(np.degrees(np.arccos(
                    np.clip(np.dot(reference, current), -1, 1)))))
            retry_max_angle = round(max(retry_angles), 3)
            retry_mean_angle = round(float(np.mean(retry_angles)), 3)
            retry_violation_ratio = round(float(np.mean(
                np.array(retry_angles) >
                Q2S2B_ANGLE_VIOLATION_DEG + 1e-9)), 4)

        retry_mean_velocity = None
        retry_max_velocity = None
        retry_path_length = None
        retry_mean_interval = None
        retry_max_interval = None
        retry_nonpositive_intervals = 0
        if retry_sample_count > 1:
            retry_points = np.array([
                [sample["eef_x"], sample["eef_y"], sample["eef_z"]]
                for sample in retry_samples
            ])
            retry_timestamps_ns = np.array([
                sample["monotonic_time_ns"] for sample in retry_samples
            ], dtype=np.int64)
            retry_distances = np.linalg.norm(
                np.diff(retry_points, axis=0), axis=1)
            retry_deltas_ns = np.diff(retry_timestamps_ns)
            valid_intervals = retry_deltas_ns > 0
            retry_nonpositive_intervals = int(np.sum(~valid_intervals))
            if np.any(valid_intervals):
                retry_deltas_sec = (
                    retry_deltas_ns[valid_intervals].astype(float) / 1e9)
                valid_distances = retry_distances[valid_intervals]
                retry_path_length = round(
                    float(np.sum(valid_distances)), 3)
                retry_velocities = (
                    valid_distances / retry_deltas_sec)
                retry_mean_velocity = round(
                    float(np.sum(valid_distances) /
                          np.sum(retry_deltas_sec)), 4)
                retry_max_velocity = round(
                    float(np.max(retry_velocities)), 4)
                retry_mean_interval = round(
                    float(np.mean(retry_deltas_sec)), 6)
                retry_max_interval = round(
                    float(np.max(retry_deltas_sec)), 6)

        retry_start_ns = measurement["retry_start_monotonic_ns"]
        retry_end_ns = measurement["retry_end_monotonic_ns"]
        retry_duration = (
            round((retry_end_ns - retry_start_ns) / 1e9, 3)
            if retry_start_ns is not None and retry_end_ns is not None else None)
        retry_first_sample_delay = (
            round((retry_samples[0]["monotonic_time_ns"] - retry_start_ns) /
                  1e9, 6)
            if retry_samples and retry_start_ns is not None else None)
        retry_coverage_ratio = (
            round(retry_sample_count / max(
                1, round(retry_duration * Q2S2B_TF_SAMPLE_HZ)), 4)
            if retry_duration is not None else None)
        return {
            "carry_max_angle_deg": carry_max_angle,
            "carry_mean_velocity_m_s": carry_mean_velocity,
            "path_length_m": round(path_length, 3),
            "carry_duration_sec": carry_duration,
            "retry_execution_started": (
                measurement["retry_execution_started"]),
            "retry_execution_ended": measurement["retry_execution_ended"],
            "retry_carry_max_angle_deg": retry_max_angle,
            "retry_carry_mean_angle_deg": retry_mean_angle,
            "retry_carry_angle_violation_ratio": retry_violation_ratio,
            "retry_carry_mean_velocity_m_s": retry_mean_velocity,
            "retry_carry_max_velocity_m_s": retry_max_velocity,
            "retry_carry_path_length_m": retry_path_length,
            "retry_carry_duration_sec": retry_duration,
            "retry_sample_count": retry_sample_count,
            "retry_tf_lookup_failure_count": measurement[
                "retry_tf_lookup_failure_count"],
            "retry_tf_first_sample_delay_sec": retry_first_sample_delay,
            "retry_tf_mean_interval_sec": retry_mean_interval,
            "retry_tf_max_interval_sec": retry_max_interval,
            "retry_tf_coverage_ratio": retry_coverage_ratio,
            "retry_tf_nonpositive_interval_count": (
                retry_nonpositive_intervals),
            "retry_tf_invalid_sample_count": measurement[
                "retry_tf_invalid_sample_count"],
            "retry_tf_last_error": measurement["retry_tf_last_error"],
        }

    def _finalize_trial(self, trial_id):
        measurement = self._measurements.get(trial_id, self._new_measurement())
        metrics = self._calculate_metrics(measurement)
        if measurement["retry_metrics_at_end"] is not None:
            metrics.update(measurement["retry_metrics_at_end"])
        self.recorder.update_metrics(trial_id, metrics)
        if not self.recorder.artifacts_resolved(trial_id):
            self._pending_finalize[trial_id] = time.monotonic() + 0.2
            return
        if self.recorder.finalize_trial(trial_id):
            self.get_logger().info(
                f"[Q2S2b] trial finalize queued: {trial_id}")
        else:
            self._pending_finalize[trial_id] = time.monotonic() + 0.2
            return
        self._pending_finalize.pop(trial_id, None)
        if self._active_trial_id == trial_id:
            self._active_trial_id = None
        self._measurements.pop(trial_id, None)

    def finalize_ready_trials(self):
        now = time.monotonic()
        for trial_id, deadline in list(self._pending_finalize.items()):
            if now >= deadline:
                self._finalize_trial(trial_id)

    def flush(self):
        for trial_id in self.recorder.trial_ids():
            self._finalize_trial(trial_id)
        unresolved = self.recorder.shutdown(timeout_sec=2.0)
        if unresolved:
            self.get_logger().error(
                f"[Q2S2b] shutdown left {len(unresolved)} artifact job(s) unresolved")

def main():
    parser = argparse.ArgumentParser(description="MoveIt2 Semantic Contract Q2 Metric Evaluator")
    parser.add_argument("--scenario", type=str, required=True,
                         choices=["Q2S1", "Q2S2", "Q2S2b"],
                         help="Q2S1: 물체 TTL / Q2S2: Policy TTL / Q2S2b: 정책 상태 전이")
    parser.add_argument("--ttl", type=str, choices=["ON", "OFF"],
                         help="[Q2S1 전용] TTL on/off (launch ttl_disabled 파라미터와 일치)")
    parser.add_argument("--policy_ttl", type=int, choices=[0, 30, 60, 90, 40],
                         help="[Q2S2 전용] Policy TTL 값 (0=baseline, 90=ours)")
    parser.add_argument(
        "--collision-observed",
        type=parse_manual_collision_observation,
        help=("[Q2S1 전용] 수기로 관찰한 gripper-object collision "
              "(true/false); 생략하면 episode 종료 시 입력"))
    parser.add_argument(
        "--results-root",
        default=os.getenv("Q2_RESULTS_ROOT"),
        help=("Q2 output root; Q2S1/Q2S2 default to the script directory, "
              "Q2S2b defaults to /tmp/moveit2_semantic_contract_q2s2b_results"))
    args = parser.parse_args()

    if args.scenario == "Q2S1" and args.ttl is None:
        parser.error("Q2S1은 --ttl ON 또는 --ttl OFF 가 필요합니다.")
    if args.scenario == "Q2S2" and args.policy_ttl is None:
        parser.error("Q2S2는 --policy_ttl 0 또는 --policy_ttl 90 이 필요합니다.")

    rclpy.init()

    if args.scenario == "Q2S1":
        node = MetricEvaluator(
            scenario=args.scenario,
            ttl_mode=args.ttl,
            collision_observed=args.collision_observed,
            results_root=args.results_root)
    elif args.scenario == "Q2S2":
        node = PolicyTTLEvaluator(
            policy_ttl=args.policy_ttl,
            results_root=args.results_root)
    else:
        node = Q2S2bEvaluator(results_root=args.results_root)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if isinstance(node, Q2S2bEvaluator):
            node.flush()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
