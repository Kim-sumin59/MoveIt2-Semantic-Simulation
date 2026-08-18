"""ROS-side raw recorder for the E2a experiment.

All files are written below the run-scoped E2a trial directory.  This script
does not import or invoke ``experiments_Q2.py`` and therefore cannot alter the
legacy CSV/JSON/JSONL contract.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import time

import rclpy
from rclpy.node import Node
from rosgraph_msgs.msg import Clock
from std_msgs.msg import String

from e2a_protocol import load_trial_config


class E2ARosRecorder(Node):
    def __init__(self, config_path: str) -> None:
        super().__init__("e2a_ros_recorder")
        self.config = load_trial_config(config_path)
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._terminal = threading.Event()
        self._last_clock_ns: int | None = None
        self._agent_terminal_path = (
            self.config.output_dir / "e2a_agent_terminal.json")
        self._files = {
            "adapter": self.config.output_dir / "adapter_events.jsonl",
            "status": self.config.output_dir / "execution_status.jsonl",
            "distance": self.config.output_dir / "runtime_distance_diagnostic.jsonl",
            "clock": self.config.output_dir / "clock_samples.jsonl",
        }
        self.create_subscription(String, "/vla/e2a_event", self._adapter, 100)
        self.create_subscription(
            String, "/vla/execution_status", self._status, 100)
        self.create_subscription(
            String, "/vla/robot_distance", self._distance, 100)
        self.create_subscription(Clock, "/clock", self._clock_callback, 100)
        (self.config.output_dir / "ros_recorder_ready.json").write_text(
            json.dumps({
                "schema_version": "e2a.ros_recorder_ready.v2.5",
                "run_id": self.config.run_id,
                "trial_id": self.config.trial_id,
                "monotonic_time_ns": time.monotonic_ns(),
            }, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def _clock_callback(self, message: Clock) -> None:
        self._last_clock_ns = (
            int(message.clock.sec) * 1_000_000_000 + int(message.clock.nanosec))
        self._append("clock", {
            "event": "ROS_CLOCK_SAMPLE",
            "ros_clock_ns": self._last_clock_ns,
        })

    def _append(self, stream: str, payload: dict) -> None:
        record = {
            "schema_version": f"e2a.{stream}.v2.5",
            "run_id": self.config.run_id,
            "trial_id": self.config.trial_id,
            "condition": self.config.condition,
            "wall_time_utc": datetime.now(timezone.utc).isoformat(),
            "wall_time_ns": time.time_ns(),
            "monotonic_time_ns": time.monotonic_ns(),
            "ros_clock_ns": self._last_clock_ns,
            "payload": payload,
        }
        with self._lock, self._files[stream].open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")

    @staticmethod
    def _json(message: String) -> dict:
        value = json.loads(message.data)
        return value if isinstance(value, dict) else {"raw": value}

    def _adapter(self, message: String) -> None:
        self._append("adapter", self._json(message))

    def _status(self, message: String) -> None:
        payload = self._json(message)
        self._append("status", payload)
        if payload.get("status") in {
                "SUCCESS", "ABORTED", "TIMEOUT", "CANCELED", "CANCELLED",
                "REJECTED"}:
            self._terminal.set()

    def _distance(self, message: String) -> None:
        self._append("distance", self._json(message))

    def consume_agent_terminal(self) -> bool:
        if not self._agent_terminal_path.exists():
            return False
        document = json.loads(
            self._agent_terminal_path.read_text(encoding="utf-8"))
        if (document.get("run_id") != self.config.run_id or
                document.get("trial_id") != self.config.trial_id or
                document.get("condition") != self.config.condition):
            raise RuntimeError("E2A_AGENT_TERMINAL_IDENTITY_MISMATCH")
        self._append("status", {
            "status": "ABORTED",
            "final_status": document.get("final_status"),
            "failed_step": document.get("failed_step"),
            "reason": document.get("reason"),
            "source": "E2A_AGENT_TERMINAL_HANDSHAKE",
        })
        self._terminal.set()
        return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--timeout-sec", type=float, default=180.0)
    args = parser.parse_args()
    rclpy.init()
    node = E2ARosRecorder(args.config)
    started = time.monotonic()
    try:
        while rclpy.ok() and not node._terminal.is_set():
            rclpy.spin_once(node, timeout_sec=0.1)
            if node.consume_agent_terminal():
                continue
            if time.monotonic() - started > args.timeout_sec:
                node._append("status", {
                    "status": "RECORDER_TIMEOUT",
                    "timeout_sec": args.timeout_sec,
                })
                return 2
        return 0
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
