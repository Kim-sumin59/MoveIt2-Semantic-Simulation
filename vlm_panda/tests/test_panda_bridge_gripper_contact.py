import inspect
import math
import os
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock


MODULE_PATH = Path(os.environ.get(
    "PANDA_BRIDGE_UNDER_TEST",
    Path(__file__).resolve().parents[1] / "panda_bridge.py",
))
sys.path.insert(0, str(MODULE_PATH.parent))

import panda_bridge as bridge  # noqa: E402


class GripperContactEvaluationTest(unittest.TestCase):
    def evaluate(self, **overrides):
        values = {
            "start_positions": [0.04, 0.04],
            "final_positions": [0.02, 0.02],
            "finite_difference_velocities": [0.0, 0.0],
            "recent_position_deltas": [0.0, 0.0],
            "minimum_closure_delta_m": 0.002,
            "fully_closed_position_m": 0.001,
            "minimum_finger_position_m": 0.001,
            "maximum_finger_position_m": 0.04,
            "maximum_symmetry_error_m": 0.005,
            "velocity_tolerance_m_s": 0.002,
            "position_stability_tolerance_m": 0.002,
        }
        values.update(overrides)
        return bridge._evaluate_gripper_contact_state(**values)

    def test_actual_logged_contact_case_succeeds(self):
        result = self.evaluate(final_positions=[0.0291, 0.0328])
        self.assertTrue(result["settle_candidate"])
        self.assertEqual(result["reason"], "GRIPPER_CONTACT_SETTLED")
        self.assertAlmostEqual(result["start_opening_width_m"], 0.08)
        self.assertAlmostEqual(result["final_opening_width_m"], 0.0619)
        self.assertAlmostEqual(result["closure_delta_m"], 0.0181)
        self.assertAlmostEqual(result["symmetry_error_m"], 0.0037)

    def test_low_progress_is_not_an_evaluator_input(self):
        signature = inspect.signature(
            bridge._evaluate_gripper_contact_state)
        self.assertNotIn("progress_ratio", signature.parameters)
        self.assertTrue(self.evaluate()["settle_candidate"])

    def test_no_closure_movement_fails(self):
        result = self.evaluate(final_positions=[0.03975, 0.03975])
        self.assertEqual(
            result["reason"], "GRIPPER_CONTACT_NO_CLOSURE_MOTION")

    def test_noise_only_fails(self):
        result = self.evaluate(final_positions=[0.0395, 0.0395])
        self.assertFalse(result["meaningful_closure"])

    def test_fully_closed_fails(self):
        result = self.evaluate(final_positions=[0.0001, 0.0001])
        self.assertEqual(result["reason"], "GRIPPER_CONTACT_FULLY_CLOSED")

    def test_valid_partial_close_succeeds(self):
        self.assertTrue(self.evaluate()["settle_candidate"])

    def test_asymmetry_is_diagnostic_only(self):
        result = self.evaluate(final_positions=[0.02, 0.026])
        self.assertTrue(result["settle_candidate"])
        self.assertEqual(result["reason"], "GRIPPER_CONTACT_SETTLED")
        self.assertFalse(result["symmetry_ok"])

    def test_reported_velocity_is_diagnostic_only(self):
        signature = inspect.signature(
            bridge._evaluate_gripper_contact_state)
        self.assertNotIn("reported_velocities", signature.parameters)
        self.assertTrue(self.evaluate()["settle_candidate"])

    def test_actual_movement_continues_fails(self):
        result = self.evaluate(
            finite_difference_velocities=[0.0021, 0.0])
        self.assertEqual(
            result["reason"], "GRIPPER_CONTACT_MOTION_NOT_SETTLED")

    def test_opening_instead_of_closing_fails(self):
        result = self.evaluate(
            start_positions=[0.02, 0.02],
            final_positions=[0.03, 0.03],
        )
        self.assertEqual(
            result["reason"], "GRIPPER_CONTACT_NO_CLOSURE_MOTION")

    def test_missing_start_state_fails(self):
        result = self.evaluate(start_positions=None)
        self.assertEqual(
            result["reason"], "GRIPPER_CONTACT_START_STATE_INVALID")

    def test_non_finite_start_state_fails(self):
        result = self.evaluate(start_positions=[math.nan, 0.04])
        self.assertEqual(
            result["reason"], "GRIPPER_CONTACT_START_STATE_INVALID")

    def test_non_finite_final_state_fails(self):
        result = self.evaluate(final_positions=[0.02, math.inf])
        self.assertEqual(
            result["reason"], "GRIPPER_CONTACT_ACTUAL_STATE_INVALID")

    def test_fully_closed_boundary_is_failure(self):
        result = self.evaluate(final_positions=[0.001, 0.001])
        self.assertTrue(result["fully_closed"])
        self.assertEqual(result["reason"], "GRIPPER_CONTACT_FULLY_CLOSED")

    def test_out_of_range_fails(self):
        result = self.evaluate(final_positions=[0.041, 0.039])
        self.assertEqual(
            result["reason"], "GRIPPER_CONTACT_POSITION_OUT_OF_RANGE")

    def test_recent_position_change_fails(self):
        result = self.evaluate(recent_position_deltas=[0.0021, 0.0])
        self.assertEqual(
            result["reason"], "GRIPPER_CONTACT_POSITION_NOT_STABLE")

    def test_missing_fd_samples_are_not_ready(self):
        result = self.evaluate(finite_difference_velocities=None)
        self.assertEqual(
            result["reason"], "GRIPPER_CONTACT_SETTLE_NOT_READY")

    def test_missing_position_delta_is_not_ready(self):
        result = self.evaluate(recent_position_deltas=None)
        self.assertEqual(
            result["reason"], "GRIPPER_CONTACT_SETTLE_NOT_READY")


class DwellAndModeRegressionTest(unittest.TestCase):
    def test_dwell_is_required(self):
        tracker = bridge.ConvergenceTracker(math.inf, 0.002, 0.2)
        settled, _, _ = tracker.update(1.0, [0.0], [0.02], [0.0], True)
        self.assertFalse(settled)
        settled, _, _ = tracker.update(1.19, [0.0], [0.02], [0.0], True)
        self.assertFalse(settled)

    def test_dwell_completion_succeeds(self):
        tracker = bridge.ConvergenceTracker(math.inf, 0.002, 0.2)
        tracker.update(1.0, [0.0], [0.02], [0.0], True)
        settled, _, _ = tracker.update(1.201, [0.0], [0.02], [0.0], True)
        self.assertTrue(settled)

    def test_strict_position_behavior_is_unchanged(self):
        tracker = bridge.ConvergenceTracker(0.10, 0.02, 0.0)
        settled, error, _ = tracker.update(
            1.0, [0.0], [0.101], [0.0], True)
        self.assertFalse(settled)
        self.assertAlmostEqual(error, 0.101)
        settled, _, _ = tracker.update(
            1.1, [0.0], [0.099], [0.0], True)
        self.assertTrue(settled)

    def test_arm_contact_extra_condition_is_unchanged(self):
        tracker = bridge.ConvergenceTracker(0.10, 0.02, 0.0)
        settled, _, _ = tracker.update(
            1.0, [0.0], [0.099], [0.0], False)
        self.assertFalse(settled)

    def test_gripper_open_is_not_classified_as_contact_close(self):
        self.assertFalse(bridge._is_closing_goal([0.01], [0.04]))
        self.assertTrue(bridge._is_closing_goal([0.04], [0.001]))


class SourceContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = MODULE_PATH.read_text(encoding="utf-8")

    def test_goal_start_state_is_local_and_two_finger(self):
        self.assertIn("gripper_contact_start_positions = None", self.source)
        self.assertIn("self.GRIPPER_ACTUAL_JOINT_NAMES", self.source)
        self.assertNotIn("self._gripper_contact_start_positions", self.source)

    def test_goal_finalization_cleanup_remains(self):
        self.assertIn("self._cancel_requested_at.pop(goal_key, None)", self.source)
        self.assertIn("self._completion_mode = CompletionMode.STRICT", self.source)

    def test_progress_failure_reason_removed(self):
        self.assertNotIn(
            "GRIPPER_CONTACT_INSUFFICIENT_PROGRESS", self.source)
        self.assertIn("progress_ratio_used_for_success=false", self.source)

    def test_arm_contact_progress_is_diagnostic_only(self):
        self.assertNotIn("CONTACT_INSUFFICIENT_PROGRESS", self.source)
        self.assertIn("contact_progress_used_for_success=false", self.source)

    def test_gripper_success_reason_is_explicit(self):
        self.assertIn("'GRIPPER_CONTACT_SETTLED'", self.source)

    def test_symmetry_is_diagnostic_only_in_source(self):
        self.assertNotIn("GRIPPER_CONTACT_SYMMETRY_ERROR", self.source)
        self.assertNotIn("and gripper_symmetry_ok", self.source)
        self.assertIn("symmetry_used_for_success=false", self.source)

    def test_parameter_defaults(self):
        self.assertEqual(
            bridge.IsaacMoveItBridge.DEFAULT_GRIPPER_CONTACT_MIN_CLOSURE_DELTA_M,
            0.002,
        )
        self.assertEqual(
            bridge.IsaacMoveItBridge.DEFAULT_GRIPPER_CONTACT_FULLY_CLOSED_POSITION_M,
            0.001,
        )


class SettleLoopRegressionTest(unittest.TestCase):
    class FakeLogger:
        def __init__(self):
            self.messages = []

        def info(self, message):
            self.messages.append(("info", message))

        def error(self, message):
            self.messages.append(("error", message))

        def warn(self, message):
            self.messages.append(("warn", message))

        def debug(self, message):
            self.messages.append(("debug", message))

    class FakeGoalHandle:
        is_cancel_requested = False

        def __init__(self):
            self.succeeded = False
            self.aborted = False

        def succeed(self):
            self.succeeded = True

        def abort(self):
            self.aborted = True

    class FakeClock:
        def __init__(self):
            self.now = 1.0

        def monotonic(self):
            return self.now

        def sleep(self, duration):
            self.now += duration

    class FakeBridge:
        ARM_JOINT_NAMES = bridge.IsaacMoveItBridge.ARM_JOINT_NAMES
        GRIPPER_ACTUAL_JOINT_NAMES = bridge.IsaacMoveItBridge.GRIPPER_ACTUAL_JOINT_NAMES
        SETTLING_DIAGNOSTIC_WINDOW_SEC = 1.0
        VELOCITY_SIGNAL_MISMATCH_THRESHOLD = 0.1
        _make_result = staticmethod(bridge.IsaacMoveItBridge._make_result)
        _abort_goal = bridge.IsaacMoveItBridge._abort_goal
        _joint_state_failure_message = staticmethod(
            bridge.IsaacMoveItBridge._joint_state_failure_message)

        def __init__(self, fake_clock, actual_positions=None):
            self.clock = fake_clock
            self.actual_positions = actual_positions or [0.0291, 0.0328]
            self.gripper_contact_velocity_tolerance = 0.002
            self.gripper_contact_settle_dwell_sec = 0.2
            self.gripper_contact_settle_timeout_sec = 3.0
            self.gripper_contact_min_progress_ratio = 0.30
            self.gripper_contact_min_closure_delta_m = 0.002
            self.gripper_contact_fully_closed_position_m = 0.001
            self.gripper_contact_min_finger_position = 0.001
            self.gripper_contact_max_finger_position = 0.040
            self.gripper_contact_max_symmetry_error_m = 0.005
            self.finite_difference_min_samples = 3
            self.final_position_tolerance = 0.10
            self.final_velocity_tolerance = 0.02
            self.final_settle_dwell_sec = 0.02
            self.final_settle_timeout_sec = 0.20
            self._loop_period_sec = 0.01
            self.snapshot_errors = []
            self.persistent_snapshot_error = None
            self.logger = SettleLoopRegressionTest.FakeLogger()
            self.published_commands = []
            self._residual_compensation_lock = threading.Lock()
            self._strict_settle_residual_candidate = None
            self._residual_compensation_armed = None
            self._residual_compensation_session = None

        def _set_execution_state(self, state, goal_key):
            return True

        def _publish_command(self, joint_names, positions, velocities):
            self.published_commands.append(list(positions))
            return tuple(zip(joint_names, positions))

        def _actual_snapshot(self, joint_names, require_velocity=True):
            if self.persistent_snapshot_error is not None:
                return None, self.persistent_snapshot_error
            if self.snapshot_errors:
                return None, self.snapshot_errors.pop(0)
            return {
                "positions": list(self.actual_positions),
                "velocities": (
                    [0.0] * max(0, len(self.actual_positions) - 1)
                    + [0.1005]),
                "age_sec": 0.0,
                "received_monotonic": self.clock.monotonic(),
            }, None

        def get_logger(self):
            return self.logger

    def test_transient_stale_feedback_recovers_within_settle_deadline(self):
        fake_clock = self.FakeClock()
        fake_bridge = self.FakeBridge(fake_clock, actual_positions=[0.0])
        fake_bridge.snapshot_errors = ['joint state stale age=0.251s']
        goal = self.FakeGoalHandle()
        with mock.patch.object(
                bridge.time, "monotonic", fake_clock.monotonic), mock.patch.object(
                    bridge.time, "sleep", fake_clock.sleep):
            result = bridge.IsaacMoveItBridge._wait_for_final_settle(
                fake_bridge,
                goal,
                ["panda_joint1"],
                [0.0],
                b"goal",
                bridge.CompletionMode.STRICT,
                [0.1],
            )
        self.assertTrue(goal.succeeded)
        self.assertFalse(goal.aborted)
        self.assertEqual(
            result.error_code,
            bridge.FollowJointTrajectory.Result.SUCCESSFUL,
        )
        joined = "\n".join(
            message for _, message in fake_bridge.logger.messages)
        self.assertIn("transient feedback gap", joined)

    def test_retry_feed_forward_keeps_nominal_strict_success_target(self):
        fake_clock = self.FakeClock()
        fake_bridge = self.FakeBridge(fake_clock, actual_positions=[0.25])
        goal = self.FakeGoalHandle()
        with mock.patch.object(
                bridge.time, "monotonic", fake_clock.monotonic), mock.patch.object(
                    bridge.time, "sleep", fake_clock.sleep):
            result = bridge.IsaacMoveItBridge._wait_for_final_settle(
                fake_bridge,
                goal,
                ["panda_joint5"],
                [0.25],
                b"goal",
                bridge.CompletionMode.STRICT,
                [0.10],
                command_target_positions=[0.39],
            )
        self.assertTrue(goal.succeeded)
        self.assertEqual(
            result.error_code,
            bridge.FollowJointTrajectory.Result.SUCCESSFUL,
        )
        self.assertTrue(fake_bridge.published_commands)
        self.assertTrue(all(
            command == [0.39]
            for command in fake_bridge.published_commands))

    def test_stable_strict_timeout_records_dynamic_arm_residual(self):
        fake_clock = self.FakeClock()
        fake_bridge = self.FakeBridge(
            fake_clock, actual_positions=[0.0] * 7)
        fake_bridge.final_settle_timeout_sec = 0.05
        joint_names = [f"panda_joint{index}" for index in range(1, 8)]
        target = [0.0] * 7
        target[4] = 0.14
        target[6] = -0.074
        goal = self.FakeGoalHandle()
        with mock.patch.object(
                bridge.time, "monotonic", fake_clock.monotonic), mock.patch.object(
                    bridge.time, "sleep", fake_clock.sleep):
            result = bridge.IsaacMoveItBridge._wait_for_final_settle(
                fake_bridge,
                goal,
                joint_names,
                target,
                b"goal",
                bridge.CompletionMode.STRICT,
                [0.0] * 7,
            )
        self.assertTrue(goal.aborted)
        self.assertEqual(result.error_string, "STRICT_SETTLE_TIMEOUT")
        self.assertEqual(
            fake_bridge._strict_settle_residual_candidate,
            dict(zip(joint_names, target)),
        )

    def test_persistent_stale_feedback_aborts_at_settle_deadline(self):
        fake_clock = self.FakeClock()
        fake_bridge = self.FakeBridge(fake_clock, actual_positions=[0.0])
        fake_bridge.final_settle_timeout_sec = 0.04
        fake_bridge.persistent_snapshot_error = (
            'joint state stale age=0.251s')
        goal = self.FakeGoalHandle()
        with mock.patch.object(
                bridge.time, "monotonic", fake_clock.monotonic), mock.patch.object(
                    bridge.time, "sleep", fake_clock.sleep):
            result = bridge.IsaacMoveItBridge._wait_for_final_settle(
                fake_bridge,
                goal,
                ["panda_joint1"],
                [0.0],
                b"goal",
                bridge.CompletionMode.STRICT,
                [0.1],
            )
        self.assertFalse(goal.succeeded)
        self.assertTrue(goal.aborted)
        self.assertEqual(
            result.error_code,
            bridge.FollowJointTrajectory.Result.GOAL_TOLERANCE_VIOLATED,
        )
        self.assertIn("JOINT_STATE_STALE", result.error_string)

    def test_logged_low_progress_case_returns_settled_success(self):
        fake_clock = self.FakeClock()
        fake_bridge = self.FakeBridge(fake_clock)
        goal = self.FakeGoalHandle()
        with mock.patch.object(
                bridge.time, "monotonic", fake_clock.monotonic), mock.patch.object(
                    bridge.time, "sleep", fake_clock.sleep):
            result = bridge.IsaacMoveItBridge._wait_for_final_settle(
                fake_bridge,
                goal,
                ["panda_finger_joint1"],
                [0.000093274],
                b"goal",
                bridge.CompletionMode.GRIPPER_CONTACT,
                [0.04],
                [0.04, 0.04],
            )
        self.assertTrue(goal.succeeded)
        self.assertEqual(
            result.error_code,
            bridge.FollowJointTrajectory.Result.SUCCESSFUL,
        )
        self.assertEqual(result.error_string, "GRIPPER_CONTACT_SETTLED")
        joined = "\n".join(message for _, message in fake_bridge.logger.messages)
        self.assertIn("progress_ratio_used_for_success=false", joined)
        self.assertIn("Action final state=SUCCEEDED", joined)
        self.assertNotIn("GRIPPER_CONTACT_INSUFFICIENT_PROGRESS", joined)

    def test_arm_contact_below_progress_diagnostic_still_settles(self):
        fake_clock = self.FakeClock()
        fake_bridge = self.FakeBridge(fake_clock, actual_positions=[0.41])
        fake_bridge.contact_position_tolerance = 0.10
        fake_bridge.contact_velocity_tolerance = 0.02
        fake_bridge.contact_settle_dwell_sec = 0.2
        fake_bridge.contact_settle_timeout_sec = 3.0
        goal = self.FakeGoalHandle()
        with mock.patch.object(
                bridge.time, "monotonic", fake_clock.monotonic), mock.patch.object(
                    bridge.time, "sleep", fake_clock.sleep):
            result = bridge.IsaacMoveItBridge._wait_for_final_settle(
                fake_bridge,
                goal,
                ["panda_joint1"],
                [0.50],
                b"goal",
                bridge.CompletionMode.CONTACT,
                [0.0],
            )
        self.assertTrue(goal.succeeded)
        self.assertEqual(
            result.error_code,
            bridge.FollowJointTrajectory.Result.SUCCESSFUL,
        )
        self.assertEqual(result.error_string, "SUCCESS")
        joined = "\n".join(
            message for _, message in fake_bridge.logger.messages)
        self.assertIn("progress_ratio=0.820000000", joined)
        self.assertNotIn("CONTACT_INSUFFICIENT_PROGRESS", joined)

    def test_asymmetric_contact_returns_settled_success(self):
        fake_clock = self.FakeClock()
        fake_bridge = self.FakeBridge(
            fake_clock, actual_positions=[0.02, 0.026])
        goal = self.FakeGoalHandle()
        with mock.patch.object(
                bridge.time, "monotonic", fake_clock.monotonic), mock.patch.object(
                    bridge.time, "sleep", fake_clock.sleep):
            result = bridge.IsaacMoveItBridge._wait_for_final_settle(
                fake_bridge,
                goal,
                ["panda_finger_joint1"],
                [0.000093274],
                b"goal",
                bridge.CompletionMode.GRIPPER_CONTACT,
                [0.04],
                [0.04, 0.04],
            )
        self.assertTrue(goal.succeeded)
        self.assertEqual(
            result.error_code,
            bridge.FollowJointTrajectory.Result.SUCCESSFUL,
        )
        joined = "\n".join(
            message for _, message in fake_bridge.logger.messages)
        self.assertIn("finger_symmetry_error_m=0.006000000", joined)
        self.assertIn("symmetry_used_for_success=false", joined)


if __name__ == "__main__":
    unittest.main()
