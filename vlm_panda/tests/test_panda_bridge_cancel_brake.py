import math
import os
import sys
import threading
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


MODULE_PATH = Path(os.environ.get(
    "PANDA_BRIDGE_UNDER_TEST",
    Path(__file__).resolve().parents[1] / "panda_bridge.py",
))
sys.path.insert(0, str(MODULE_PATH.parent))

import panda_bridge as bridge  # noqa: E402


class TrajectoryValidationTest(unittest.TestCase):
    def setUp(self):
        self.bridge = object.__new__(bridge.IsaacMoveItBridge)
        self.bridge._command_state = {
            **{f'panda_joint{index}': 0.0 for index in range(1, 8)},
            'panda_finger_joint1': 0.04,
            'panda_finger_joint2': 0.04,
        }

    @staticmethod
    def point(positions, time_sec=1, **fields):
        return SimpleNamespace(
            positions=list(positions),
            velocities=list(fields.get('velocities', [])),
            accelerations=list(fields.get('accelerations', [])),
            effort=list(fields.get('effort', [])),
            time_from_start=SimpleNamespace(sec=time_sec, nanosec=0),
        )

    def validate(self, joint_names, points):
        return bridge.IsaacMoveItBridge._validate_trajectory(
            self.bridge, joint_names, points)

    def test_canonical_arm_and_single_finger_goals_remain_valid(self):
        arm_names = [f'panda_joint{index}' for index in range(1, 8)]
        self.assertIsNone(self.validate(
            arm_names, [self.point([0.0] * 7, velocities=[0.0] * 7)]))
        self.assertIsNone(self.validate(
            ['panda_finger_joint1'], [self.point([0.02])]))

    def test_duplicate_and_mixed_joint_sets_are_rejected(self):
        self.assertEqual(
            self.validate(
                ['panda_joint1', 'panda_joint1'],
                [self.point([0.0, 0.1])]),
            'trajectory has duplicate joint names',
        )
        self.assertEqual(
            self.validate(
                ['panda_joint1', 'panda_finger_joint1'],
                [self.point([0.0, 0.02])]),
            'trajectory has unsupported mixed or partial joint set',
        )

    def test_nonfinite_or_mismatched_optional_fields_are_rejected(self):
        self.assertEqual(
            self.validate(
                ['panda_joint1'],
                [self.point([0.0], velocities=[math.nan])]),
            'trajectory has unsupported mixed or partial joint set',
        )
        self.assertEqual(
            self.validate(
                ['panda_finger_joint1'],
                [self.point([0.02], velocities=[math.nan])]),
            'point 0 has non-finite velocities',
        )
        self.assertEqual(
            self.validate(
                ['panda_finger_joint1'],
                [self.point([0.02], accelerations=[0.0, 0.0])]),
            'point 0 accelerations count 2 != joint count 1',
        )

    def test_hard_position_and_velocity_limits_are_rechecked(self):
        arm_names = [f'panda_joint{index}' for index in range(1, 8)]
        positions = [0.0] * 7
        positions[3] = 0.10
        self.assertIn(
            'panda_joint4 position=0.1 outside hard limits',
            self.validate(arm_names, [self.point(positions)]),
        )

        velocities = [0.0] * 7
        velocities[0] = 2.5
        self.assertIn(
            'panda_joint1 velocity=2.5 exceeds hard limit 2.3925',
            self.validate(
                arm_names,
                [self.point([0.0] * 7, velocities=velocities)],
            ),
        )

        boundary = [0.0] * 7
        boundary[3] = 0.0873
        self.assertIsNone(self.validate(
            arm_names,
            [self.point(boundary, velocities=[0.0] * 7)],
        ))

    def test_goal_callback_rejects_invalid_goal_before_acceptance(self):
        logger = SimpleNamespace(
            info=lambda message: None,
            error=lambda message: None,
        )
        self.bridge.get_logger = lambda: logger
        self.bridge._execution_state_snapshot = (
            lambda: bridge.ExecutionState.IDLE)

        invalid = SimpleNamespace(trajectory=SimpleNamespace(
            joint_names=['panda_joint1', 'panda_finger_joint1'],
            points=[self.point([0.0, 0.02])],
        ))
        self.assertEqual(
            bridge.IsaacMoveItBridge.goal_callback(self.bridge, invalid),
            bridge.GoalResponse.REJECT,
        )

        arm_names = [f'panda_joint{index}' for index in range(1, 8)]
        valid = SimpleNamespace(trajectory=SimpleNamespace(
            joint_names=arm_names,
            points=[self.point([0.0] * 7, velocities=[0.0] * 7)],
        ))
        self.assertEqual(
            bridge.IsaacMoveItBridge.goal_callback(self.bridge, valid),
            bridge.GoalResponse.ACCEPT,
        )


class RetryResidualCompensationTest(unittest.TestCase):
    def setUp(self):
        self.bridge = object.__new__(bridge.IsaacMoveItBridge)
        self.bridge._command_state = {
            **{f'panda_joint{index}': 0.0 for index in range(1, 8)},
            'panda_finger_joint1': 0.04,
            'panda_finger_joint2': 0.04,
        }
        self.bridge._residual_compensation_lock = threading.Lock()
        self.bridge._strict_settle_residual_candidate = None
        self.bridge._residual_compensation_armed = None
        self.bridge._residual_compensation_session = None
        self.bridge._execution_state_snapshot = (
            lambda: bridge.ExecutionState.IDLE)
        self.bridge.get_logger = lambda: SimpleNamespace(
            info=lambda message: None,
            warn=lambda message: None,
            error=lambda message: None,
        )

    def test_feed_forward_adds_residual_without_changing_nominal_target(self):
        nominal = [0.25, 0.85]
        residual = [0.14, -0.074]
        self.assertEqual(
            bridge._apply_residual_compensation(nominal, residual, 0.0),
            nominal,
        )
        self.assertEqual(
            bridge._apply_residual_compensation(nominal, residual, 1.0),
            [0.39, 0.776],
        )

    def test_arm_service_consumes_candidate_once(self):
        candidate = {
            name: 0.01 * index
            for index, name in enumerate(sorted(self.bridge.ARM_JOINT_NAMES))
        }
        self.bridge._strict_settle_residual_candidate = candidate
        response = SimpleNamespace(success=False, message='')
        bridge.IsaacMoveItBridge.set_retry_residual_compensation_callback(
            self.bridge, SimpleNamespace(data=True), response)
        self.assertTrue(response.success)
        joint_names = sorted(self.bridge.ARM_JOINT_NAMES)
        first = bridge.IsaacMoveItBridge._consume_retry_residual_compensation(
            self.bridge, joint_names)
        second = bridge.IsaacMoveItBridge._consume_retry_residual_compensation(
            self.bridge, joint_names)
        self.assertEqual(first, [candidate[name] for name in joint_names])
        self.assertIsNone(second)

    def test_active_session_can_arm_descend_then_clear(self):
        candidate = {
            name: 0.01 * index
            for index, name in enumerate(sorted(self.bridge.ARM_JOINT_NAMES))
        }
        joint_names = sorted(self.bridge.ARM_JOINT_NAMES)
        self.bridge._strict_settle_residual_candidate = candidate
        first_response = SimpleNamespace(success=False, message='')
        bridge.IsaacMoveItBridge.set_retry_residual_compensation_callback(
            self.bridge, SimpleNamespace(data=True), first_response)
        bridge.IsaacMoveItBridge._consume_retry_residual_compensation(
            self.bridge, joint_names)

        descend_response = SimpleNamespace(success=False, message='')
        bridge.IsaacMoveItBridge.set_retry_residual_compensation_callback(
            self.bridge, SimpleNamespace(data=True), descend_response)
        descend = bridge.IsaacMoveItBridge._consume_retry_residual_compensation(
            self.bridge, joint_names)
        self.assertTrue(descend_response.success)
        self.assertIn('active_place_stabilization_session',
                      descend_response.message)
        self.assertEqual(descend, [candidate[name] for name in joint_names])

        clear_response = SimpleNamespace(success=False, message='')
        bridge.IsaacMoveItBridge.set_retry_residual_compensation_callback(
            self.bridge, SimpleNamespace(data=False), clear_response)
        self.assertTrue(clear_response.success)
        self.assertIsNone(self.bridge._residual_compensation_session)

    def test_compensated_hard_joint_limit_is_rejected(self):
        joint_names = sorted(self.bridge.ARM_JOINT_NAMES)
        point = SimpleNamespace(
            positions=[0.0] * 7,
            velocities=[],
            accelerations=[],
            effort=[],
            time_from_start=SimpleNamespace(sec=1, nanosec=0),
        )
        residual = [0.0] * 7
        residual[joint_names.index('panda_joint4')] = 0.2
        error = (
            bridge.IsaacMoveItBridge._validate_residual_compensated_trajectory(
                self.bridge,
                joint_names,
                [point],
                [0.0] * 7,
                residual,
            )
        )
        self.assertIn('panda_joint4', error)
        self.assertIn('outside hard limits', error)


class SmoothStopProfileTest(unittest.TestCase):
    def test_duration_respects_deceleration_limit(self):
        duration = bridge._smooth_stop_duration(
            [1.6, -0.8], 4.0, 0.2)
        self.assertAlmostEqual(duration, 0.6)
        peak_acceleration = 1.5 * 1.6 / duration
        self.assertLessEqual(peak_acceleration, 4.0)

    def test_minimum_duration_applies_only_while_moving(self):
        self.assertAlmostEqual(
            bridge._smooth_stop_duration([0.1], 4.0, 0.2), 0.2)
        self.assertEqual(
            bridge._smooth_stop_duration([0.0], 4.0, 0.2), 0.0)

    def test_profile_preserves_start_and_stops_at_endpoint(self):
        start_positions = [0.5, -0.5]
        start_velocities = [1.0, -0.4]
        duration = 0.5
        positions, velocities = bridge._smooth_stop_sample(
            start_positions, start_velocities, duration, 0.0)
        self.assertEqual(positions, start_positions)
        self.assertEqual(velocities, start_velocities)

        positions, velocities = bridge._smooth_stop_sample(
            start_positions, start_velocities, duration, duration)
        self.assertAlmostEqual(positions[0], 0.75)
        self.assertAlmostEqual(positions[1], -0.60)
        self.assertAlmostEqual(velocities[0], 0.0)
        self.assertAlmostEqual(velocities[1], 0.0)

    def test_profile_velocity_decreases_without_direction_flip(self):
        samples = [
            bridge._smooth_stop_sample(
                [0.0], [1.0], 0.5, 0.05 * index)[1][0]
            for index in range(11)
        ]
        self.assertTrue(all(value >= 0.0 for value in samples))
        self.assertTrue(all(
            earlier >= later
            for earlier, later in zip(samples, samples[1:])))

    def test_recent_finite_difference_uses_bounded_window(self):
        samples = deque((
            (0.0, -1.0, 99.0),
            (0.90, 0.00, 99.0),
            (0.95, 0.01, 99.0),
            (1.00, 0.02, 99.0),
        ))
        velocity = bridge._finite_difference_velocity_over_window(
            samples, 0.10, 3)
        self.assertAlmostEqual(velocity, 0.2)


class FakeClock:
    def __init__(self):
        self.now = 10.0

    def monotonic(self):
        return self.now

    def sleep(self, duration):
        self.now += duration


class FakeLogger:
    def __init__(self):
        self.messages = []

    def info(self, message):
        self.messages.append(("info", message))

    def warn(self, message):
        self.messages.append(("warn", message))

    def error(self, message):
        self.messages.append(("error", message))

    def debug(self, message):
        self.messages.append(("debug", message))


class FakeGoalHandle:
    def __init__(self):
        self.canceled_called = False
        self.aborted_called = False

    def canceled(self):
        self.canceled_called = True

    def abort(self):
        self.aborted_called = True


class FakeBridge:
    ARM_JOINT_NAMES = bridge.IsaacMoveItBridge.ARM_JOINT_NAMES
    SETTLING_DIAGNOSTIC_WINDOW_SEC = 1.0
    VELOCITY_SIGNAL_MISMATCH_THRESHOLD = 0.1
    _cancel_goal = bridge.IsaacMoveItBridge._cancel_goal
    _cancel_arm_goal = bridge.IsaacMoveItBridge._cancel_arm_goal
    _abort_goal = bridge.IsaacMoveItBridge._abort_goal

    def __init__(
            self, clock, follow_commands=True,
            measured_velocity=None):
        self.clock = clock
        self.follow_commands = follow_commands
        self.measured_velocity = measured_velocity
        self.logger = FakeLogger()
        self._loop_period_sec = 0.01
        self.cancel_hold_timeout_sec = 1.0
        self.cancel_brake_max_deceleration_rad_s2 = 4.0
        self.cancel_brake_min_duration_sec = 0.2
        self.final_position_tolerance = 0.10
        self.final_velocity_tolerance = 0.02
        self.final_settle_dwell_sec = 0.2
        self.finite_difference_min_samples = 3
        self._command_lock = threading.Lock()
        self._command_state = {
            name: 0.0 for name in self.ARM_JOINT_NAMES
        }
        self._command_velocity = {
            name: 0.0 for name in self.ARM_JOINT_NAMES
        }
        self.actual_by_name = {
            name: 0.0 for name in self.ARM_JOINT_NAMES
        }
        self.actual_by_name.update({
            'panda_finger_joint1': 0.04,
            'panda_finger_joint2': 0.04,
        })
        self.commands = []

    def get_logger(self):
        return self.logger

    def _set_execution_state(self, state, goal_key=None):
        return True

    def _cancel_detection_latency(self, goal_key, detected_at):
        return 0.01

    def _actual_snapshot(self, joint_names, require_velocity=True):
        result = {
            'positions': [self.actual_by_name[name] for name in joint_names],
            # Deliberately inconsistent with stationary positions. Arm cancel
            # success must use finite-difference velocity instead.
            'velocities': [0.5] * len(joint_names),
            'age_sec': 0.0,
            'received_monotonic': self.clock.monotonic(),
        }
        if self.measured_velocity is not None:
            result['finite_difference_velocities'] = [
                self.measured_velocity] * len(joint_names)
        return result, None

    def _publish_command(self, joint_names, positions, velocities=None):
        velocities = (
            list(velocities) if velocities is not None
            else [0.0] * len(joint_names))
        positions = list(positions)
        self.commands.append((list(joint_names), positions, velocities))
        if self.follow_commands:
            for index, name in enumerate(joint_names):
                self.actual_by_name[name] = positions[index]
        return tuple(zip(joint_names, positions))

    @staticmethod
    def _make_result(error_code, error_string):
        return {
            'error_code': error_code,
            'error_string': error_string,
        }


class ArmCancelBehaviorTest(unittest.TestCase):
    def run_cancel(
            self, commanded_velocity=0.8, follow_commands=True,
            joint_names=None, measured_velocity=None):
        clock = FakeClock()
        fake_bridge = FakeBridge(
            clock,
            follow_commands=follow_commands,
            measured_velocity=measured_velocity,
        )
        goal = FakeGoalHandle()
        names = list(joint_names or sorted(fake_bridge.ARM_JOINT_NAMES))
        velocities = [commanded_velocity] * len(names)
        with mock.patch.object(bridge.time, 'monotonic', clock.monotonic), \
                mock.patch.object(bridge.time, 'sleep', clock.sleep):
            result = fake_bridge._cancel_goal(
                goal, names, b'goal', velocities)
        return fake_bridge, goal, result

    def test_arm_cancel_brakes_then_repeatedly_holds(self):
        fake_bridge, goal, result = self.run_cancel()
        self.assertTrue(goal.canceled_called)
        self.assertFalse(goal.aborted_called)
        self.assertEqual(result['error_string'], 'EXECUTION_CANCELED')
        self.assertGreater(len(fake_bridge.commands), 3)
        self.assertTrue(any(
            any(abs(value) > 0.0 for value in command[2])
            for command in fake_bridge.commands[:-1]))
        self.assertEqual(fake_bridge.commands[-1][2], [0.0] * 7)
        self.assertTrue(any(
            'reported_velocity_used_for_success=false' in message
            for _, message in fake_bridge.logger.messages))

    def test_arm_cancel_prefers_measured_finite_difference_velocity(self):
        fake_bridge, goal, result = self.run_cancel(
            commanded_velocity=0.8,
            measured_velocity=0.2,
        )
        self.assertTrue(goal.canceled_called)
        self.assertEqual(result['error_string'], 'EXECUTION_CANCELED')
        self.assertAlmostEqual(fake_bridge.commands[-1][1][0], 0.02)
        self.assertTrue(any(
            'velocity_source=joint_state_finite_difference' in message
            for _, message in fake_bridge.logger.messages))

    def test_arm_cancel_fails_if_hold_position_is_not_reached(self):
        fake_bridge, goal, result = self.run_cancel(
            follow_commands=False)
        self.assertFalse(goal.canceled_called)
        self.assertTrue(goal.aborted_called)
        self.assertEqual(result['error_string'], 'CANCEL_HOLD_TIMEOUT')
        self.assertTrue(any(
            'joint diagnostic' in message
            for _, message in fake_bridge.logger.messages))

    def test_non_arm_cancel_keeps_legacy_reported_velocity_gate(self):
        fake_bridge, goal, result = self.run_cancel(
            commanded_velocity=0.01,
            joint_names=['panda_finger_joint1'],
        )
        self.assertFalse(goal.canceled_called)
        self.assertTrue(goal.aborted_called)
        self.assertEqual(result['error_string'], 'CANCEL_HOLD_TIMEOUT')
        self.assertFalse(any(
            '[Arm Cancel Brake] started' in message
            for _, message in fake_bridge.logger.messages))


if __name__ == '__main__':
    unittest.main()
