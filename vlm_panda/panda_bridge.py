import math
import threading
import time
from collections import deque
from enum import Enum

import rclpy
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_srvs.srv import SetBool
from trajectory_msgs.msg import JointTrajectoryPoint


class ExecutionState(str, Enum):
    IDLE = "IDLE"
    EXECUTING = "EXECUTING"
    CANCELING = "CANCELING"
    SETTLING = "SETTLING"


class CompletionMode(str, Enum):
    STRICT = "STRICT"
    CONTACT = "CONTACT"
    GRIPPER_CONTACT = "GRIPPER_CONTACT"


def interpolate_positions(start, end, alpha):
    """Linear interpolation used for position-only Isaac commands."""
    alpha = min(1.0, max(0.0, float(alpha)))
    return [a + (b - a) * alpha for a, b in zip(start, end)]


def _apply_residual_compensation(positions, residual, scale):
    """Add a bounded-in-time feed-forward residual to one arm command."""
    if len(positions) != len(residual):
        raise ValueError('residual compensation size mismatch')
    if any(not math.isfinite(value) for value in positions):
        raise ValueError('non-finite nominal command')
    if any(not math.isfinite(value) for value in residual):
        raise ValueError('non-finite residual compensation')
    scale = min(1.0, max(0.0, float(scale)))
    return [
        positions[index] + residual[index] * scale
        for index in range(len(positions))
    ]


def _smooth_stop_duration(
        start_velocities, maximum_deceleration, minimum_duration):
    """Return a duration for the zero-endpoint-acceleration stop profile."""
    if not start_velocities:
        return 0.0
    if (
            not math.isfinite(maximum_deceleration)
            or maximum_deceleration <= 0.0
            or not math.isfinite(minimum_duration)
            or minimum_duration < 0.0
            or any(not math.isfinite(value) for value in start_velocities)):
        raise ValueError('invalid smooth-stop input')
    maximum_velocity = max(abs(value) for value in start_velocities)
    if maximum_velocity <= 0.0:
        return 0.0
    return max(
        float(minimum_duration),
        1.5 * maximum_velocity / maximum_deceleration,
    )


def _smooth_stop_sample(
        start_positions, start_velocities, duration_sec, elapsed_sec):
    """Sample a position/velocity-continuous stop with zero endpoint speed."""
    if (
            len(start_positions) != len(start_velocities)
            or not start_positions
            or not math.isfinite(duration_sec)
            or duration_sec <= 0.0
            or not math.isfinite(elapsed_sec)
            or any(not math.isfinite(value)
                   for value in list(start_positions) + list(start_velocities))):
        raise ValueError('invalid smooth-stop sample input')
    normalized_time = min(1.0, max(0.0, elapsed_sec / duration_sec))
    position_scale = (
        normalized_time
        - normalized_time ** 3
        + 0.5 * normalized_time ** 4
    )
    velocity_scale = (
        1.0
        - 3.0 * normalized_time ** 2
        + 2.0 * normalized_time ** 3
    )
    positions = [
        start_positions[index]
        + start_velocities[index] * duration_sec * position_scale
        for index in range(len(start_positions))
    ]
    velocities = [
        value * velocity_scale for value in start_velocities
    ]
    return positions, velocities


def _append_recent_joint_sample(
        samples, timestamp, position, reported_velocity, window_sec):
    if not all(math.isfinite(value) for value in (
            timestamp, position, reported_velocity)):
        return False
    if samples and timestamp <= samples[-1][0]:
        return False
    samples.append((timestamp, position, reported_velocity))
    cutoff = timestamp - window_sec
    while samples and samples[0][0] < cutoff:
        samples.popleft()
    return True


def _summarize_joint_samples(samples):
    reported_abs = [abs(sample[2]) for sample in samples]
    finite_difference_velocities = []
    for previous, current in zip(samples, list(samples)[1:]):
        dt = current[0] - previous[0]
        if dt > 0.0:
            finite_difference_velocities.append(
                (current[1] - previous[1]) / dt)

    finite_difference_abs = [
        abs(value) for value in finite_difference_velocities
    ]
    return {
        'mean_abs_reported_velocity': (
            sum(reported_abs) / len(reported_abs)
            if reported_abs else None),
        'max_abs_reported_velocity': (
            max(reported_abs) if reported_abs else None),
        'mean_abs_finite_difference_velocity': (
            sum(finite_difference_abs) / len(finite_difference_abs)
            if finite_difference_abs else None),
        'max_abs_finite_difference_velocity': (
            max(finite_difference_abs) if finite_difference_abs else None),
        'latest_finite_difference_velocity': (
            finite_difference_velocities[-1]
            if finite_difference_velocities else None),
        'position_delta': (
            samples[-1][1] - samples[0][1] if samples else None),
    }


def _finite_difference_velocity_over_window(
        samples, window_sec, minimum_samples):
    if (
            not math.isfinite(window_sec)
            or window_sec <= 0.0
            or minimum_samples < 2
            or not samples):
        return None
    latest_time = samples[-1][0]
    recent = [
        sample for sample in samples
        if sample[0] >= latest_time - window_sec
    ]
    if len(recent) < minimum_samples:
        return None
    elapsed = recent[-1][0] - recent[0][0]
    if elapsed <= 0.0:
        return None
    velocity = (recent[-1][1] - recent[0][1]) / elapsed
    return velocity if math.isfinite(velocity) else None


def _format_optional_float(value):
    return 'n/a' if value is None else f'{value:.9f}'


def _joint_progress_ratio(start_positions, target_positions, actual_positions):
    initial_distance = math.sqrt(sum(
        (target - start) ** 2
        for start, target in zip(start_positions, target_positions)
    ))
    remaining_distance = math.sqrt(sum(
        (target - actual) ** 2
        for target, actual in zip(target_positions, actual_positions)
    ))
    if not math.isfinite(initial_distance) or not math.isfinite(
            remaining_distance):
        return None
    if initial_distance <= 1e-12:
        return 1.0 if remaining_distance <= 1e-12 else 0.0
    return min(1.0, max(0.0, 1.0 - remaining_distance / initial_distance))


def _is_closing_goal(start_positions, target_positions, epsilon=1e-6):
    if len(start_positions) != len(target_positions) or not start_positions:
        return False
    return (
        all(target <= start + epsilon
            for start, target in zip(start_positions, target_positions))
        and any(target < start - epsilon
                for start, target in zip(start_positions, target_positions))
    )


def _is_gripper_command_goal(
        joint_names, gripper_command_allowlist, arm_joint_names):
    names = list(joint_names)
    name_set = set(names)
    return (
        bool(names)
        and len(name_set) == len(names)
        and name_set.issubset(set(gripper_command_allowlist))
        and name_set.isdisjoint(set(arm_joint_names))
    )


def _evaluate_gripper_contact_state(
        start_positions, final_positions, finite_difference_velocities,
        recent_position_deltas, minimum_closure_delta_m,
        fully_closed_position_m, minimum_finger_position_m,
        maximum_finger_position_m, maximum_symmetry_error_m,
        velocity_tolerance_m_s, position_stability_tolerance_m):
    """Evaluate actual two-finger partial-close contact conditions."""
    if (
            start_positions is None
            or len(start_positions) != 2
            or any(not math.isfinite(value) for value in start_positions)):
        return {
            'settle_candidate': False,
            'reason': 'GRIPPER_CONTACT_START_STATE_INVALID',
        }
    if (
            final_positions is None
            or len(final_positions) != 2
            or any(not math.isfinite(value) for value in final_positions)):
        return {
            'settle_candidate': False,
            'reason': 'GRIPPER_CONTACT_ACTUAL_STATE_INVALID',
        }

    start_opening_width_m = sum(start_positions)
    final_opening_width_m = sum(final_positions)
    closure_delta_m = start_opening_width_m - final_opening_width_m
    meaningful_closure = closure_delta_m >= minimum_closure_delta_m
    fully_closed = any(
        position <= fully_closed_position_m for position in final_positions)
    position_range_ok = all(
        minimum_finger_position_m <= position <= maximum_finger_position_m
        for position in final_positions)
    symmetry_error_m = abs(final_positions[0] - final_positions[1])
    symmetry_ok = symmetry_error_m <= maximum_symmetry_error_m

    finite_difference_ready = (
        finite_difference_velocities is not None
        and len(finite_difference_velocities) == 2
        and all(math.isfinite(value)
                for value in finite_difference_velocities)
    )
    max_finite_difference_velocity_m_s = (
        max(abs(value) for value in finite_difference_velocities)
        if finite_difference_ready else math.inf)
    finite_difference_stable = (
        finite_difference_ready
        and max_finite_difference_velocity_m_s <= velocity_tolerance_m_s)

    position_delta_ready = (
        recent_position_deltas is not None
        and len(recent_position_deltas) == 2
        and all(math.isfinite(value) for value in recent_position_deltas)
    )
    max_recent_position_delta_m = (
        max(abs(value) for value in recent_position_deltas)
        if position_delta_ready else math.inf)
    position_stable = (
        position_delta_ready
        and max_recent_position_delta_m <= position_stability_tolerance_m)

    reason = 'GRIPPER_CONTACT_SETTLED'
    if fully_closed:
        reason = 'GRIPPER_CONTACT_FULLY_CLOSED'
    elif not position_range_ok:
        reason = 'GRIPPER_CONTACT_POSITION_OUT_OF_RANGE'
    elif not meaningful_closure:
        reason = 'GRIPPER_CONTACT_NO_CLOSURE_MOTION'
    elif not finite_difference_ready or not position_delta_ready:
        reason = 'GRIPPER_CONTACT_SETTLE_NOT_READY'
    elif not finite_difference_stable:
        reason = 'GRIPPER_CONTACT_MOTION_NOT_SETTLED'
    elif not position_stable:
        reason = 'GRIPPER_CONTACT_POSITION_NOT_STABLE'

    return {
        'settle_candidate': reason == 'GRIPPER_CONTACT_SETTLED',
        'reason': reason,
        'start_opening_width_m': start_opening_width_m,
        'final_opening_width_m': final_opening_width_m,
        'closure_delta_m': closure_delta_m,
        'meaningful_closure': meaningful_closure,
        'fully_closed': fully_closed,
        'position_range_ok': position_range_ok,
        'symmetry_error_m': symmetry_error_m,
        'symmetry_ok': symmetry_ok,
        'finite_difference_ready': finite_difference_ready,
        'max_finite_difference_velocity_m_s': (
            max_finite_difference_velocity_m_s),
        'finite_difference_stable': finite_difference_stable,
        'position_delta_ready': position_delta_ready,
        'max_recent_position_delta_m': max_recent_position_delta_m,
        'position_stable': position_stable,
    }


class ConvergenceTracker:
    """Require position and velocity limits to hold for a continuous dwell."""

    def __init__(self, position_tolerance, velocity_tolerance, dwell_sec):
        self.position_tolerance = float(position_tolerance)
        self.velocity_tolerance = float(velocity_tolerance)
        self.dwell_sec = float(dwell_sec)
        self.within_since = None

    def update(
            self, now, target, actual_positions, actual_velocities,
            extra_condition=True):
        max_position_error = max(
            (abs(target[i] - actual_positions[i]) for i in range(len(target))),
            default=0.0,
        )
        max_velocity = max(
            (abs(value) for value in actual_velocities), default=0.0)
        within_limits = (
            max_position_error <= self.position_tolerance
            and max_velocity <= self.velocity_tolerance
            and extra_condition
        )
        if within_limits:
            if self.within_since is None:
                self.within_since = now
            settled = now - self.within_since >= self.dwell_sec
        else:
            self.within_since = None
            settled = False
        return settled, max_position_error, max_velocity


class IsaacMoveItBridge(Node):
    DEFAULT_EXECUTION_LOOP_HZ = 100.0
    DEFAULT_FINAL_POSITION_TOLERANCE = 0.10
    DEFAULT_FINAL_VELOCITY_TOLERANCE = 0.02
    DEFAULT_FINAL_SETTLE_DWELL_SEC = 0.2
    DEFAULT_FINAL_SETTLE_TIMEOUT_SEC = 3.0
    DEFAULT_CANCEL_HOLD_TIMEOUT_SEC = 3.0
    DEFAULT_CANCEL_BRAKE_MAX_DECELERATION_RAD_S2 = 4.0
    DEFAULT_CANCEL_BRAKE_MIN_DURATION_SEC = 0.20
    DEFAULT_JOINT_STATE_FRESHNESS_TIMEOUT_SEC = 0.25
    DEFAULT_CONTACT_POSITION_TOLERANCE = 0.10
    DEFAULT_CONTACT_VELOCITY_TOLERANCE = 0.02
    DEFAULT_CONTACT_SETTLE_DWELL_SEC = 0.2
    DEFAULT_CONTACT_SETTLE_TIMEOUT_SEC = 3.0
    DEFAULT_CONTACT_MIN_PROGRESS_RATIO = 0.85
    DEFAULT_GRIPPER_CONTACT_VELOCITY_TOLERANCE = 0.002
    DEFAULT_GRIPPER_CONTACT_SETTLE_DWELL_SEC = 0.2
    DEFAULT_GRIPPER_CONTACT_SETTLE_TIMEOUT_SEC = 3.0
    DEFAULT_GRIPPER_CONTACT_MIN_PROGRESS_RATIO = 0.30
    DEFAULT_GRIPPER_CONTACT_MIN_CLOSURE_DELTA_M = 0.002
    DEFAULT_GRIPPER_CONTACT_FULLY_CLOSED_POSITION_M = 0.001
    DEFAULT_GRIPPER_CONTACT_MIN_FINGER_POSITION = 0.001
    DEFAULT_GRIPPER_CONTACT_MAX_FINGER_POSITION = 0.040
    DEFAULT_GRIPPER_CONTACT_MAX_SYMMETRY_ERROR_M = 0.005
    DEFAULT_FINITE_DIFFERENCE_MIN_SAMPLES = 3
    FEEDBACK_HZ = 20.0
    SETTLING_DIAGNOSTIC_WINDOW_SEC = 1.0
    CANCEL_VELOCITY_ESTIMATION_WINDOW_SEC = 0.10
    VELOCITY_SIGNAL_MISMATCH_THRESHOLD = 0.1
    ARM_JOINT_NAMES = frozenset(
        f'panda_joint{index}' for index in range(1, 8))
    GRIPPER_COMMAND_JOINT_NAMES = frozenset((
        'panda_finger_joint1', 'panda_finger_joint2'))
    GRIPPER_ACTUAL_JOINT_NAMES = (
        'panda_finger_joint1', 'panda_finger_joint2')
    JOINT_LIMIT_TOLERANCE = 1.0e-6
    JOINT_POSITION_LIMITS = {
        'panda_joint1': (-2.9671, 2.9671),
        'panda_joint2': (-1.8326, 1.8326),
        'panda_joint3': (-2.9671, 2.9671),
        'panda_joint4': (-3.1416, 0.0873),
        'panda_joint5': (-2.9671, 2.9671),
        'panda_joint6': (-0.0873, 3.8223),
        'panda_joint7': (-2.9671, 2.9671),
        'panda_finger_joint1': (0.0, 0.04),
        'panda_finger_joint2': (0.0, 0.04),
    }
    JOINT_VELOCITY_LIMITS = {
        'panda_joint1': 2.3925,
        'panda_joint2': 2.3925,
        'panda_joint3': 2.3925,
        'panda_joint4': 2.3925,
        'panda_joint5': 2.8710,
        'panda_joint6': 2.8710,
        'panda_joint7': 2.8710,
        'panda_finger_joint1': 0.2,
        'panda_finger_joint2': 0.2,
    }

    def __init__(self):
        super().__init__('isaac_moveit_bridge')

        self.execution_loop_hz = self._positive_parameter(
            'execution_loop_frequency_hz', self.DEFAULT_EXECUTION_LOOP_HZ)
        self.final_position_tolerance = self._positive_parameter(
            'final_position_tolerance',
            self.DEFAULT_FINAL_POSITION_TOLERANCE,
        )
        self.final_velocity_tolerance = self._positive_parameter(
            'final_velocity_tolerance',
            self.DEFAULT_FINAL_VELOCITY_TOLERANCE,
        )
        self.final_settle_dwell_sec = self._nonnegative_parameter(
            'final_settle_dwell_sec', self.DEFAULT_FINAL_SETTLE_DWELL_SEC)
        self.final_settle_timeout_sec = self._positive_parameter(
            'final_settle_timeout_sec', self.DEFAULT_FINAL_SETTLE_TIMEOUT_SEC)
        self.cancel_hold_timeout_sec = self._positive_parameter(
            'cancel_hold_timeout_sec', self.DEFAULT_CANCEL_HOLD_TIMEOUT_SEC)
        self.cancel_brake_max_deceleration_rad_s2 = self._positive_parameter(
            'cancel_brake_max_deceleration_rad_s2',
            self.DEFAULT_CANCEL_BRAKE_MAX_DECELERATION_RAD_S2,
        )
        self.cancel_brake_min_duration_sec = self._nonnegative_parameter(
            'cancel_brake_min_duration_sec',
            self.DEFAULT_CANCEL_BRAKE_MIN_DURATION_SEC,
        )
        self.joint_state_freshness_timeout_sec = self._positive_parameter(
            'joint_state_freshness_timeout_sec',
            self.DEFAULT_JOINT_STATE_FRESHNESS_TIMEOUT_SEC,
        )
        self.contact_position_tolerance = self._positive_parameter(
            'contact_position_tolerance',
            self.DEFAULT_CONTACT_POSITION_TOLERANCE,
        )
        self.contact_velocity_tolerance = self._positive_parameter(
            'contact_velocity_tolerance',
            self.DEFAULT_CONTACT_VELOCITY_TOLERANCE,
        )
        self.contact_settle_dwell_sec = self._nonnegative_parameter(
            'contact_settle_dwell_sec',
            self.DEFAULT_CONTACT_SETTLE_DWELL_SEC,
        )
        self.contact_settle_timeout_sec = self._positive_parameter(
            'contact_settle_timeout_sec',
            self.DEFAULT_CONTACT_SETTLE_TIMEOUT_SEC,
        )
        self.contact_min_progress_ratio = self._bounded_parameter(
            'contact_min_progress_ratio',
            self.DEFAULT_CONTACT_MIN_PROGRESS_RATIO,
            0.0,
            1.0,
        )
        self.gripper_contact_velocity_tolerance = self._positive_parameter(
            'gripper_contact_velocity_tolerance',
            self.DEFAULT_GRIPPER_CONTACT_VELOCITY_TOLERANCE,
        )
        self.gripper_contact_settle_dwell_sec = self._nonnegative_parameter(
            'gripper_contact_settle_dwell_sec',
            self.DEFAULT_GRIPPER_CONTACT_SETTLE_DWELL_SEC,
        )
        self.gripper_contact_settle_timeout_sec = self._positive_parameter(
            'gripper_contact_settle_timeout_sec',
            self.DEFAULT_GRIPPER_CONTACT_SETTLE_TIMEOUT_SEC,
        )
        self.gripper_contact_min_progress_ratio = self._bounded_parameter(
            'gripper_contact_min_progress_ratio',
            self.DEFAULT_GRIPPER_CONTACT_MIN_PROGRESS_RATIO,
            0.0,
            1.0,
        )
        self.gripper_contact_min_closure_delta_m = (
            self._nonnegative_parameter(
                'gripper_contact_min_closure_delta_m',
                self.DEFAULT_GRIPPER_CONTACT_MIN_CLOSURE_DELTA_M,
            )
        )
        self.gripper_contact_fully_closed_position_m = (
            self._nonnegative_parameter(
                'gripper_contact_fully_closed_position_m',
                self.DEFAULT_GRIPPER_CONTACT_FULLY_CLOSED_POSITION_M,
            )
        )
        self.gripper_contact_min_finger_position = (
            self._nonnegative_parameter(
                'gripper_contact_min_finger_position',
                self.DEFAULT_GRIPPER_CONTACT_MIN_FINGER_POSITION,
            )
        )
        self.gripper_contact_max_finger_position = self._positive_parameter(
            'gripper_contact_max_finger_position',
            self.DEFAULT_GRIPPER_CONTACT_MAX_FINGER_POSITION,
        )
        if (self.gripper_contact_min_finger_position
                > self.gripper_contact_max_finger_position):
            self.get_logger().warn(
                'Invalid gripper contact finger range '
                f'[{self.gripper_contact_min_finger_position}, '
                f'{self.gripper_contact_max_finger_position}]; using '
                f'[{self.DEFAULT_GRIPPER_CONTACT_MIN_FINGER_POSITION}, '
                f'{self.DEFAULT_GRIPPER_CONTACT_MAX_FINGER_POSITION}]')
            self.gripper_contact_min_finger_position = (
                self.DEFAULT_GRIPPER_CONTACT_MIN_FINGER_POSITION)
            self.gripper_contact_max_finger_position = (
                self.DEFAULT_GRIPPER_CONTACT_MAX_FINGER_POSITION)
        self.gripper_contact_max_symmetry_error_m = (
            self._nonnegative_parameter(
                'gripper_contact_max_symmetry_error_m',
                self.DEFAULT_GRIPPER_CONTACT_MAX_SYMMETRY_ERROR_M,
            )
        )
        self.finite_difference_min_samples = self._positive_int_parameter(
            'finite_difference_min_samples',
            self.DEFAULT_FINITE_DIFFERENCE_MIN_SAMPLES,
        )
        self._loop_period_sec = 1.0 / self.execution_loop_hz
        self._feedback_period_sec = 1.0 / self.FEEDBACK_HZ

        self.publisher_ = self.create_publisher(
            JointState, '/joint_commands', 10)
        self.joint_state_subscriber_ = self.create_subscription(
            JointState, '/joint_states', self.joint_state_callback, 10)

        self._command_lock = threading.Lock()
        self._command_state = {
            "panda_joint1": 0.0,
            "panda_joint2": -0.785,
            "panda_joint3": 0.0,
            "panda_joint4": -2.356,
            "panda_joint5": 0.0,
            "panda_joint6": 1.57,
            "panda_joint7": 0.785,
            "panda_finger_joint1": 0.04,
            "panda_finger_joint2": 0.04,
        }
        self._command_velocity = {
            name: 0.0 for name in self._command_state
        }

        self._joint_state_lock = threading.Lock()
        self._actual_positions = {}
        self._actual_velocities = {}
        self._joint_state_samples = {}
        self._joint_state_received_monotonic = None
        self._joint_state_error = None

        self._execution_gate = threading.Lock()
        self._execution_state_lock = threading.Lock()
        self._execution_state = ExecutionState.IDLE
        self._completion_mode = CompletionMode.STRICT
        self._active_goal_key = None
        self._cancel_requested_at = {}
        self._residual_compensation_lock = threading.Lock()
        self._strict_settle_residual_candidate = None
        self._residual_compensation_armed = None
        self._residual_compensation_session = None
        self.contact_mode_service = self.create_service(
            SetBool,
            '/isaac_moveit_bridge/set_contact_mode',
            self.set_contact_mode_callback,
        )
        self.gripper_contact_mode_service = self.create_service(
            SetBool,
            '/isaac_moveit_bridge/set_gripper_contact_mode',
            self.set_gripper_contact_mode_callback,
        )
        self.residual_compensation_service = self.create_service(
            SetBool,
            '/isaac_moveit_bridge/arm_retry_residual_compensation',
            self.set_retry_residual_compensation_callback,
        )

        action_group = ReentrantCallbackGroup()
        self.arm_action_server = ActionServer(
            self,
            FollowJointTrajectory,
            '/panda_arm_controller/follow_joint_trajectory',
            execute_callback=self.execute_trajectory_callback,
            goal_callback=self.goal_callback,
            cancel_callback=self.cancel_callback,
            callback_group=action_group,
        )
        self.gripper_action_server = ActionServer(
            self,
            FollowJointTrajectory,
            '/panda_hand_controller/follow_joint_trajectory',
            execute_callback=self.execute_trajectory_callback,
            goal_callback=self.goal_callback,
            cancel_callback=self.cancel_callback,
            callback_group=action_group,
        )

        self.get_logger().info(
            '✅ Isaac-MoveIt2 Action Bridge Ready (Arm & Gripper)! '
            f'loop={self.execution_loop_hz:.1f}Hz '
            f'position_tol={self.final_position_tolerance:.4f} '
            f'velocity_tol={self.final_velocity_tolerance:.4f} '
            f'settle_dwell={self.final_settle_dwell_sec:.3f}s '
            f'joint_state_freshness={self.joint_state_freshness_timeout_sec:.3f}s '
            f'default_completion_mode={self._completion_mode.value} '
            'velocity_success_source=finite_difference '
            'reported_velocity=diagnostic_only '
            '(implementation defaults are ROS parameters)'
        )
        self.get_logger().info(
            '[Arm Completion Tolerance] '
            'arm_completion_position_tolerance_rad='
            f'{self.final_position_tolerance:.6f} '
            'arm_completion_position_tolerance_deg='
            f'{math.degrees(self.final_position_tolerance):.6f} '
            'arm_contact_position_tolerance_rad='
            f'{self.contact_position_tolerance:.6f} '
            '(maximum individual arm-joint endpoint error)')
        self.get_logger().info(
            '[Timeout Configuration] '
            f'final_settle_timeout_sec={self.final_settle_timeout_sec:.3f} '
            f'contact_settle_timeout_sec={self.contact_settle_timeout_sec:.3f} '
            'gripper_contact_settle_timeout_sec='
            f'{self.gripper_contact_settle_timeout_sec:.3f} '
            f'cancel_hold_timeout_sec={self.cancel_hold_timeout_sec:.3f}')
        self.get_logger().info(
            '[Arm Cancel Brake] '
            'normal_trajectory_speed_unchanged=true '
            'profile=zero_endpoint_acceleration_smooth_stop '
            'velocity_source=joint_state_finite_difference '
            'velocity_fallback=active_command_segment '
            'settle_velocity_source=finite_difference '
            'maximum_deceleration_rad_s2='
            f'{self.cancel_brake_max_deceleration_rad_s2:.3f} '
            'minimum_duration_sec='
            f'{self.cancel_brake_min_duration_sec:.3f}')
        self.get_logger().info(
            '[Completion Parameters] '
            f'strict_position={self.final_position_tolerance:.4f}rad '
            f'strict_finite_difference_velocity={self.final_velocity_tolerance:.4f}rad/s '
            f'strict_dwell={self.final_settle_dwell_sec:.3f}s '
            f'contact_position={self.contact_position_tolerance:.4f}rad '
            f'contact_finite_difference_velocity={self.contact_velocity_tolerance:.4f}rad/s '
            f'contact_dwell={self.contact_settle_dwell_sec:.3f}s '
            'contact_progress_diagnostic_threshold='
            f'{self.contact_min_progress_ratio:.3f} '
            'contact_progress_used_for_success=false '
            'gripper_contact_finger_range='
            f'[{self.gripper_contact_min_finger_position:.4f},'
            f'{self.gripper_contact_max_finger_position:.4f}]m '
            'gripper_contact_finite_difference_velocity='
            f'{self.gripper_contact_velocity_tolerance:.4f}m/s '
            f'gripper_contact_dwell={self.gripper_contact_settle_dwell_sec:.3f}s '
            'gripper_contact_progress_diagnostic_threshold='
            f'{self.gripper_contact_min_progress_ratio:.3f} '
            'gripper_contact_progress_used_for_success=false '
            'gripper_contact_min_closure_delta_m='
            f'{self.gripper_contact_min_closure_delta_m:.4f} '
            'gripper_contact_fully_closed_position_m='
            f'{self.gripper_contact_fully_closed_position_m:.4f} '
            'gripper_contact_max_symmetry_error='
            f'{self.gripper_contact_max_symmetry_error_m:.4f}m '
            'gripper_contact_symmetry_used_for_success=false '
            'gripper_command_joint_allowlist='
            f'{sorted(self.GRIPPER_COMMAND_JOINT_NAMES)} '
            'gripper_actual_joint_names='
            f'{list(self.GRIPPER_ACTUAL_JOINT_NAMES)} '
            f'finite_difference_min_samples={self.finite_difference_min_samples}'
        )

    def _positive_parameter(self, name, default):
        value = float(self.declare_parameter(name, default).value)
        if not math.isfinite(value) or value <= 0.0:
            self.get_logger().warn(
                f"Invalid parameter {name}={value}; using {default}")
            return float(default)
        return value

    def _nonnegative_parameter(self, name, default):
        value = float(self.declare_parameter(name, default).value)
        if not math.isfinite(value) or value < 0.0:
            self.get_logger().warn(
                f"Invalid parameter {name}={value}; using {default}")
            return float(default)
        return value

    def _bounded_parameter(self, name, default, minimum, maximum):
        value = float(self.declare_parameter(name, default).value)
        if (
                not math.isfinite(value)
                or value < minimum
                or value > maximum):
            self.get_logger().warn(
                f"Invalid parameter {name}={value}; using {default}")
            return float(default)
        return value

    def _positive_int_parameter(self, name, default):
        value = self.declare_parameter(name, default).value
        if isinstance(value, bool) or not isinstance(value, int) or value < 2:
            self.get_logger().warn(
                f"Invalid parameter {name}={value}; using {default}")
            return int(default)
        return int(value)

    @staticmethod
    def _goal_key(goal_handle):
        return bytes(goal_handle.goal_id.uuid)

    @staticmethod
    def _duration_sec(duration):
        return duration.sec + duration.nanosec * 1e-9

    @staticmethod
    def _make_result(error_code, error_string):
        result = FollowJointTrajectory.Result()
        result.error_code = error_code
        result.error_string = error_string
        return result

    def _set_execution_state(self, state, goal_key=None):
        with self._execution_state_lock:
            if goal_key is not None and self._active_goal_key != goal_key:
                return False
            self._execution_state = state
            return True

    def _execution_state_snapshot(self):
        with self._execution_state_lock:
            return self._execution_state

    def _set_completion_mode(self, requested_mode, response):
        with self._execution_state_lock:
            previous_mode = self._completion_mode
            execution_state = self._execution_state
            if execution_state != ExecutionState.IDLE:
                response.success = False
                response.message = (
                    f'previous={previous_mode.value} '
                    f'requested={requested_mode.value} '
                    f'execution_state={execution_state.value}')
                return response
            self._completion_mode = requested_mode

        response.success = True
        response.message = (
            f'previous={previous_mode.value} '
            f'new={requested_mode.value} '
            f'execution_state={execution_state.value}')
        if previous_mode != requested_mode:
            self.get_logger().info(
                f'[Execution Mode] {previous_mode.value} -> '
                f'{requested_mode.value}')
        return response

    def set_contact_mode_callback(self, request, response):
        requested_mode = (
            CompletionMode.CONTACT if request.data else CompletionMode.STRICT)
        return self._set_completion_mode(requested_mode, response)

    def set_gripper_contact_mode_callback(self, request, response):
        requested_mode = (
            CompletionMode.GRIPPER_CONTACT
            if request.data else CompletionMode.STRICT)
        return self._set_completion_mode(requested_mode, response)

    def set_retry_residual_compensation_callback(self, request, response):
        """Arm the scoped strict-settle residual for the next arm goal."""
        if not request.data:
            with self._residual_compensation_lock:
                was_armed = self._residual_compensation_armed is not None
                had_session = self._residual_compensation_session is not None
                self._residual_compensation_armed = None
                self._residual_compensation_session = None
                self._strict_settle_residual_candidate = None
            response.success = True
            response.message = (
                f'armed=false previous_armed={str(was_armed).lower()} '
                f'previous_session={str(had_session).lower()}')
            return response

        if self._execution_state_snapshot() != ExecutionState.IDLE:
            response.success = False
            response.message = (
                'residual compensation requires execution_state=IDLE')
            return response

        with self._residual_compensation_lock:
            candidate = self._strict_settle_residual_candidate
            source = 'stable_strict_settle_timeout'
            if candidate is not None:
                self._residual_compensation_session = dict(candidate)
                self._strict_settle_residual_candidate = None
            elif self._residual_compensation_session is not None:
                candidate = dict(self._residual_compensation_session)
                source = 'active_place_stabilization_session'
            else:
                response.success = False
                response.message = (
                    'no stable STRICT_SETTLE_TIMEOUT residual or active session')
                return response
            self._residual_compensation_armed = dict(candidate)

        residual_text = ', '.join(
            f'{name}={candidate[name]:.9f}'
            for name in sorted(candidate))
        self.get_logger().info(
            '[Retry Residual Stabilization] armed one-shot residual '
            f'[{residual_text}]')
        response.success = True
        response.message = f'armed=true source={source}'
        return response

    def _consume_retry_residual_compensation(self, joint_names):
        with self._residual_compensation_lock:
            armed = self._residual_compensation_armed
            self._residual_compensation_armed = None
            if armed is None:
                return None
        if set(joint_names) != self.ARM_JOINT_NAMES:
            self.get_logger().error(
                '[Retry Residual Stabilization] one-shot arm request was '
                'consumed by a non-arm goal and rejected')
            return None
        return [armed[name] for name in joint_names]

    def joint_state_callback(self, msg):
        received_at = time.monotonic()
        malformed_reason = None
        if not msg.name:
            malformed_reason = 'joint state has no names'
        elif len(set(msg.name)) != len(msg.name):
            malformed_reason = 'joint state has duplicate names'
        elif len(msg.position) != len(msg.name):
            malformed_reason = (
                f'joint state position count {len(msg.position)} '
                f'!= name count {len(msg.name)}')
        elif len(msg.velocity) != len(msg.name):
            malformed_reason = (
                f'joint state velocity count {len(msg.velocity)} '
                f'!= name count {len(msg.name)}')
        elif any(not math.isfinite(value) for value in msg.position):
            malformed_reason = 'joint state has non-finite positions'
        elif any(not math.isfinite(value) for value in msg.velocity):
            malformed_reason = 'joint state has non-finite velocities'

        if malformed_reason is not None:
            with self._joint_state_lock:
                should_log = malformed_reason != self._joint_state_error
                self._actual_positions = {}
                self._actual_velocities = {}
                self._joint_state_samples = {}
                self._joint_state_received_monotonic = received_at
                self._joint_state_error = malformed_reason
            if should_log:
                self.get_logger().error(
                    f'INVALID_JOINT_STATE: {malformed_reason}')
            return

        positions = {
            name: msg.position[index]
            for index, name in enumerate(msg.name)
        }
        velocities = {
            name: msg.velocity[index]
            for index, name in enumerate(msg.name)
        }
        with self._joint_state_lock:
            self._actual_positions = positions
            self._actual_velocities = velocities
            for index, name in enumerate(msg.name):
                samples = self._joint_state_samples.setdefault(name, deque())
                _append_recent_joint_sample(
                    samples,
                    received_at,
                    msg.position[index],
                    msg.velocity[index],
                    self.SETTLING_DIAGNOSTIC_WINDOW_SEC,
                )
            self._joint_state_received_monotonic = received_at
            self._joint_state_error = None

    def _actual_snapshot(self, joint_names, require_velocity=True):
        now = time.monotonic()
        with self._joint_state_lock:
            received_at = self._joint_state_received_monotonic
            if received_at is None:
                return None, 'no joint state received'
            if self._joint_state_error is not None:
                return None, self._joint_state_error
            age = now - received_at
            if age > self.joint_state_freshness_timeout_sec:
                return None, f'joint state stale age={age:.3f}s'
            missing_positions = [
                name for name in joint_names
                if name not in self._actual_positions
            ]
            missing_velocities = [
                name for name in joint_names
                if name not in self._actual_velocities
            ]
            if missing_positions:
                return None, f'missing joint positions: {missing_positions}'
            if require_velocity and missing_velocities:
                return None, f'missing joint velocities: {missing_velocities}'
            finite_difference_velocities = []
            finite_difference_ready = True
            for name in joint_names:
                velocity = _finite_difference_velocity_over_window(
                    self._joint_state_samples.get(name, ()),
                    self.CANCEL_VELOCITY_ESTIMATION_WINDOW_SEC,
                    self.finite_difference_min_samples,
                )
                if velocity is None:
                    finite_difference_ready = False
                    break
                finite_difference_velocities.append(velocity)
            return {
                'positions': [self._actual_positions[name] for name in joint_names],
                'velocities': [
                    self._actual_velocities.get(name, 0.0)
                    for name in joint_names
                ],
                'age_sec': age,
                'received_monotonic': received_at,
                'finite_difference_velocities': (
                    finite_difference_velocities
                    if finite_difference_ready else None),
            }, None

    @staticmethod
    def _joint_state_failure_message(snapshot_error):
        if (
                snapshot_error == 'no joint state received'
                or snapshot_error.startswith('joint state stale')):
            return f'JOINT_STATE_STALE: {snapshot_error}'
        if snapshot_error.startswith('joint state') or snapshot_error.startswith(
                'missing joint'):
            return f'JOINT_STATE_INVALID: {snapshot_error}'
        return f'JOINT_STATE_STALE: {snapshot_error}'

    def _publish_command(self, joint_names, positions, velocities=None):
        if velocities is None:
            velocities = [0.0] * len(joint_names)
        with self._command_lock:
            for index, name in enumerate(joint_names):
                self._command_state[name] = float(positions[index])
                self._command_velocity[name] = float(velocities[index])
                if name == 'panda_finger_joint1':
                    self._command_state['panda_finger_joint2'] = float(
                        positions[index])
                    self._command_velocity['panda_finger_joint2'] = float(
                        velocities[index])

            msg = JointState()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.name = list(self._command_state.keys())
            msg.position = [self._command_state[name] for name in msg.name]
            msg.velocity = [self._command_velocity[name] for name in msg.name]
        self.publisher_.publish(msg)
        return tuple(zip(msg.name, msg.position))

    def _publish_feedback(
            self, goal_handle, joint_names, desired_positions,
            desired_velocities):
        snapshot, _ = self._actual_snapshot(
            joint_names, require_velocity=True)
        if snapshot is None:
            return
        feedback = FollowJointTrajectory.Feedback()
        feedback.header.stamp = self.get_clock().now().to_msg()
        feedback.joint_names = list(joint_names)
        feedback.desired = JointTrajectoryPoint()
        feedback.actual = JointTrajectoryPoint()
        feedback.error = JointTrajectoryPoint()
        feedback.desired.positions = list(desired_positions)
        feedback.desired.velocities = list(desired_velocities)
        feedback.actual.positions = list(snapshot['positions'])
        feedback.actual.velocities = list(snapshot['velocities'])
        feedback.error.positions = [
            desired_positions[i] - snapshot['positions'][i]
            for i in range(len(joint_names))
        ]
        feedback.error.velocities = [
            desired_velocities[i] - snapshot['velocities'][i]
            for i in range(len(joint_names))
        ]
        goal_handle.publish_feedback(feedback)

    def goal_callback(self, goal_request):
        trajectory = goal_request.trajectory
        joint_names = list(trajectory.joint_names)
        points = list(trajectory.points)
        validation_error = self._validate_trajectory(joint_names, points)
        if validation_error:
            self.get_logger().error(
                f'📥 Trajectory goal rejected before acceptance: '
                f'{validation_error}')
            return GoalResponse.REJECT
        num_points = len(points)
        state = self._execution_state_snapshot().value
        self.get_logger().info(
            f'📥 Received trajectory with {num_points} points '
            f'(state={state}; accepted goals execute serially)')
        return GoalResponse.ACCEPT

    def cancel_callback(self, goal_handle):
        goal_key = self._goal_key(goal_handle)
        requested_at = time.monotonic()
        with self._execution_state_lock:
            self._cancel_requested_at[goal_key] = requested_at
            if self._active_goal_key == goal_key:
                self._execution_state = ExecutionState.CANCELING
        self.get_logger().warn('🛑 Cancel request accepted')
        return CancelResponse.ACCEPT

    def _cancel_detection_latency(self, goal_key, detected_at):
        with self._execution_state_lock:
            requested_at = self._cancel_requested_at.get(goal_key)
        if requested_at is None:
            return None
        return max(0.0, detected_at - requested_at)

    def _cancel_goal(
            self, goal_handle, joint_names, goal_key,
            commanded_velocities=None):
        detected_at = time.monotonic()
        self._set_execution_state(ExecutionState.CANCELING, goal_key)
        latency = self._cancel_detection_latency(goal_key, detected_at)
        if latency is None:
            self.get_logger().warn('🛑 Cancel detected (latency unavailable)')
        else:
            self.get_logger().warn(
                f'🛑 Cancel detected latency={latency:.4f}s')

        snapshot, snapshot_error = self._actual_snapshot(
            joint_names, require_velocity=False)
        if snapshot is None:
            message = f'CANCEL_HOLD_FAILED: {snapshot_error}'
            self.get_logger().error(f'❌ {message}')
            goal_handle.abort()
            self.get_logger().error('Action final state=ABORTED')
            return self._make_result(
                FollowJointTrajectory.Result.GOAL_TOLERANCE_VIOLATED,
                message,
            )

        is_arm_goal = (
            len(joint_names) == len(self.ARM_JOINT_NAMES)
            and set(joint_names) == self.ARM_JOINT_NAMES
        )
        if is_arm_goal:
            return self._cancel_arm_goal(
                goal_handle,
                joint_names,
                snapshot,
                commanded_velocities,
            )

        hold_positions = list(snapshot['positions'])
        try:
            self._publish_command(
                joint_names, hold_positions, [0.0] * len(joint_names))
        except Exception as exc:
            message = (
                f'CANCEL_HOLD_PUBLISH_FAILED: {type(exc).__name__}: {exc}')
            self.get_logger().error(f'❌ {message}')
            goal_handle.abort()
            self.get_logger().error('Action final state=ABORTED')
            return self._make_result(
                FollowJointTrajectory.Result.GOAL_TOLERANCE_VIOLATED,
                message,
            )
        self.get_logger().warn(
            '🛑 Hold command sent from latest actual joint positions '
            '(zero velocity fields published)')

        deadline = time.monotonic() + self.cancel_hold_timeout_sec
        while time.monotonic() < deadline:
            hold_snapshot, hold_error = self._actual_snapshot(
                joint_names, require_velocity=True)
            if hold_snapshot is None:
                message = f'CANCEL_HOLD_FAILED: {hold_error}'
                self.get_logger().error(f'❌ {message}')
                goal_handle.abort()
                self.get_logger().error('Action final state=ABORTED')
                return self._make_result(
                    FollowJointTrajectory.Result.GOAL_TOLERANCE_VIOLATED,
                    message,
                )
            max_position_error = max(
                abs(hold_positions[i] - hold_snapshot['positions'][i])
                for i in range(len(joint_names))
            )
            max_velocity = max(
                (abs(value) for value in hold_snapshot['velocities']),
                default=0.0,
            )
            if (
                max_position_error <= self.final_position_tolerance
                and max_velocity <= self.final_velocity_tolerance
            ):
                goal_handle.canceled()
                self.get_logger().warn(
                    '🛑 Cancel hold confirmed; action final state=CANCELED')
                return self._make_result(
                    FollowJointTrajectory.Result.SUCCESSFUL,
                    'EXECUTION_CANCELED',
                )
            time.sleep(self._loop_period_sec)

        message = 'CANCEL_HOLD_TIMEOUT'
        self.get_logger().error(f'❌ {message}; action final state=ABORTED')
        goal_handle.abort()
        return self._make_result(
            FollowJointTrajectory.Result.GOAL_TOLERANCE_VIOLATED,
            message,
        )

    def _cancel_arm_goal(
            self, goal_handle, joint_names, snapshot,
            commanded_velocities=None):
        actual_positions_at_cancel = list(snapshot['positions'])
        with self._command_lock:
            start_positions = [
                self._command_state[name] for name in joint_names
            ]
            if commanded_velocities is None:
                command_velocities = [
                    self._command_velocity[name] for name in joint_names
                ]
            else:
                command_velocities = list(commanded_velocities)
        measured_velocities = snapshot.get('finite_difference_velocities')
        if (
                measured_velocities is not None
                and len(measured_velocities) == len(joint_names)
                and all(math.isfinite(value)
                        for value in measured_velocities)):
            start_velocities = list(measured_velocities)
            brake_velocity_source = 'joint_state_finite_difference'
        else:
            start_velocities = command_velocities
            brake_velocity_source = 'active_command_segment_fallback'
        if (
                len(start_positions) != len(joint_names)
                or len(actual_positions_at_cancel) != len(joint_names)
                or len(start_velocities) != len(joint_names)
                or any(not math.isfinite(value)
                       for value in start_positions)
                or any(not math.isfinite(value)
                       for value in actual_positions_at_cancel)
                or any(not math.isfinite(value)
                       for value in start_velocities)):
            return self._abort_goal(
                goal_handle,
                FollowJointTrajectory.Result.GOAL_TOLERANCE_VIOLATED,
                'CANCEL_BRAKE_FAILED: invalid active command velocity',
            )
        maximum_command_actual_gap = max(
            abs(start_positions[index] - actual_positions_at_cancel[index])
            for index in range(len(joint_names))
        )

        try:
            brake_duration = _smooth_stop_duration(
                start_velocities,
                self.cancel_brake_max_deceleration_rad_s2,
                self.cancel_brake_min_duration_sec,
            )
            if brake_duration > 0.0:
                self.get_logger().warn(
                    '[Arm Cancel Brake] started '
                    f'duration={brake_duration:.4f}s '
                    f'velocity_source={brake_velocity_source} '
                    'maximum_command_actual_position_gap='
                    f'{maximum_command_actual_gap:.6f}rad '
                    'maximum_command_velocity='
                    f'{max(abs(value) for value in start_velocities):.6f}rad/s '
                    'maximum_deceleration_limit='
                    f'{self.cancel_brake_max_deceleration_rad_s2:.6f}rad/s^2')
                brake_started_at = time.monotonic()
                while True:
                    elapsed = time.monotonic() - brake_started_at
                    if elapsed >= brake_duration:
                        break
                    positions, velocities = _smooth_stop_sample(
                        start_positions,
                        start_velocities,
                        brake_duration,
                        elapsed,
                    )
                    self._publish_command(
                        joint_names, positions, velocities)
                    time.sleep(self._loop_period_sec)
                hold_positions, _ = _smooth_stop_sample(
                    start_positions,
                    start_velocities,
                    brake_duration,
                    brake_duration,
                )
            else:
                hold_positions = start_positions
            self._publish_command(
                joint_names, hold_positions, [0.0] * len(joint_names))
        except Exception as exc:
            return self._abort_goal(
                goal_handle,
                FollowJointTrajectory.Result.GOAL_TOLERANCE_VIOLATED,
                'CANCEL_BRAKE_PUBLISH_FAILED: '
                f'{type(exc).__name__}: {exc}',
            )

        self.get_logger().warn(
            '[Arm Cancel Brake] completed; repeated final hold started '
            f'brake_duration={brake_duration:.4f}s '
            'velocity_success_source=finite_difference')
        tracker = ConvergenceTracker(
            self.final_position_tolerance,
            self.final_velocity_tolerance,
            self.final_settle_dwell_sec,
        )
        recent_samples = {name: deque() for name in joint_names}
        deadline = time.monotonic() + self.cancel_hold_timeout_sec
        final_target_republish_count = 1
        last_snapshot = None
        last_position_error = math.inf
        last_finite_difference_velocity = math.inf
        mismatch_logged = set()

        while time.monotonic() < deadline:
            try:
                self._publish_command(
                    joint_names,
                    hold_positions,
                    [0.0] * len(joint_names),
                )
                final_target_republish_count += 1
            except Exception as exc:
                return self._abort_goal(
                    goal_handle,
                    FollowJointTrajectory.Result.GOAL_TOLERANCE_VIOLATED,
                    'CANCEL_HOLD_PUBLISH_FAILED: '
                    f'{type(exc).__name__}: {exc}',
                )

            hold_snapshot, hold_error = self._actual_snapshot(
                joint_names, require_velocity=True)
            if hold_snapshot is None:
                return self._abort_goal(
                    goal_handle,
                    FollowJointTrajectory.Result.GOAL_TOLERANCE_VIOLATED,
                    f'CANCEL_HOLD_FAILED: {hold_error}',
                )
            last_snapshot = hold_snapshot
            for index, name in enumerate(joint_names):
                _append_recent_joint_sample(
                    recent_samples[name],
                    hold_snapshot['received_monotonic'],
                    hold_snapshot['positions'][index],
                    hold_snapshot['velocities'][index],
                    self.SETTLING_DIAGNOSTIC_WINDOW_SEC,
                )
            summaries = {
                name: _summarize_joint_samples(recent_samples[name])
                for name in joint_names
            }
            finite_difference_ready = all(
                len(recent_samples[name]) >= self.finite_difference_min_samples
                and summaries[name]['latest_finite_difference_velocity']
                is not None
                for name in joint_names
            )
            finite_difference_velocities = [
                summaries[name]['latest_finite_difference_velocity']
                if finite_difference_ready else math.inf
                for name in joint_names
            ]
            if finite_difference_ready:
                for index, name in enumerate(joint_names):
                    velocity_difference = abs(
                        hold_snapshot['velocities'][index]
                        - finite_difference_velocities[index])
                    if (
                            velocity_difference
                            > self.VELOCITY_SIGNAL_MISMATCH_THRESHOLD
                            and name not in mismatch_logged):
                        mismatch_logged.add(name)
                        self.get_logger().warn(
                            '[Arm Cancel Hold] VELOCITY_SIGNAL_MISMATCH '
                            f'joint={name} '
                            'reported_velocity='
                            f'{hold_snapshot["velocities"][index]:.9f} '
                            'finite_difference_velocity='
                            f'{finite_difference_velocities[index]:.9f} '
                            f'difference={velocity_difference:.9f} '
                            'reported_velocity_used_for_success=false')

            (
                settled,
                last_position_error,
                last_finite_difference_velocity,
            ) = tracker.update(
                time.monotonic(),
                hold_positions,
                hold_snapshot['positions'],
                finite_difference_velocities,
                finite_difference_ready,
            )
            if settled:
                max_reported_velocity = max(
                    (abs(value) for value in hold_snapshot['velocities']),
                    default=0.0,
                )
                goal_handle.canceled()
                self.get_logger().warn(
                    '[Arm Cancel Hold] confirmed '
                    f'max_position_error={last_position_error:.6f} '
                    'max_finite_difference_velocity='
                    f'{last_finite_difference_velocity:.6f} '
                    'max_reported_velocity_diagnostic='
                    f'{max_reported_velocity:.6f} '
                    'final_target_republish_count='
                    f'{final_target_republish_count}; '
                    'action final state=CANCELED')
                return self._make_result(
                    FollowJointTrajectory.Result.SUCCESSFUL,
                    'EXECUTION_CANCELED',
                )
            time.sleep(self._loop_period_sec)

        self.get_logger().error(
            '[Arm Cancel Hold] timeout '
            f'max_position_error={last_position_error:.6f} '
            'max_finite_difference_velocity='
            f'{last_finite_difference_velocity:.6f} '
            f'final_target_republish_count={final_target_republish_count}')
        if last_snapshot is not None:
            for index, name in enumerate(joint_names):
                summary = _summarize_joint_samples(recent_samples[name])
                self.get_logger().error(
                    '[Arm Cancel Hold] joint diagnostic '
                    f'joint={name} '
                    f'target={hold_positions[index]:.9f} '
                    f'latest_actual={last_snapshot["positions"][index]:.9f} '
                    'position_error='
                    f'{hold_positions[index] - last_snapshot["positions"][index]:.9f} '
                    'latest_reported_velocity='
                    f'{last_snapshot["velocities"][index]:.9f} '
                    'recent_max_abs_finite_difference_velocity='
                    f'{_format_optional_float(summary["max_abs_finite_difference_velocity"])} '
                    'recent_position_delta='
                    f'{_format_optional_float(summary["position_delta"])}')
        return self._abort_goal(
            goal_handle,
            FollowJointTrajectory.Result.GOAL_TOLERANCE_VIOLATED,
            'CANCEL_HOLD_TIMEOUT',
        )

    def _abort_goal(self, goal_handle, error_code, message):
        goal_handle.abort()
        self.get_logger().error(
            f'❌ {message}; action final state=ABORTED')
        return self._make_result(error_code, message)

    def _wait_for_final_settle(
            self, goal_handle, joint_names, target_positions, goal_key,
            completion_mode, start_positions,
            gripper_contact_start_positions=None,
            command_target_positions=None):
        self._set_execution_state(ExecutionState.SETTLING, goal_key)
        is_contact = completion_mode == CompletionMode.CONTACT
        is_gripper_contact = (
            completion_mode == CompletionMode.GRIPPER_CONTACT)
        observed_joint_names = (
            list(self.GRIPPER_ACTUAL_JOINT_NAMES)
            if is_gripper_contact else list(joint_names))
        if is_contact:
            log_prefix = 'Contact Settle'
            position_tolerance = self.contact_position_tolerance
            velocity_tolerance = self.contact_velocity_tolerance
            dwell_sec = self.contact_settle_dwell_sec
            timeout_sec = self.contact_settle_timeout_sec
            position_requirement = (
                f'position_tolerance={position_tolerance:.4f}rad')
            velocity_unit = 'rad/s'
        elif is_gripper_contact:
            log_prefix = 'Gripper Contact Settle'
            position_tolerance = math.inf
            velocity_tolerance = self.gripper_contact_velocity_tolerance
            dwell_sec = self.gripper_contact_settle_dwell_sec
            timeout_sec = self.gripper_contact_settle_timeout_sec
            position_requirement = (
                'valid_finger_position_range='
                f'[{self.gripper_contact_min_finger_position:.4f},'
                f'{self.gripper_contact_max_finger_position:.4f}]m '
                'minimum_closure_delta_m='
                f'{self.gripper_contact_min_closure_delta_m:.4f}m '
                'fully_closed_threshold_m='
                f'{self.gripper_contact_fully_closed_position_m:.4f}m '
                'symmetry_diagnostic_reference='
                f'{self.gripper_contact_max_symmetry_error_m:.4f}m '
                'symmetry_used_for_success=false')
            velocity_unit = 'm/s'
        else:
            log_prefix = 'Strict Settle'
            position_tolerance = self.final_position_tolerance
            velocity_tolerance = self.final_velocity_tolerance
            dwell_sec = self.final_settle_dwell_sec
            timeout_sec = self.final_settle_timeout_sec
            position_requirement = (
                f'position_tolerance={position_tolerance:.4f}rad')
            velocity_unit = 'rad/s'
        self.get_logger().info(
            f'[{log_prefix}] started '
            f'{position_requirement} '
            'finite_difference_velocity_tolerance='
            f'{velocity_tolerance:.4f}{velocity_unit} '
            f'min_samples={self.finite_difference_min_samples} '
            f'dwell={dwell_sec:.3f}s timeout={timeout_sec:.3f}s')
        tracker = ConvergenceTracker(
            position_tolerance,
            velocity_tolerance,
            dwell_sec,
        )
        deadline = time.monotonic() + timeout_sec
        last_position_error = math.inf
        last_finite_difference_velocity = math.inf
        last_progress_ratio = None
        last_snapshot = None
        zero_velocities = [0.0] * len(joint_names)
        recent_samples = {name: deque() for name in observed_joint_names}
        final_target_republish_count = 0
        mismatch_logged = set()
        latest_transient_snapshot_error = None
        transient_snapshot_gap_logged = False
        gripper_position_range_ok = False
        gripper_symmetry_error = None
        last_gripper_evaluation = None
        settle_command_positions = (
            list(command_target_positions)
            if command_target_positions is not None
            else list(target_positions))
        gripper_position_stability_tolerance_m = (
            self.gripper_contact_velocity_tolerance
            * self.SETTLING_DIAGNOSTIC_WINDOW_SEC)
        if is_gripper_contact:
            self.get_logger().info(
                '[Gripper Contact Settle] '
                'recent_position_delta_tolerance_m='
                f'{gripper_position_stability_tolerance_m:.9f} '
                'progress_ratio_used_for_success=false')

        if is_gripper_contact and (
                gripper_contact_start_positions is None
                or len(gripper_contact_start_positions) != 2
                or any(not math.isfinite(value)
                       for value in gripper_contact_start_positions)):
            return self._abort_goal(
                goal_handle,
                FollowJointTrajectory.Result.INVALID_GOAL,
                'GRIPPER_CONTACT_START_STATE_INVALID',
            )

        while time.monotonic() < deadline:
            if goal_handle.is_cancel_requested:
                return self._cancel_goal(goal_handle, joint_names, goal_key)
            published_mapping = self._publish_command(
                joint_names, settle_command_positions, zero_velocities)
            final_target_republish_count += 1
            if final_target_republish_count == 1:
                mapping_text = ', '.join(
                    f'{name}={position:.9f}'
                    for name, position in published_mapping)
                self.get_logger().debug(
                    f'[{log_prefix}] final /joint_commands mapping '
                    f'{mapping_text}')
                if command_target_positions is not None:
                    nominal_text = ', '.join(
                        f'{name}={target_positions[index]:.9f}'
                        for index, name in enumerate(joint_names))
                    self.get_logger().info(
                        '[Retry Residual Stabilization] settle command differs '
                        'from nominal success target; nominal_target=['
                        f'{nominal_text}]')
            now = time.monotonic()
            snapshot, snapshot_error = self._actual_snapshot(
                observed_joint_names, require_velocity=True)
            if snapshot is None:
                transient_snapshot_gap = (
                    snapshot_error == 'no joint state received'
                    or (
                        snapshot_error is not None
                        and snapshot_error.startswith('joint state stale'))
                )
                if transient_snapshot_gap:
                    tracker.within_since = None
                    latest_transient_snapshot_error = snapshot_error
                    if not transient_snapshot_gap_logged:
                        transient_snapshot_gap_logged = True
                        self.get_logger().warn(
                            f'[{log_prefix}] transient feedback gap; '
                            'waiting for fresh joint state within the existing '
                            f'settle deadline detail={snapshot_error}')
                    time.sleep(self._loop_period_sec)
                    continue
                if (
                        is_gripper_contact
                        and snapshot_error is not None
                        and snapshot_error.startswith('missing joint')):
                    failure_message = (
                        'GRIPPER_ACTUAL_JOINT_STATE_MISSING: '
                        f'required={observed_joint_names} '
                        f'detail={snapshot_error}')
                else:
                    failure_message = self._joint_state_failure_message(
                        snapshot_error)
                return self._abort_goal(
                    goal_handle,
                    FollowJointTrajectory.Result.GOAL_TOLERANCE_VIOLATED,
                    failure_message,
                )
            latest_transient_snapshot_error = None
            last_snapshot = snapshot
            observed_positions = dict(zip(
                observed_joint_names, snapshot['positions']))
            command_actual_positions = [
                observed_positions[name] for name in joint_names]
            for index, name in enumerate(observed_joint_names):
                _append_recent_joint_sample(
                    recent_samples[name],
                    snapshot['received_monotonic'],
                    snapshot['positions'][index],
                    snapshot['velocities'][index],
                    self.SETTLING_DIAGNOSTIC_WINDOW_SEC,
                )

            summaries = {
                name: _summarize_joint_samples(recent_samples[name])
                for name in observed_joint_names
            }
            finite_difference_ready = all(
                len(recent_samples[name]) >= self.finite_difference_min_samples
                and summaries[name]['latest_finite_difference_velocity']
                is not None
                for name in observed_joint_names
            )
            finite_difference_velocities = [
                summaries[name]['latest_finite_difference_velocity']
                if finite_difference_ready else math.inf
                for name in observed_joint_names
            ]
            last_progress_ratio = _joint_progress_ratio(
                start_positions, target_positions, command_actual_positions)
            gripper_position_range_ok = (
                not is_gripper_contact
                or all(
                    self.gripper_contact_min_finger_position <= position
                    <= self.gripper_contact_max_finger_position
                    for position in snapshot['positions']
                )
            )
            if is_gripper_contact:
                gripper_symmetry_error = abs(
                    observed_positions[self.GRIPPER_ACTUAL_JOINT_NAMES[0]]
                    - observed_positions[self.GRIPPER_ACTUAL_JOINT_NAMES[1]])
                recent_position_deltas = [
                    summaries[name]['position_delta']
                    for name in observed_joint_names
                ]
                last_gripper_evaluation = _evaluate_gripper_contact_state(
                    gripper_contact_start_positions,
                    snapshot['positions'],
                    finite_difference_velocities
                    if finite_difference_ready else None,
                    recent_position_deltas
                    if finite_difference_ready else None,
                    self.gripper_contact_min_closure_delta_m,
                    self.gripper_contact_fully_closed_position_m,
                    self.gripper_contact_min_finger_position,
                    self.gripper_contact_max_finger_position,
                    self.gripper_contact_max_symmetry_error_m,
                    self.gripper_contact_velocity_tolerance,
                    gripper_position_stability_tolerance_m,
                )

            if finite_difference_ready:
                for index, name in enumerate(observed_joint_names):
                    finite_difference_velocity = (
                        finite_difference_velocities[index])
                    velocity_difference = abs(
                        snapshot['velocities'][index]
                        - finite_difference_velocity)
                    if (
                            velocity_difference
                            > self.VELOCITY_SIGNAL_MISMATCH_THRESHOLD
                            and name not in mismatch_logged):
                        mismatch_logged.add(name)
                        self.get_logger().warn(
                            f'[{log_prefix}] VELOCITY_SIGNAL_MISMATCH '
                            f'joint={name} '
                            f'reported_velocity={snapshot["velocities"][index]:.9f} '
                            'finite_difference_velocity='
                            f'{finite_difference_velocity:.9f} '
                            f'difference={velocity_difference:.9f} '
                            'threshold='
                            f'{self.VELOCITY_SIGNAL_MISMATCH_THRESHOLD:.9f}')

            settled, last_position_error, last_finite_difference_velocity = (
                tracker.update(
                    now,
                    target_positions,
                    command_actual_positions,
                    finite_difference_velocities,
                    finite_difference_ready
                    and gripper_position_range_ok
                    and (
                        not is_gripper_contact
                        or last_gripper_evaluation['settle_candidate']
                    ),
                )
            )
            if settled:
                max_reported_velocity = max(
                    (abs(value) for value in snapshot['velocities']),
                    default=0.0,
                )
                self.get_logger().info(
                    f'[{log_prefix}] completed '
                    f'progress_ratio={_format_optional_float(last_progress_ratio)} '
                    f'max_position_error={last_position_error:.6f} '
                    'max_finite_difference_velocity='
                    f'{last_finite_difference_velocity:.6f} '
                    'max_reported_velocity_diagnostic='
                    f'{max_reported_velocity:.6f} '
                    'final_target_republish_count='
                    f'{final_target_republish_count}')
                if is_gripper_contact:
                    finger_positions = ', '.join(
                        f'{name}={snapshot["positions"][index]:.9f}'
                        for index, name in enumerate(observed_joint_names))
                    estimated_grasp_width = sum(snapshot['positions'])
                    self.get_logger().info(
                        '[Gripper Contact Settle] completed '
                        'contact_settled=true '
                        f'actual_finger_positions=[{finger_positions}] '
                        'start_opening_width_m='
                        f'{last_gripper_evaluation["start_opening_width_m"]:.9f} '
                        'final_opening_width_m='
                        f'{last_gripper_evaluation["final_opening_width_m"]:.9f} '
                        'closure_delta_m='
                        f'{last_gripper_evaluation["closure_delta_m"]:.9f} '
                        'minimum_closure_delta_m='
                        f'{self.gripper_contact_min_closure_delta_m:.9f} '
                        'fully_closed='
                        f'{str(last_gripper_evaluation["fully_closed"]).lower()} '
                        'estimated_grasp_width_m='
                        f'{estimated_grasp_width:.9f} '
                        'finger_symmetry_error_m='
                        f'{gripper_symmetry_error:.9f} '
                        'symmetry_used_for_success=false '
                        'progress_ratio='
                        f'{_format_optional_float(last_progress_ratio)} '
                        'progress_ratio_used_for_success=false '
                        'max_finite_difference_velocity='
                        f'{last_finite_difference_velocity:.9f} '
                        'max_recent_position_delta_m='
                        f'{last_gripper_evaluation["max_recent_position_delta_m"]:.9f} '
                        'final_target_republish_count='
                        f'{final_target_republish_count} '
                        'action=SUCCEEDED')
                goal_handle.succeed()
                self.get_logger().info('Action final state=SUCCEEDED')
                return self._make_result(
                    FollowJointTrajectory.Result.SUCCESSFUL,
                    'GRIPPER_CONTACT_SETTLED'
                    if is_gripper_contact else 'SUCCESS',
                )
            time.sleep(self._loop_period_sec)

        if latest_transient_snapshot_error is not None:
            return self._abort_goal(
                goal_handle,
                FollowJointTrajectory.Result.GOAL_TOLERANCE_VIOLATED,
                self._joint_state_failure_message(
                    latest_transient_snapshot_error),
            )

        self.get_logger().error(
            f'[{log_prefix}] timeout '
            f'progress_ratio={_format_optional_float(last_progress_ratio)} '
            f'max_position_error={last_position_error:.6f} '
            'max_finite_difference_velocity='
            f'{last_finite_difference_velocity:.6f}')
        if last_snapshot is not None:
            target_by_name = dict(zip(joint_names, target_positions))
            for index, name in enumerate(observed_joint_names):
                target = target_by_name.get(name)
                actual = last_snapshot['positions'][index]
                position_error = (
                    target - actual if target is not None else None)
                actual_velocity = last_snapshot['velocities'][index]
                summary = _summarize_joint_samples(recent_samples[name])
                self.get_logger().error(
                    f'[{log_prefix}] joint diagnostic '
                    f'joint={name} '
                    f'target={_format_optional_float(target)} '
                    f'latest_actual={actual:.9f} '
                    'position_error='
                    f'{_format_optional_float(position_error)} '
                    f'latest_reported_velocity={actual_velocity:.9f} '
                    'recent_mean_abs_reported_velocity='
                    f'{_format_optional_float(summary["mean_abs_reported_velocity"])} '
                    'recent_max_abs_reported_velocity='
                    f'{_format_optional_float(summary["max_abs_reported_velocity"])} '
                    'recent_mean_abs_finite_difference_velocity='
                    f'{_format_optional_float(summary["mean_abs_finite_difference_velocity"])} '
                    'recent_max_abs_finite_difference_velocity='
                    f'{_format_optional_float(summary["max_abs_finite_difference_velocity"])} '
                    'recent_position_delta='
                    f'{_format_optional_float(summary["position_delta"])} '
                    f'progress_ratio={_format_optional_float(last_progress_ratio)} '
                    'finger_symmetry_error_m='
                    f'{_format_optional_float(gripper_symmetry_error)} '
                    'final_target_republish_count='
                    f'{final_target_republish_count}')

        if is_gripper_contact:
            timeout_reason = (
                last_gripper_evaluation['reason']
                if last_gripper_evaluation is not None
                and not last_gripper_evaluation['settle_candidate']
                else 'GRIPPER_CONTACT_SETTLE_TIMEOUT')
            if timeout_reason == 'GRIPPER_CONTACT_SETTLE_NOT_READY':
                timeout_reason = 'GRIPPER_CONTACT_SETTLE_TIMEOUT'
            if last_gripper_evaluation is not None:
                self.get_logger().error(
                    '[Gripper Contact Settle] failed '
                    f'reason={timeout_reason} '
                    'start_opening_width_m='
                    f'{last_gripper_evaluation["start_opening_width_m"]:.9f} '
                    'final_opening_width_m='
                    f'{last_gripper_evaluation["final_opening_width_m"]:.9f} '
                    'closure_delta_m='
                    f'{last_gripper_evaluation["closure_delta_m"]:.9f} '
                    'fully_closed='
                    f'{str(last_gripper_evaluation["fully_closed"]).lower()} '
                    'position_range_ok='
                    f'{str(last_gripper_evaluation["position_range_ok"]).lower()} '
                    'symmetry_ok='
                    f'{str(last_gripper_evaluation["symmetry_ok"]).lower()} '
                    'symmetry_used_for_success=false '
                    'finite_difference_stable='
                    f'{str(last_gripper_evaluation["finite_difference_stable"]).lower()} '
                    'position_stable='
                    f'{str(last_gripper_evaluation["position_stable"]).lower()} '
                    'progress_ratio='
                    f'{_format_optional_float(last_progress_ratio)} '
                    'progress_ratio_used_for_success=false')
        elif not is_contact:
            timeout_reason = 'STRICT_SETTLE_TIMEOUT'
        elif last_position_error > self.contact_position_tolerance:
            timeout_reason = 'CONTACT_POSITION_ERROR_TOO_LARGE'
        else:
            timeout_reason = 'CONTACT_SETTLE_TIMEOUT'

        if (
                timeout_reason == 'STRICT_SETTLE_TIMEOUT'
                and set(joint_names) == self.ARM_JOINT_NAMES
                and last_snapshot is not None
                and finite_difference_ready):
            stable_residual = all(
                summaries[name]['max_abs_finite_difference_velocity']
                is not None
                and summaries[name]['max_abs_finite_difference_velocity']
                <= self.final_velocity_tolerance
                for name in joint_names
            )
            residual = {
                name: target_positions[index]
                - last_snapshot['positions'][index]
                for index, name in enumerate(joint_names)
            }
            requires_correction = any(
                abs(value) > self.final_position_tolerance
                for value in residual.values())
            with self._residual_compensation_lock:
                self._strict_settle_residual_candidate = (
                    residual if stable_residual and requires_correction
                    else None)
            self.get_logger().info(
                '[Retry Residual Stabilization] candidate '
                f'stable={str(stable_residual).lower()} '
                f'requires_correction={str(requires_correction).lower()} '
                'stored='
                f'{str(stable_residual and requires_correction).lower()}')
        return self._abort_goal(
            goal_handle,
            FollowJointTrajectory.Result.GOAL_TOLERANCE_VIOLATED,
            timeout_reason,
        )

    def _validate_trajectory(self, joint_names, points):
        if not joint_names:
            return 'trajectory has no joint names'
        if not points:
            return 'trajectory has no points'
        if len(set(joint_names)) != len(joint_names):
            return 'trajectory has duplicate joint names'
        unknown_joints = [
            name for name in joint_names if name not in self._command_state
        ]
        if unknown_joints:
            return f'unknown joints: {unknown_joints}'
        joint_set = set(joint_names)
        is_arm_goal = (
            len(joint_names) == len(self.ARM_JOINT_NAMES)
            and joint_set == self.ARM_JOINT_NAMES
        )
        is_gripper_goal = _is_gripper_command_goal(
            joint_names,
            self.GRIPPER_COMMAND_JOINT_NAMES,
            self.ARM_JOINT_NAMES,
        )
        if not is_arm_goal and not is_gripper_goal:
            return 'trajectory has unsupported mixed or partial joint set'
        previous_time = 0.0
        for index, point in enumerate(points):
            if len(point.positions) != len(joint_names):
                return (
                    f'point {index} position count {len(point.positions)} '
                    f'!= joint count {len(joint_names)}')
            point_time = self._duration_sec(point.time_from_start)
            if not math.isfinite(point_time) or point_time < previous_time:
                return f'point {index} has invalid time_from_start={point_time}'
            if any(not math.isfinite(value) for value in point.positions):
                return f'point {index} has non-finite positions'
            for joint_name, position in zip(joint_names, point.positions):
                lower, upper = self.JOINT_POSITION_LIMITS[joint_name]
                tolerance = self.JOINT_LIMIT_TOLERANCE
                if position < lower - tolerance or position > upper + tolerance:
                    return (
                        f'point {index} joint {joint_name} position={position} '
                        f'outside hard limits [{lower}, {upper}]')
            for field_name in ('velocities', 'accelerations', 'effort'):
                values = list(getattr(point, field_name, []))
                if not values:
                    continue
                if len(values) != len(joint_names):
                    return (
                        f'point {index} {field_name} count {len(values)} '
                        f'!= joint count {len(joint_names)}')
                if any(not math.isfinite(value) for value in values):
                    return f'point {index} has non-finite {field_name}'
                if field_name == 'velocities':
                    tolerance = self.JOINT_LIMIT_TOLERANCE
                    for joint_name, velocity in zip(joint_names, values):
                        limit = self.JOINT_VELOCITY_LIMITS[joint_name]
                        if abs(velocity) > limit + tolerance:
                            return (
                                f'point {index} joint {joint_name} '
                                f'velocity={velocity} exceeds hard limit '
                                f'{limit}')
            previous_time = point_time
        return None

    def _validate_residual_compensated_trajectory(
            self, joint_names, points, start_positions, residual):
        if residual is None:
            return None
        if (
                len(residual) != len(joint_names)
                or len(start_positions) != len(joint_names)
                or any(not math.isfinite(value) for value in residual)):
            return 'invalid retry residual compensation'
        total_duration = self._duration_sec(points[-1].time_from_start)
        if not math.isfinite(total_duration) or total_duration <= 0.0:
            return 'retry residual compensation requires positive duration'

        previous_time = 0.0
        previous_command = list(start_positions)
        for index, point in enumerate(points):
            point_time = self._duration_sec(point.time_from_start)
            scale = point_time / total_duration
            command_positions = _apply_residual_compensation(
                list(point.positions), residual, scale)
            for joint_name, position in zip(joint_names, command_positions):
                lower, upper = self.JOINT_POSITION_LIMITS[joint_name]
                tolerance = self.JOINT_LIMIT_TOLERANCE
                if position < lower - tolerance or position > upper + tolerance:
                    return (
                        'retry residual compensation point '
                        f'{index} joint {joint_name} position={position} '
                        f'outside hard limits [{lower}, {upper}]')
            segment_duration = point_time - previous_time
            if segment_duration > 0.0:
                for joint_index, joint_name in enumerate(joint_names):
                    velocity = (
                        command_positions[joint_index]
                        - previous_command[joint_index]
                    ) / segment_duration
                    limit = self.JOINT_VELOCITY_LIMITS[joint_name]
                    if abs(velocity) > limit + self.JOINT_LIMIT_TOLERANCE:
                        return (
                            'retry residual compensation point '
                            f'{index} joint {joint_name} velocity={velocity} '
                            f'exceeds hard limit {limit}')
            previous_time = point_time
            previous_command = command_positions
        return None

    async def execute_trajectory_callback(self, goal_handle):
        goal_key = self._goal_key(goal_handle)
        acquired = False
        try:
            while not acquired:
                if goal_handle.is_cancel_requested:
                    goal_handle.canceled()
                    self.get_logger().warn(
                        'Queued goal canceled before execution; '
                        'action final state=CANCELED')
                    return self._make_result(
                        FollowJointTrajectory.Result.SUCCESSFUL,
                        'EXECUTION_CANCELED_BEFORE_START',
                    )
                acquired = self._execution_gate.acquire(
                    timeout=self._loop_period_sec)

            with self._execution_state_lock:
                self._active_goal_key = goal_key
                self._execution_state = ExecutionState.EXECUTING
                requested_completion_mode = self._completion_mode

            trajectory = goal_handle.request.trajectory
            joint_names = list(trajectory.joint_names)
            points = list(trajectory.points)
            is_arm_goal = (
                len(joint_names) == len(self.ARM_JOINT_NAMES)
                and set(joint_names) == self.ARM_JOINT_NAMES
            )
            is_gripper_goal = _is_gripper_command_goal(
                joint_names,
                self.GRIPPER_COMMAND_JOINT_NAMES,
                self.ARM_JOINT_NAMES,
            )
            completion_mode = requested_completion_mode
            invalid_gripper_contact_goal = (
                completion_mode == CompletionMode.GRIPPER_CONTACT
                and not is_gripper_goal)
            if completion_mode == CompletionMode.CONTACT and not is_arm_goal:
                completion_mode = CompletionMode.STRICT
                self.get_logger().warn(
                    '[Execution Mode] CONTACT requested for non-arm goal; '
                    'forcing STRICT for this goal')
            validation_error = self._validate_trajectory(joint_names, points)
            if validation_error:
                error_code = (
                    FollowJointTrajectory.Result.INVALID_JOINTS
                    if validation_error.startswith('unknown joints')
                    else FollowJointTrajectory.Result.INVALID_GOAL
                )
                return self._abort_goal(
                    goal_handle, error_code, validation_error)
            if invalid_gripper_contact_goal:
                message = (
                    'INVALID_GRIPPER_CONTACT_GOAL: '
                    f'joints={joint_names} supported='
                    f'{sorted(self.GRIPPER_COMMAND_JOINT_NAMES)}')
                self.get_logger().error(
                    '[Execution Mode] GRIPPER_CONTACT rejected unsupported '
                    f'command goal: {message}')
                return self._abort_goal(
                    goal_handle,
                    FollowJointTrajectory.Result.INVALID_JOINTS,
                    message,
                )

            start_snapshot, start_error = self._actual_snapshot(
                joint_names, require_velocity=True)
            if start_snapshot is None:
                return self._abort_goal(
                    goal_handle,
                    FollowJointTrajectory.Result.INVALID_GOAL,
                    self._joint_state_failure_message(start_error),
                )

            residual_compensation = (
                self._consume_retry_residual_compensation(joint_names)
                if is_arm_goal else None)
            residual_validation_error = (
                self._validate_residual_compensated_trajectory(
                    joint_names,
                    points,
                    list(start_snapshot['positions']),
                    residual_compensation,
                )
            )
            if residual_validation_error is not None:
                return self._abort_goal(
                    goal_handle,
                    FollowJointTrajectory.Result.INVALID_GOAL,
                    residual_validation_error,
                )
            if residual_compensation is not None:
                residual_text = ', '.join(
                    f'{name}={residual_compensation[index]:.9f}'
                    for index, name in enumerate(joint_names))
                self.get_logger().info(
                    '[Retry Residual Stabilization] applying one-shot '
                    'feed-forward while preserving nominal settle target '
                    f'[{residual_text}]')

            if (
                    completion_mode == CompletionMode.GRIPPER_CONTACT
                    and not _is_closing_goal(
                        start_snapshot['positions'],
                        list(points[-1].positions),
                    )):
                completion_mode = CompletionMode.STRICT
                self.get_logger().warn(
                    '[Execution Mode] GRIPPER_CONTACT requested for a non-closing '
                    'gripper goal; forcing STRICT for this goal')
            gripper_contact_start_positions = None
            if completion_mode == CompletionMode.GRIPPER_CONTACT:
                gripper_start_snapshot, gripper_start_error = (
                    self._actual_snapshot(
                        self.GRIPPER_ACTUAL_JOINT_NAMES,
                        require_velocity=True,
                    )
                )
                if gripper_start_snapshot is None:
                    return self._abort_goal(
                        goal_handle,
                        FollowJointTrajectory.Result.INVALID_GOAL,
                        'GRIPPER_CONTACT_START_STATE_INVALID: '
                        f'{gripper_start_error}',
                    )
                gripper_contact_start_positions = list(
                    gripper_start_snapshot['positions'])
                if any(not math.isfinite(value)
                       for value in gripper_contact_start_positions):
                    return self._abort_goal(
                        goal_handle,
                        FollowJointTrajectory.Result.INVALID_GOAL,
                        'GRIPPER_CONTACT_START_STATE_INVALID: non-finite '
                        'actual finger position',
                    )
                target_by_name = dict(zip(
                    joint_names, list(points[-1].positions)))
                self.get_logger().info(
                    '[Gripper Contact Start] '
                    'start_finger1_m='
                    f'{gripper_contact_start_positions[0]:.9f} '
                    'start_finger2_m='
                    f'{gripper_contact_start_positions[1]:.9f} '
                    'start_opening_width_m='
                    f'{sum(gripper_contact_start_positions):.9f} '
                    'target_finger1_m='
                    f'{_format_optional_float(target_by_name.get(self.GRIPPER_ACTUAL_JOINT_NAMES[0]))} '
                    'minimum_closure_delta_m='
                    f'{self.gripper_contact_min_closure_delta_m:.9f} '
                    'fully_closed_threshold_m='
                    f'{self.gripper_contact_fully_closed_position_m:.9f}')
            goal_classification = (
                'arm' if is_arm_goal
                else 'gripper' if is_gripper_goal
                else 'hand/other')
            self.get_logger().info(
                f'🚀 Goal started joints={joint_names} '
                f'classification={goal_classification} '
                f'mode_snapshot={completion_mode.value} '
                f'points={len(points)} segments={len(points)} '
                f'loop={self.execution_loop_hz:.1f}Hz')

            trajectory_start = time.monotonic()
            trajectory_duration = self._duration_sec(
                points[-1].time_from_start)
            segment_start_time = 0.0
            segment_start_positions = list(start_snapshot['positions'])
            next_feedback_time = trajectory_start

            for point_index, point in enumerate(points):
                segment_end_time = self._duration_sec(point.time_from_start)
                segment_duration = segment_end_time - segment_start_time
                segment_end_positions = list(point.positions)
                if segment_duration > 0.0:
                    segment_velocities = [
                        (segment_end_positions[i] - segment_start_positions[i])
                        / segment_duration
                        for i in range(len(joint_names))
                    ]
                else:
                    segment_velocities = [0.0] * len(joint_names)

                while time.monotonic() - trajectory_start < segment_end_time:
                    if goal_handle.is_cancel_requested:
                        return self._cancel_goal(
                            goal_handle,
                            joint_names,
                            goal_key,
                            segment_velocities,
                        )
                    elapsed = time.monotonic() - trajectory_start
                    alpha = (
                        (elapsed - segment_start_time) / segment_duration
                        if segment_duration > 0.0 else 1.0
                    )
                    desired_positions = interpolate_positions(
                        segment_start_positions,
                        segment_end_positions,
                        alpha,
                    )
                    command_positions = (
                        _apply_residual_compensation(
                            desired_positions,
                            residual_compensation,
                            elapsed / trajectory_duration,
                        )
                        if residual_compensation is not None
                        else desired_positions)
                    command_velocities = (
                        [
                            segment_velocities[index]
                            + residual_compensation[index]
                            / trajectory_duration
                            for index in range(len(joint_names))
                        ]
                        if residual_compensation is not None
                        else segment_velocities)
                    self._publish_command(
                        joint_names,
                        command_positions,
                        command_velocities,
                    )
                    now = time.monotonic()
                    if now >= next_feedback_time:
                        self._publish_feedback(
                            goal_handle,
                            joint_names,
                            desired_positions,
                            segment_velocities,
                        )
                        next_feedback_time = now + self._feedback_period_sec
                    remaining = (
                        segment_end_time
                        - (time.monotonic() - trajectory_start)
                    )
                    if remaining > 0.0:
                        time.sleep(min(self._loop_period_sec, remaining))

                if goal_handle.is_cancel_requested:
                    return self._cancel_goal(
                        goal_handle,
                        joint_names,
                        goal_key,
                        segment_velocities,
                    )

                endpoint_velocities = (
                    list(point.velocities)
                    if len(point.velocities) == len(joint_names)
                    else segment_velocities
                )
                endpoint_command_positions = (
                    _apply_residual_compensation(
                        segment_end_positions,
                        residual_compensation,
                        segment_end_time / trajectory_duration,
                    )
                    if residual_compensation is not None
                    else segment_end_positions)
                endpoint_command_velocities = (
                    [
                        endpoint_velocities[index]
                        + residual_compensation[index]
                        / trajectory_duration
                        for index in range(len(joint_names))
                    ]
                    if residual_compensation is not None
                    else endpoint_velocities)
                self._publish_command(
                    joint_names,
                    endpoint_command_positions,
                    endpoint_command_velocities,
                )
                self._publish_feedback(
                    goal_handle,
                    joint_names,
                    segment_end_positions,
                    endpoint_velocities,
                )
                segment_start_time = segment_end_time
                segment_start_positions = segment_end_positions

            return self._wait_for_final_settle(
                goal_handle,
                joint_names,
                list(points[-1].positions),
                goal_key,
                completion_mode,
                list(start_snapshot['positions']),
                gripper_contact_start_positions,
                (
                    _apply_residual_compensation(
                        list(points[-1].positions),
                        residual_compensation,
                        1.0,
                    )
                    if residual_compensation is not None
                    else None
                ),
            )
        except Exception as exc:
            self.get_logger().error(
                f'Unexpected trajectory execution error: {exc}')
            if goal_handle.is_active:
                goal_handle.abort()
            return self._make_result(
                FollowJointTrajectory.Result.INVALID_GOAL,
                f'CONTROL_FAILED: {type(exc).__name__}: {exc}',
            )
        finally:
            mode_reset_from = None
            with self._execution_state_lock:
                self._cancel_requested_at.pop(goal_key, None)
                if self._active_goal_key == goal_key:
                    self._active_goal_key = None
                    self._execution_state = ExecutionState.IDLE
                    if self._completion_mode != CompletionMode.STRICT:
                        mode_reset_from = self._completion_mode
                        self._completion_mode = CompletionMode.STRICT
            if mode_reset_from is not None:
                self.get_logger().info(
                    f'[Execution Mode] {mode_reset_from.value} -> STRICT '
                    '(goal finalization reset)')
            if acquired:
                self._execution_gate.release()


def main():
    rclpy.init()
    executor = MultiThreadedExecutor()
    bridge = IsaacMoveItBridge()

    try:
        rclpy.spin(bridge, executor=executor)
    except KeyboardInterrupt:
        pass
    finally:
        bridge.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
