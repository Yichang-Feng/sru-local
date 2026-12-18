"""Unit tests for VLN base-frame goal handling in the SRU navigation node.

These tests exercise the goal-interpretation and stale-goal watchdog logic
without constructing the ROS node (and therefore without ONNX/camera/odom).

Run with the ROS 2 Humble Python, e.g.:

    source /opt/ros/humble/setup.bash
    python3 -m pytest test/test_vln_goal_logic.py -q
"""

import math
import os
import sys
import time
import types

import numpy as np
import pytest

pytest.importorskip('rclpy')
pytest.importorskip('geometry_msgs')

# The node module imports onnxruntime at top level; stub it before import so
# the logic can be tested on machines with the ROS runtime only.
if 'onnxruntime' not in sys.modules:
    ort = types.ModuleType('onnxruntime')
    ort.InferenceSession = object
    ort.get_available_providers = lambda: []
    ort.SessionOptions = object
    ort.GraphOptimizationLevel = types.SimpleNamespace(ORT_ENABLE_ALL=0)
    sys.modules['onnxruntime'] = ort

PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PACKAGE_ROOT not in sys.path:
    sys.path.insert(0, PACKAGE_ROOT)

from geometry_msgs.msg import PoseStamped  # noqa: E402
from rl_nav_controller.rl_nav_controller import NavigationPolicyNode, NavState  # noqa: E402


class _Logger:
    def __init__(self):
        self.lines = []

    def info(self, msg, **kwargs):
        self.lines.append(('info', msg))

    def warn(self, msg, **kwargs):
        self.lines.append(('warn', msg))

    def error(self, msg, **kwargs):
        self.lines.append(('error', msg))


class _Tracker:
    def clear(self):
        pass


class _BlockedDetector:
    def reset(self, *args, **kwargs):
        pass


def make_node(yaw=math.pi / 2.0):
    """Bare node instance with only the attributes used by the goal path."""
    node = object.__new__(NavigationPolicyNode)
    node.logger = _Logger()
    node.get_logger = lambda: node.logger
    node.goal_frame_mode = 'auto'
    node.base_frame_ids = {'base', 'base_link', 'base_footprint', 'body', 'imu'}
    node.goal_stream_timeout = 0.0
    node.base_goal_max_distance = 5.0
    node.base_goal_arrive_threshold = 0.10
    node.goal_arrive_mode = 'internal'
    node.arrive_goal_threshold = 0.45
    node.arrive_heading_threshold = 0.1745
    node.model = types.SimpleNamespace(has_heading=False)

    node.robot_pos_w = [2.0, 3.0, 0.3]
    node.robot_orientation_w = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
    node.robot_odom_time = 10.0
    node.map_frame_id = 'world'

    node.target_pos_w = None
    node.target_yaw_w = None
    node.last_target_pos = None
    node.goal_is_relative = False
    node.last_goal_rx_time = None
    node.user_pause_latched = False

    node.path_tracker = _Tracker()
    node.blocked_detector = _BlockedDetector()
    node.is_aligning_heading = False
    node.heading_align_target_yaw = None
    node.heading_align_terminal_pos = None
    node.heading_align_start_time = None
    node.heading_align_stable_count = 0

    node.near_goal_align_enable = True
    node.near_goal_align_radius = 0.30
    node.near_goal_align_exit_radius = 0.35
    node.near_goal_align_tol = 0.15
    node.near_goal_align_update_deadband = 0.10
    node.near_goal_align_timeout = 10.0
    node.near_goal_align_active = False
    node.near_goal_align_target_yaw = None
    node.near_goal_align_start_time = None
    node.near_goal_align_stable_count = 0
    node.near_goal_align_done = False
    node.near_goal_align_timed_out = False

    node.terminal_heading_kp = 1.2
    node.terminal_heading_deadband = 0.12
    node.terminal_heading_min_vel = 0.15
    node.terminal_heading_max_vel = 0.45
    node.terminal_heading_timeout = 5.0
    node.terminal_heading_stable_frames = 2

    node.control_frequency = 5.0
    node.soft_start_enable = True
    node.soft_start_linear_accel = 1.0
    node.soft_start_lateral_accel = 0.6
    node.lateral_velocity_limit = 0.0
    node.angular_velocity_limit = 0.0
    node.backward_velocity_limit = 0.1

    node.state = NavState.IDLE
    node.error_msg = ''
    node.prev_cmd = __import__('numpy').zeros(3)

    node.stop_calls = 0
    node._stop_robot = lambda: setattr(node, 'stop_calls', node.stop_calls + 1)
    node.publish_status_message = lambda: None
    return node


def pose_msg(frame_id, x, y, z, yaw=None):
    msg = PoseStamped()
    msg.header.frame_id = frame_id
    msg.pose.position.x = x
    msg.pose.position.y = y
    msg.pose.position.z = z
    msg.pose.orientation.w = 1.0
    if yaw is not None:
        msg.pose.orientation.w = math.cos(yaw / 2.0)
        msg.pose.orientation.z = math.sin(yaw / 2.0)
    return msg


def pose_msg_no_heading(frame_id, x, y, z):
    """Base-frame goal with a zero-norm quaternion = no heading constraint."""
    msg = pose_msg(frame_id, x, y, z)
    msg.pose.orientation.w = 0.0
    return msg


def test_base_frame_detection_modes():
    node = make_node()
    assert node._is_base_frame_goal('base_link') is True
    assert node._is_base_frame_goal('world') is False
    # Empty frame keeps the legacy world interpretation in auto mode.
    assert node._is_base_frame_goal('') is False

    node.goal_frame_mode = 'base'
    assert node._is_base_frame_goal('world') is True
    node.goal_frame_mode = 'world'
    assert node._is_base_frame_goal('base_link') is False


def test_base_goal_transforms_to_world():
    node = make_node()
    node._handle_base_frame_goal(pose_msg('base_link', 1.0, 0.0, 0.0))
    assert node.goal_is_relative is True
    assert node.last_goal_rx_time is not None
    assert node.target_pos_w[0] == pytest.approx(2.0)
    assert node.target_pos_w[1] == pytest.approx(4.0)
    assert node.target_pos_w[2] == pytest.approx(0.3)
    assert node.state == NavState.RUNNING


def test_base_goal_heading_is_relative_to_robot_yaw():
    node = make_node()
    node._handle_base_frame_goal(pose_msg('base_link', 1.0, 0.0, 0.0, yaw=math.pi / 2))
    assert abs(node.target_yaw_w) == pytest.approx(math.pi, abs=1e-3)

    node = make_node()
    node._handle_base_frame_goal(pose_msg('base_link', 1.0, 0.0, 0.0))
    assert node.target_yaw_w == pytest.approx(math.pi / 2, abs=1e-3)


def test_base_goal_distance_clamped():
    node = make_node()
    node._handle_base_frame_goal(pose_msg('base_link', 10.0, 0.0, 0.0))
    dist = math.hypot(node.target_pos_w[0] - 2.0, node.target_pos_w[1] - 3.0)
    assert dist == pytest.approx(5.0, abs=1e-3)


def test_base_goal_arrival_radius_is_10cm():
    node = make_node()
    node.robot_pos_w = [2.0, 3.0, 0.3]

    node.target_pos_w = [2.05, 3.0, 0.3]
    assert node._check_goal_reached(
        node.target_pos_w, node.robot_pos_w,
        arrive_threshold=node.base_goal_arrive_threshold) is True

    node.target_pos_w = [2.20, 3.0, 0.3]
    assert node._check_goal_reached(
        node.target_pos_w, node.robot_pos_w,
        arrive_threshold=node.base_goal_arrive_threshold) is False


def test_same_base_point_is_relatched_from_new_pose():
    # No deduplication: every message is transformed with the current pose,
    # which lets VLN refine a point near the previous one.
    node = make_node()
    node._handle_base_frame_goal(pose_msg('base_link', 1.0, 0.0, 0.0))
    first_target = list(node.target_pos_w)

    node.robot_pos_w = [3.0, 3.0, 0.3]
    node._handle_base_frame_goal(pose_msg('base_link', 1.0, 0.0, 0.0))
    assert node.target_pos_w[0] == pytest.approx(3.0)
    assert node.target_pos_w[1] == pytest.approx(4.0)
    assert node.target_pos_w != first_target


def test_base_goal_ignored_without_odometry():
    node = make_node()
    node.robot_pos_w = None
    node.robot_orientation_w = None
    node._handle_base_frame_goal(pose_msg('base_link', 1.0, 0.0, 0.0))
    assert node.goal_is_relative is False
    assert node.target_pos_w is None


def test_stale_goal_stream_brakes_and_stops():
    node = make_node()
    node.goal_stream_timeout = 2.0
    node._handle_base_frame_goal(pose_msg('base_link', 1.0, 0.0, 0.0))
    node.last_goal_rx_time = time.time() - 2.5
    node.check_goal_stream_timeout()
    assert node.stop_calls == 1
    assert node.state == NavState.STOPPED
    assert node.target_pos_w is None
    assert node.target_yaw_w is None
    assert node.goal_is_relative is False
    assert node.last_goal_rx_time is None


def test_fresh_stream_is_not_stopped():
    node = make_node()
    node.goal_stream_timeout = 2.0
    node._handle_base_frame_goal(pose_msg('base_link', 1.0, 0.0, 0.0))
    node.check_goal_stream_timeout()
    assert node.stop_calls == 0
    assert node.state == NavState.RUNNING


def test_watchdog_disabled():
    node = make_node()
    node.goal_stream_timeout = 0.0
    node._handle_base_frame_goal(pose_msg('base_link', 1.0, 0.0, 0.0))
    node.last_goal_rx_time = time.time() - 10.0
    node.check_goal_stream_timeout()
    assert node.stop_calls == 0


def test_absolute_goal_leaves_vln_mode():
    node = make_node()
    node._handle_base_frame_goal(pose_msg('base_link', 1.0, 0.0, 0.0))
    node.target_position_callback(pose_msg('world', 7.0, 8.0, 0.0))
    assert node.goal_is_relative is False
    assert node.last_goal_rx_time is None
    assert node.target_pos_w[0] == pytest.approx(7.0)
    assert node.target_pos_w[1] == pytest.approx(8.0)
    assert node.state == NavState.RUNNING


def test_manual_pause_is_not_overridden_by_stream():
    """A mission pause stays STOPPED; a B emergency stop stays RUNNING."""
    node = make_node()
    node.user_pause_latched = True
    node.state = NavState.STOPPED
    node._handle_base_frame_goal(pose_msg('base_link', 1.0, 0.0, 0.0))
    assert node.state == NavState.STOPPED
    assert node.target_pos_w is not None

    # B-style emergency stop: the gate is closed but the task stays RUNNING,
    # the stream only refreshes the target.
    node.state = NavState.RUNNING
    node._handle_base_frame_goal(pose_msg('base_link', 1.0, 0.0, 0.0))
    assert node.state == NavState.RUNNING

    # A clears the latch; the following VLN goals keep the mission RUNNING.
    node.user_pause_latched = False
    node._handle_base_frame_goal(pose_msg('base_link', 1.0, 0.0, 0.0))
    assert node.state == NavState.RUNNING


def test_external_mode_never_self_stops_base_goal():
    """goal_arrive_mode=external: the upstream stops the chassis itself."""
    node = make_node()
    node.goal_arrive_mode = 'external'
    node._handle_base_frame_goal(pose_msg('base_link', 1.0, 0.0, 0.0))

    node.robot_pos_w = list(node.target_pos_w)
    assert node._should_finish_single_goal() is False


def test_internal_mode_stops_base_goal_at_target():
    node = make_node()
    node._handle_base_frame_goal(pose_msg('base_link', 1.0, 0.0, 0.0))

    node.robot_pos_w = list(node.target_pos_w)
    assert node._should_finish_single_goal() is True


def test_external_mode_still_checks_world_goals():
    """Only base-frame goals are handed to the upstream; absolute goals keep the check."""
    node = make_node()
    node.goal_arrive_mode = 'external'
    node.goal_is_relative = False
    node.target_pos_w = [2.0, 3.0, 0.3]
    node.target_yaw_w = 0.0

    assert node._should_finish_single_goal() is True

    node.robot_pos_w = [5.0, 3.0, 0.3]
    assert node._should_finish_single_goal() is False


# ---------------------------------------------------------------------------
# Near-goal in-place heading alignment (VLN points < 0.30 m)
# ---------------------------------------------------------------------------

def test_near_base_goal_enters_in_place_alignment_using_point_bearing():
    node = make_node()
    node._handle_base_frame_goal(pose_msg_no_heading('base_link', 0.2, 0.1, 0.0))

    assert node.near_goal_align_active is True
    assert node.near_goal_align_target_yaw == pytest.approx(
        math.pi / 2 + math.atan2(0.1, 0.2))
    # The latched world point stays available for logging/visualization.
    assert node.target_pos_w is not None


def test_near_base_goal_prefers_message_orientation():
    node = make_node()
    node._handle_base_frame_goal(pose_msg('base_link', 0.2, 0.1, 0.0, yaw=0.5))

    assert node.near_goal_align_active is True
    assert node.near_goal_align_target_yaw == pytest.approx(math.pi / 2 + 0.5)


def test_far_base_goal_does_not_enter_in_place_alignment():
    node = make_node()
    node._handle_base_frame_goal(pose_msg_no_heading('base_link', 1.0, 0.0, 0.0))

    assert node.near_goal_align_active is False
    assert node.near_goal_align_target_yaw is None


def test_near_align_hysteresis_until_exit_radius():
    node = make_node()
    node._handle_base_frame_goal(pose_msg_no_heading('base_link', 0.2, 0.0, 0.0))
    assert node.near_goal_align_active is True

    # Between enter (0.30 m) and exit (0.35 m): stay aligned.
    node._handle_base_frame_goal(pose_msg_no_heading('base_link', 0.33, 0.0, 0.0))
    assert node.near_goal_align_active is True

    # Beyond the exit radius: hand the point back to the policy.
    node._handle_base_frame_goal(pose_msg_no_heading('base_link', 0.40, 0.0, 0.0))
    assert node.near_goal_align_active is False


def test_near_align_deadband_ignores_small_heading_updates():
    node = make_node()
    node._handle_base_frame_goal(pose_msg_no_heading('base_link', 0.2, 0.0, 0.0))
    initial_yaw = node.near_goal_align_target_yaw

    # atan2(0.02, 0.2) = 0.0997 rad < 0.10 rad update deadband.
    node._handle_base_frame_goal(pose_msg_no_heading('base_link', 0.2, 0.02, 0.0))
    assert node.near_goal_align_target_yaw == pytest.approx(initial_yaw)

    # atan2(0.1, 0.2) = 0.4636 rad > deadband: follow the new direction.
    node._handle_base_frame_goal(pose_msg_no_heading('base_link', 0.2, 0.1, 0.0))
    assert node.near_goal_align_target_yaw == pytest.approx(
        math.pi / 2 + math.atan2(0.1, 0.2))


def test_near_align_can_be_disabled():
    node = make_node()
    node.near_goal_align_enable = False
    node._handle_base_frame_goal(pose_msg_no_heading('base_link', 0.2, 0.1, 0.0))

    assert node.near_goal_align_active is False


def test_absolute_goal_clears_near_align():
    node = make_node()
    node._handle_base_frame_goal(pose_msg_no_heading('base_link', 0.2, 0.0, 0.0))
    assert node.near_goal_align_active is True

    node.target_position_callback(pose_msg('world', 7.0, 8.0, 0.0))
    assert node.near_goal_align_active is False
    assert node.goal_is_relative is False


class _Publisher:
    def __init__(self):
        self.msgs = []

    def publish(self, msg):
        self.msgs.append(msg)


def _prepare_near_align_control(node, robot_yaw, target_yaw):
    node.robot_orientation_w = [
        math.cos(robot_yaw / 2.0), 0.0, 0.0, math.sin(robot_yaw / 2.0)
    ]
    node.near_goal_align_active = True
    node.near_goal_align_target_yaw = target_yaw
    node.near_goal_align_start_time = node.robot_odom_time
    node.robot_frame_id = 'base'
    node.cmd_vel_publisher = _Publisher()
    node.cmd_vel_direct_publisher = _Publisher()
    node.twist_marker_publisher = _Publisher()
    node.visualization_manager = types.SimpleNamespace(
        publish_twist_marker=lambda *args, **kwargs: None)
    return node


def test_near_align_commands_zero_linear_and_turns_in_place():
    node = make_node()
    _prepare_near_align_control(node, robot_yaw=0.0, target_yaw=math.pi / 2.0)
    node.robot_odom_time = 10.1

    node._handle_near_goal_alignment()

    msg = node.cmd_vel_direct_publisher.msgs[-1]
    assert msg.linear.x == 0.0
    assert msg.linear.y == 0.0
    assert msg.angular.z > 0.0


def test_near_align_holds_zero_after_convergence():
    node = make_node()
    _prepare_near_align_control(node, robot_yaw=0.0, target_yaw=0.0)
    node.robot_odom_time = 10.1

    node._handle_near_goal_alignment()
    node._handle_near_goal_alignment()

    assert node.near_goal_align_done is True
    msg = node.cmd_vel_direct_publisher.msgs[-1]
    assert msg.linear.x == 0.0
    assert msg.linear.y == 0.0
    assert msg.angular.z == 0.0


def test_near_align_timeout_holds_zero():
    node = make_node()
    _prepare_near_align_control(node, robot_yaw=0.0, target_yaw=math.pi / 2.0)
    node.robot_odom_time = 10.0 + node.near_goal_align_timeout + 0.1

    node._handle_near_goal_alignment()

    assert node.near_goal_align_timed_out is True
    msg = node.cmd_vel_direct_publisher.msgs[-1]
    assert msg.linear.x == 0.0
    assert msg.linear.y == 0.0
    assert msg.angular.z == 0.0


def test_near_goal_callback_then_control_publishes_no_translation():
    node = make_node()
    node._handle_base_frame_goal(pose_msg_no_heading('base_link', 0.2, 0.1, 0.0))
    assert node.near_goal_align_active is True

    node.robot_orientation_w = [1.0, 0.0, 0.0, 0.0]  # yaw 0, turn is now needed
    node.robot_odom_time = 10.1
    node.cmd_vel_publisher = _Publisher()
    node.cmd_vel_direct_publisher = _Publisher()
    node.twist_marker_publisher = _Publisher()
    node.robot_frame_id = 'base'
    node.visualization_manager = types.SimpleNamespace(
        publish_twist_marker=lambda *args, **kwargs: None)

    node._handle_near_goal_alignment()

    msg = node.cmd_vel_direct_publisher.msgs[-1]
    assert msg.linear.x == 0.0
    assert msg.linear.y == 0.0
    assert msg.angular.z > 0.0


# ---------------------------------------------------------------------------
# Entering the near-goal mode from the current robot-to-target distance
# (one-shot VLN points that were far when they were received)
# ---------------------------------------------------------------------------

def _prepare_current_target(node, x, y, heading=None, has_heading=False):
    node.robot_pos_w = [0.0, 0.0, 0.0]
    node.robot_orientation_w = [1.0, 0.0, 0.0, 0.0]  # yaw 0
    node.goal_is_relative = True
    node.target_pos_w = [x, y, 0.0]
    node.goal_has_heading = has_heading
    node.target_yaw_w = heading


def test_current_target_distance_enters_near_align_with_heading():
    node = make_node()
    _prepare_current_target(node, 0.2, 0.1, heading=math.pi / 2, has_heading=True)

    assert node._maybe_enter_near_goal_align_from_target() is True
    assert node.near_goal_align_active is True
    assert node.near_goal_align_target_yaw == pytest.approx(math.pi / 2)


def test_current_target_distance_uses_bearing_without_heading():
    node = make_node()
    _prepare_current_target(node, 0.2, 0.1, heading=0.0, has_heading=False)

    assert node._maybe_enter_near_goal_align_from_target() is True
    assert node.near_goal_align_target_yaw == pytest.approx(math.atan2(0.1, 0.2))


def test_far_current_target_does_not_enter_near_align():
    node = make_node()
    _prepare_current_target(node, 1.0, 0.0, heading=math.pi / 2, has_heading=True)

    assert node._maybe_enter_near_goal_align_from_target() is False
    assert node.near_goal_align_active is False


def test_world_goal_does_not_enter_near_align_from_current_target():
    node = make_node()
    _prepare_current_target(node, 0.2, 0.0, heading=math.pi / 2, has_heading=True)
    node.goal_is_relative = False

    assert node._maybe_enter_near_goal_align_from_target() is False
    assert node.near_goal_align_active is False


# ---------------------------------------------------------------------------
# Released alignment + live parameter tuning
# ---------------------------------------------------------------------------

def test_near_align_releases_after_convergence_for_manual_rotation():
    node = make_node()
    _prepare_near_align_control(node, robot_yaw=0.0, target_yaw=0.0)
    node.robot_odom_time = 10.1

    node._handle_near_goal_alignment()
    node._handle_near_goal_alignment()
    assert node.near_goal_align_done is True

    # Manual joystick rotation moves the robot 40° away from the target.
    node.robot_orientation_w = [math.cos(0.35), 0.0, 0.0, math.sin(0.35)]
    node.robot_odom_time = 10.6
    node._handle_near_goal_alignment()

    assert node.near_goal_align_done is True
    msg = node.cmd_vel_direct_publisher.msgs[-1]
    assert msg.linear.x == 0.0
    assert msg.linear.y == 0.0
    assert msg.angular.z == 0.0


class _Param:
    def __init__(self, name, value):
        self.name = name
        self.value = value


def test_live_parameter_update_changes_radius():
    node = make_node()
    result = node._on_parameter_update([_Param('near_goal_align_radius', 0.20)])

    assert result.successful is True
    assert node.near_goal_align_radius == pytest.approx(0.20)
    # Only the enter radius was given: the exit radius tightens to +0.10 m.
    assert node.near_goal_align_exit_radius == pytest.approx(0.30)


def test_live_parameter_update_keeps_explicit_exit_radius():
    node = make_node()
    result = node._on_parameter_update([
        _Param('near_goal_align_radius', 0.15),
        _Param('near_goal_align_exit_radius', 0.20),
    ])

    assert result.successful is True
    assert node.near_goal_align_radius == pytest.approx(0.15)
    assert node.near_goal_align_exit_radius == pytest.approx(0.20)


def test_reduced_radius_lets_030_point_resume_policy():
    node = make_node()
    node._on_parameter_update([_Param('near_goal_align_radius', 0.15)])
    assert node.near_goal_align_exit_radius == pytest.approx(0.25)

    node._handle_base_frame_goal(pose_msg_no_heading('base_link', 0.10, 0.0, 0.0))
    assert node.near_goal_align_active is True

    node._handle_base_frame_goal(pose_msg_no_heading('base_link', 0.30, 0.0, 0.0))
    assert node.near_goal_align_active is False


def test_live_parameter_update_rejects_radius_above_exit():
    node = make_node()
    result = node._on_parameter_update([_Param('near_goal_align_radius', 0.40)])

    assert result.successful is False
    assert node.near_goal_align_radius == pytest.approx(0.30)


def test_live_parameter_update_can_disable_and_reset():
    node = make_node()
    node.near_goal_align_active = True
    node.near_goal_align_target_yaw = 1.0
    result = node._on_parameter_update([_Param('near_goal_align_enable', False)])

    assert result.successful is True
    assert node.near_goal_align_enable is False
    assert node.near_goal_align_active is False


# ---------------------------------------------------------------------------
# Soft start: limit speed-up only, keep stopping immediate
# ---------------------------------------------------------------------------

def test_soft_start_limits_forward_acceleration():
    node = make_node()
    node.prev_cmd = np.zeros(3)

    out = node._limit_start_acceleration(np.array([1.2, 0.0, -0.3]))

    assert out[0] == pytest.approx(1.0 * 0.2)  # max_linear_accel * dt
    assert out[1] == pytest.approx(0.0)
    assert out[2] == pytest.approx(-0.3)       # angular passthrough


def test_soft_start_limits_lateral_acceleration():
    node = make_node()
    node.prev_cmd = np.zeros(3)

    out = node._limit_start_acceleration(np.array([0.0, 1.0, 0.0]))

    assert out[1] == pytest.approx(0.6 * 0.2)


def test_soft_start_does_not_limit_deceleration():
    node = make_node()
    node.prev_cmd = np.array([1.0, 0.0, 0.0])

    out = node._limit_start_acceleration(np.array([0.2, 0.0, 0.0]))

    assert out[0] == pytest.approx(0.2)


def test_soft_start_does_not_limit_reversal():
    node = make_node()
    node.prev_cmd = np.array([1.0, 0.0, 0.0])

    out = node._limit_start_acceleration(np.array([-0.5, 0.0, 0.0]))

    assert out[0] == pytest.approx(-0.5)


def test_soft_start_can_be_disabled():
    node = make_node()
    node.soft_start_enable = False
    node.prev_cmd = np.zeros(3)

    out = node._limit_start_acceleration(np.array([1.2, 0.0, 0.0]))

    assert out[0] == pytest.approx(1.2)


def test_soft_start_live_parameter_update():
    node = make_node()
    result = node._on_parameter_update([_Param('soft_start_linear_accel', 0.5)])

    assert result.successful is True
    assert node.soft_start_linear_accel == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Backward velocity limit: clamp reverse vx only
# ---------------------------------------------------------------------------

def test_backward_limit_clamps_reverse_keeps_forward():
    node = make_node()

    out = node._apply_output_limits(np.array([0.8, 0.0, 0.0]))
    assert out[0] == pytest.approx(0.8)

    out = node._apply_output_limits(np.array([-0.6, 0.0, 0.0]))
    assert out[0] == pytest.approx(-0.1)

    out = node._apply_output_limits(np.array([-0.05, 0.0, 0.0]))
    assert out[0] == pytest.approx(-0.05)


def test_backward_limit_zero_disables():
    node = make_node()
    node.backward_velocity_limit = 0.0

    out = node._apply_output_limits(np.array([-0.6, 0.0, 0.0]))
    assert out[0] == pytest.approx(-0.6)


def test_output_limits_apply_vy_and_wz_independently():
    node = make_node()
    node.lateral_velocity_limit = 0.2
    node.angular_velocity_limit = 0.3
    node.backward_velocity_limit = 0.1

    out = node._apply_output_limits(np.array([-0.5, 0.9, -0.8]))
    assert out[0] == pytest.approx(-0.1)
    assert out[1] == pytest.approx(0.2)
    assert out[2] == pytest.approx(-0.3)


def test_backward_limit_live_parameter_update():
    node = make_node()
    result = node._on_parameter_update([_Param('backward_velocity_limit', 0.2)])

    assert result.successful is True
    assert node.backward_velocity_limit == pytest.approx(0.2)

    result = node._on_parameter_update([_Param('backward_velocity_limit', -0.1)])
    assert result.successful is False
    assert node.backward_velocity_limit == pytest.approx(0.2)
