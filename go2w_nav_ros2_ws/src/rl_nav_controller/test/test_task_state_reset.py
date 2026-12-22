"""Tests for resetting policy state when a new global-path task starts.

Contract pinned here:
* A new global-path task (no active path, or terminal moved > 0.5 m) resets
  the policy's LSTM hidden state, last action and low-pass filter state.
* A path replanned within the current task (same terminal) keeps the policy
  state, so mid-task rerouting does not wipe the recurrent memory.
* Finishing/clearing a task resets the policy state as well.
"""

import os
import sys
import types

import numpy as np
import pytest

pytest.importorskip('rclpy')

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
from nav_msgs.msg import Path  # noqa: E402
from std_msgs.msg import Bool  # noqa: E402

from rl_nav_controller.rl_nav_controller_adaptive import (  # noqa: E402
    NavigationPolicyNode, NavState)
from rl_nav_controller.path_tracker import PathSegmentTracker, BlockedDetector  # noqa: E402


class _Logger:
    def __getattr__(self, name):
        return lambda *a, **k: None


class _Model:
    def __init__(self):
        self.reset_calls = 0

    def reset_hidden_state(self):
        self.reset_calls += 1


class _Node:
    def __init__(self):
        node = object.__new__(NavigationPolicyNode)
        node.get_logger = lambda: _Logger()
        node.state = NavState.IDLE
        node.error_msg = ''
        node.last_state_change_time = 0.0
        node.goal_reached_latched = False
        node.user_pause_latched = False
        node.mission_pause_latched = False
        node.chassis_motion_enabled = True
        node.motion_enable_topic = '/motion_enabled'
        node.stop_topic = '/mission/control'
        node.goal_frame_mode = 'auto'
        node.base_frame_ids = set()
        node.map_frame_id = 'map'
        node.configured_path_frame_id = ''
        node.path_start_max_dist = 5.0
        node.goal_is_relative = False
        node.last_goal_rx_time = None
        node.robot_odom_time = 1.0
        node.robot_pos_w = [0.0, 0.0, 0.0]
        node.robot_orientation_w = [1.0, 0.0, 0.0, 0.0]
        node.target_pos_w = None
        node.target_yaw_w = None
        node.last_target_pos = None
        node.path_tracker = PathSegmentTracker()
        node.blocked_detector = BlockedDetector()
        node.is_aligning_heading = False
        node.heading_align_target_yaw = None
        node.heading_align_terminal_pos = None
        node.heading_align_start_time = None
        node.heading_align_stable_count = 0
        node.heading_align_frame_id = None
        node.goal_has_heading = False
        node.report_failure = True
        node.last_depth_time = None
        node.camera_timeout = 3.0
        node.blocked_timeout = 4.0
        node.has_tf2 = False
        node.tf_buffer = None
        node.stop_calls = 0
        # Policy state we expect to be reset / preserved.
        node.model = _Model()
        node.is_reset_hidden_state = False
        node.prev_cmd = np.zeros(3)
        node.last_action = [0.0, 0.0, 0.0]
        node._task_goal_xy = None
        node.get_robot_pose_in_frame = lambda frame='map': (
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])
        node._stop_robot = lambda: setattr(node, 'stop_calls', node.stop_calls + 1)
        node.set_state = lambda new_state, reason='': setattr(node, 'state', new_state)
        self.node = node

    def path(self, points=((0.0, 0.0, 0.0), (3.0, 0.0, 0.0))):
        msg = Path()
        msg.header.frame_id = 'map'
        for x, y, z in points:
            pose = PoseStamped()
            pose.header.frame_id = 'map'
            pose.pose.position.x = x
            pose.pose.position.y = y
            pose.pose.position.z = z
            pose.pose.orientation.w = 1.0
            msg.poses.append(pose)
        return msg

    def dirty(self):
        self.node.is_reset_hidden_state = False
        self.node.prev_cmd = np.array([0.8, -0.2, 0.1])
        self.node.last_action = [1.2, -0.4, 0.2]
        self.node.model.reset_calls = 0

    def send_path(self, **kwargs):
        NavigationPolicyNode.global_path_callback(self.node, self.path(**kwargs))


def test_new_task_resets_hidden_last_action_and_filter():
    h = _Node()
    h.dirty()
    h.send_path(points=((0.0, 0.0, 0.0), (3.0, 0.0, 0.0)))
    assert h.node.model.reset_calls == 1
    assert h.node.is_reset_hidden_state is True
    assert h.node.last_action == pytest.approx([0.0, 0.0, 0.0])
    assert h.node.prev_cmd == pytest.approx(np.zeros(3))


def test_same_task_replan_keeps_policy_state():
    h = _Node()
    h.send_path(points=((0.0, 0.0, 0.0), (3.0, 0.0, 0.0)))
    h.dirty()
    # Mid-task reroute: different intermediate points, identical terminal.
    h.send_path(points=((0.0, 0.0, 0.0), (1.0, 0.5, 0.0), (3.0, 0.0, 0.0)))
    assert h.node.model.reset_calls == 0
    assert h.node.is_reset_hidden_state is False
    assert h.node.last_action == pytest.approx([1.2, -0.4, 0.2])
    assert h.node.prev_cmd == pytest.approx(np.array([0.8, -0.2, 0.1]))


def test_new_terminal_resets_even_while_path_active():
    h = _Node()
    h.send_path(points=((0.0, 0.0, 0.0), (3.0, 0.0, 0.0)))
    h.node.state = NavState.RUNNING
    h.dirty()
    h.send_path(points=((0.0, 0.0, 0.0), (0.0, 3.0, 0.0)))
    assert h.node.model.reset_calls == 1
    assert h.node.is_reset_hidden_state is True
    assert h.node.last_action == pytest.approx([0.0, 0.0, 0.0])
    assert h.node.prev_cmd == pytest.approx(np.zeros(3))


def test_path_after_previous_task_cleared_resets_even_with_same_goal():
    h = _Node()
    h.send_path(points=((0.0, 0.0, 0.0), (3.0, 0.0, 0.0)))
    h.node.path_tracker.clear()  # previous task finished/cleared
    h.dirty()
    h.send_path(points=((0.0, 0.0, 0.0), (3.0, 0.0, 0.0)))
    assert h.node.model.reset_calls == 1
    assert h.node.is_reset_hidden_state is True


def test_empty_path_cancels_task_and_resets_policy_state():
    h = _Node()
    h.send_path(points=((0.0, 0.0, 0.0), (3.0, 0.0, 0.0)))
    h.dirty()
    msg = Path()
    msg.header.frame_id = 'map'
    NavigationPolicyNode.global_path_callback(h.node, msg)
    assert h.node.path_tracker.has_path() is False
    assert h.node.model.reset_calls == 1
    assert h.node._task_goal_xy is None


def test_finish_terminal_goal_resets_policy_state():
    h = _Node()
    h.send_path(points=((0.0, 0.0, 0.0), (3.0, 0.0, 0.0)))
    h.dirty()
    NavigationPolicyNode._finish_terminal_goal(h.node, reason='test')
    assert h.node.model.reset_calls == 1
    assert h.node.is_reset_hidden_state is True
    assert h.node.last_action == pytest.approx([0.0, 0.0, 0.0])
    assert h.node.prev_cmd == pytest.approx(np.zeros(3))


def test_a_resume_after_b_resets_policy_state_and_clears_history():
    """B freezes policy state; a fresh A resume must warm hidden and clear history."""
    h = _Node()
    h.send_path(points=((0.0, 0.0, 0.0), (3.0, 0.0, 0.0)))
    h.node.state = NavState.RUNNING
    h.node.chassis_motion_enabled = True
    h.dirty()

    NavigationPolicyNode.motion_enable_callback(h.node, Bool(data=False))
    assert h.node.chassis_motion_enabled is False
    # B itself brakes but does not reset policy state.
    assert h.node.model.reset_calls == 0
    assert h.node.last_action == pytest.approx([1.2, -0.4, 0.2])
    assert h.node.prev_cmd == pytest.approx(np.array([0.8, -0.2, 0.1]))

    NavigationPolicyNode.motion_enable_callback(h.node, Bool(data=True))
    assert h.node.chassis_motion_enabled is True
    assert h.node.model.reset_calls == 1
    assert h.node.is_reset_hidden_state is True
    assert h.node.last_action == pytest.approx([0.0, 0.0, 0.0])
    assert h.node.prev_cmd == pytest.approx(np.zeros(3))


def test_duplicate_a_while_running_does_not_reset_policy_state():
    import time
    h = _Node()
    h.send_path(points=((0.0, 0.0, 0.0), (3.0, 0.0, 0.0)))
    h.node.state = NavState.RUNNING
    h.node.chassis_motion_enabled = True
    h.node.user_pause_latched = False
    h.node._last_motion_enable_true_time = time.monotonic()
    h.dirty()

    NavigationPolicyNode.motion_enable_callback(h.node, Bool(data=True))
    assert h.node.model.reset_calls == 0
    assert h.node.is_reset_hidden_state is False
    assert h.node.last_action == pytest.approx([1.2, -0.4, 0.2])
    assert h.node.prev_cmd == pytest.approx(np.array([0.8, -0.2, 0.1]))


def test_a_resume_from_stopped_pause_resets_policy_state():
    h = _Node()
    h.send_path(points=((0.0, 0.0, 0.0), (3.0, 0.0, 0.0)))
    h.node.state = NavState.STOPPED
    h.node.chassis_motion_enabled = True
    h.node.user_pause_latched = True
    h.dirty()

    NavigationPolicyNode.motion_enable_callback(h.node, Bool(data=True))
    assert h.node.state == NavState.RUNNING
    assert h.node.model.reset_calls == 1
    assert h.node.is_reset_hidden_state is True
    assert h.node.last_action == pytest.approx([0.0, 0.0, 0.0])
    assert h.node.prev_cmd == pytest.approx(np.zeros(3))
