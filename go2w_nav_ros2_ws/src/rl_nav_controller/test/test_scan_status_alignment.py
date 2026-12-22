"""State-machine alignment with SCAN-Planner's /local_planner/status contract.

Pins:
* failed is single-shot: one failed frame with reason in msgs, then idle and task cleared;
* error is latched: no transition out of ERROR (requires node restart);
* stopped is only reported for /mission/control pause when a task exists; pause with no task
  stays idle, and a task arriving while mission-paused is reported as stopped.
"""

import json
import os
import sys
import time
import types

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

from std_msgs.msg import String  # noqa: E402
from nav_msgs.msg import Path  # noqa: E402

from rl_nav_controller.rl_nav_controller_adaptive import NavigationPolicyNode, NavState  # noqa: E402
from rl_nav_controller.path_tracker import PathSegmentTracker, BlockedDetector  # noqa: E402


class _Logger:
    def __getattr__(self, name):
        return lambda *a, **k: None


def _node():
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
    node.robot_odom_time = 1.0
    node.robot_pos_w = [0.0, 0.0, 0.0]
    node.robot_orientation_w = [1.0, 0.0, 0.0, 0.0]
    node.target_pos_w = None
    node.target_yaw_w = None
    node.last_target_pos = None
    node.path_tracker = PathSegmentTracker()
    node.blocked_detector = BlockedDetector()
    node.is_aligning_heading = False
    node.goal_is_relative = False
    node.last_goal_rx_time = None
    node.report_failure = True
    node.stop_calls = 0
    node.published = []
    node.status_msgs_format = 'list'
    node.publish_status_message = lambda: node.published.append(json.loads(node.format_status_json()))
    node._stop_robot = lambda: setattr(node, 'stop_calls', node.stop_calls + 1)
    node._reset_last_action = lambda: [0.0, 0.0, 0.0]
    return node


def test_failed_is_single_shot_then_idle():
    node = _node()
    node.state = NavState.RUNNING
    node.path_tracker.set_path([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    node.target_pos_w = [3.0, 0.0, 0.0]
    node._report_failed_and_idle('Stalled: simulated')
    states = [m['state'] for m in node.published]
    assert states == ['failed', 'idle']
    assert node.published[0]['msgs'] == ['Stalled: simulated']
    assert node.state == NavState.IDLE
    assert node.path_tracker.has_path() is False
    assert node.target_pos_w is None


def test_error_is_latched():
    node = _node()
    node.state = NavState.RUNNING
    node.set_state(NavState.ERROR, reason='camera lost', error_msg='camera_lost')
    assert node.state == NavState.ERROR
    node.set_state(NavState.RUNNING, reason='resume attempt')
    assert node.state == NavState.ERROR
    node.mission_control_callback(String(data='pause'))
    assert node.state == NavState.ERROR
    node.mission_control_callback(String(data='resume'))
    assert node.state == NavState.ERROR


def test_pause_without_task_stays_idle_and_task_arrival_becomes_stopped():
    node = _node()
    node.mission_control_callback(String(data='pause'))
    assert node.state == NavState.IDLE
    assert node.mission_pause_latched is True
    assert node.stop_calls >= 1
    msg = Path()
    msg.header.frame_id = 'map'
    from geometry_msgs.msg import PoseStamped
    for x in (0.0, 3.0):
        pose = PoseStamped()
        pose.header.frame_id = 'map'
        pose.pose.position.x = x
        pose.pose.orientation.w = 1.0
        msg.poses.append(pose)
    node.last_depth_time = 0.0
    # Avoid camera/reject branches: state is IDLE, not ERROR.
    node.get_robot_pose_in_frame = lambda frame='map': ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])
    node.map_frame_id = 'map'
    node.configured_path_frame_id = ''
    node.path_start_max_dist = 5.0
    node.has_tf2 = False
    node.tf_buffer = None
    node.heading_align_target_yaw = None
    node.heading_align_terminal_pos = None
    node.heading_align_start_time = None
    node.heading_align_stable_count = 0
    node.heading_align_frame_id = None
    node.goal_has_heading = False
    node.global_path_callback(msg)
    assert node.state == NavState.STOPPED
    assert node.path_tracker.has_path() is True


def test_pause_with_task_reports_stopped():
    node = _node()
    node.state = NavState.RUNNING
    node.path_tracker.set_path([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    node.mission_control_callback(String(data='pause'))
    assert node.state == NavState.STOPPED
    assert node.published[-1]['state'] == 'stopped'


def test_missing_camera_reports_error_at_startup_without_path():
    node = _node()
    node.state = NavState.IDLE
    node.last_depth_time = None
    node.startup_time = 0.0
    node.startup_depth_timeout = 5.0
    node.camera_timeout = 2.0
    node.check_sensor_health()
    assert node.state == NavState.ERROR
    assert node.error_msg == 'camera_lost'
    assert node.published[-1] == {'state': 'error', 'msgs': ['camera_lost']}


def test_startup_grace_and_live_depth_do_not_error():
    node = _node()
    node.state = NavState.IDLE
    node.last_depth_time = None
    node.startup_time = time.time()
    node.startup_depth_timeout = 5.0
    node.camera_timeout = 2.0
    node.check_sensor_health()
    assert node.state == NavState.IDLE

    node.startup_time = 0.0
    node.last_depth_time = time.time()
    node.check_sensor_health()
    assert node.state == NavState.IDLE


def test_depth_loss_while_idle_reports_latched_error():
    node = _node()
    node.state = NavState.IDLE
    node.last_depth_time = time.time() - 10.0
    node.startup_time = time.time() - 100.0
    node.startup_depth_timeout = 5.0
    node.camera_timeout = 2.0
    node.check_sensor_health()
    assert node.state == NavState.ERROR
    assert node.error_msg == 'camera_lost'
    node.set_state(NavState.IDLE)
    assert node.state == NavState.ERROR
