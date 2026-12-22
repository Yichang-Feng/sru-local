"""Tests for the odometry twist frame fed to the policy (odom_twist_frame)."""

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _read(rel):
    return (ROOT / rel).read_text(encoding='utf-8')


def test_adaptive_node_declares_odom_twist_frame_default_base():
    adaptive_text = _read('rl_nav_controller/rl_nav_controller_adaptive.py')
    assert "declare_parameter('odom_twist_frame', 'base')" in adaptive_text
    assert "self.odom_twist_frame = str(self.get_parameter('odom_twist_frame').value)" in adaptive_text
    assert "getattr(self, 'odom_twist_frame', 'base') == 'base'" in adaptive_text


def test_single_point_node_defaults_to_base_too():
    single_text = _read('rl_nav_controller/rl_nav_controller.py')
    assert "declare_parameter('odom_twist_frame', 'base')" in single_text


def test_global_launch_and_profile_expose_base_twist_frame():
    launch_text = _read('launch/sru_global.launch.py')
    stairs_launch_text = _read('launch/rl_nav_controller_stairs.launch.py')
    config_text = _read('config/global.yaml')
    assert "'odom_twist_frame', default_value='base'" in launch_text
    assert "'odom_twist_frame': LaunchConfiguration('odom_twist_frame')" in launch_text
    assert "arg('odom_twist_frame', 'base'" in stairs_launch_text
    assert "'odom_twist_frame': LaunchConfiguration('odom_twist_frame')" in stairs_launch_text
    assert 'odom_twist_frame: base' in config_text


def _make_node(mode):
    pytest.importorskip('rclpy')
    pytest.importorskip('nav_msgs')
    pytest.importorskip('scipy')
    import types

    if 'onnxruntime' not in sys.modules:
        ort = types.ModuleType('onnxruntime')
        ort.InferenceSession = object
        ort.get_available_providers = lambda: []
        ort.SessionOptions = object
        ort.GraphOptimizationLevel = types.SimpleNamespace(ORT_ENABLE_ALL=0)
        sys.modules['onnxruntime'] = ort

    package_root = str(ROOT)
    if package_root not in sys.path:
        sys.path.insert(0, package_root)

    from rl_nav_controller.rl_nav_controller_adaptive import NavigationPolicyNode

    node = object.__new__(NavigationPolicyNode)
    node.odom_twist_frame = mode
    node.use_sim = False
    node.map_frame_id = None
    node.robot_frame_id = None
    node.robot_pos_w = None
    node.robot_orientation_w = None
    node.robot_pos_map = None
    node.robot_orientation_map = None
    node.odom_ready = False
    node.auto_unlock_bridge = False
    node.chassis_unlocked = False
    node.publish_base_vel = lambda linear, angular: None
    return node


def _odom(yaw_rad, lin=(1.0, 0.0, 0.0), ang=(0.0, 0.0, 0.4)):
    from nav_msgs.msg import Odometry

    msg = Odometry()
    msg.header.frame_id = 'world'
    msg.child_frame_id = 'base'
    msg.header.stamp.sec = 100
    msg.header.stamp.nanosec = 0
    msg.pose.pose.position.x = 1.0
    msg.pose.pose.position.y = 2.0
    msg.pose.pose.orientation.w = math.cos(yaw_rad / 2.0)
    msg.pose.pose.orientation.z = math.sin(yaw_rad / 2.0)
    msg.twist.twist.linear.x, msg.twist.twist.linear.y, msg.twist.twist.linear.z = lin
    msg.twist.twist.angular.x, msg.twist.twist.angular.y, msg.twist.twist.angular.z = ang
    return msg


def test_base_twist_passthrough_ignores_yaw():
    node = _make_node('base')
    node.odom_callback(_odom(math.radians(90.0)))
    assert node.linear_vel == pytest.approx([1.0, 0.0, 0.0])
    assert node.angular_vel == pytest.approx([0.0, 0.0, 0.4])


def test_world_twist_legacy_rotates_into_base():
    node = _make_node('world')
    node.odom_callback(_odom(math.radians(90.0)))
    # inv(Rz(+90°)) * [1, 0, 0] = [0, -1, 0]
    assert node.linear_vel == pytest.approx([0.0, -1.0, 0.0], abs=1e-6)
    assert node.angular_vel == pytest.approx([0.0, 0.0, 0.4], abs=1e-6)
