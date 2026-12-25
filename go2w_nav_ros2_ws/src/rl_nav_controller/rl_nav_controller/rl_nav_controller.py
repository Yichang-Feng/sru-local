"""RL Navigation Controller - Main module for autonomous robot navigation using ONNX Runtime."""

import os
import sys
import time
import json
import math
import argparse

# Ensure package root (.../src/rl_nav_controller) is in sys.path and remove inner module dir to avoid package shadowing
_cur_dir = os.path.dirname(os.path.abspath(__file__))
_pkg_root = os.path.dirname(_cur_dir)
if _pkg_root not in sys.path:
    sys.path.insert(0, _pkg_root)
if _cur_dir in sys.path:
    sys.path.remove(_cur_dir)

import numpy as np
import onnxruntime as ort
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.duration import Duration
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

from geometry_msgs.msg import Twist, PoseStamped
from nav_msgs.msg import Odometry, Path
from sensor_msgs.msg import Image, Joy
from std_msgs.msg import Header, Bool, String
from visualization_msgs.msg import Marker
from rcl_interfaces.msg import SetParametersResult

import cv2
from cv_bridge import CvBridge
from scipy.spatial.transform import Rotation as R

from ament_index_python.packages import get_package_share_directory

from rl_nav_controller.utils import subtract_frame_transforms, transform_points, yaw_quat
from rl_nav_controller import constants
from rl_nav_controller.visualization import VisualizationManager
from rl_nav_controller.waypoint_manager import WaypointManager
from rl_nav_controller.path_tracker import NavState, PathSegmentTracker, BlockedDetector

try:
    import tf2_ros
    import tf2_geometry_msgs
    HAS_TF2 = True
except ImportError:
    HAS_TF2 = False


def motion_enable_subscription_qos():
    """QoS for subscribing to the chassis ``/motion_enabled`` gate (B/A buttons).

    The subscription must be at least as permissive as the publisher. The
    chassis bridges publish this topic VOLATILE (``unitree_bridge`` uses the
    rclcpp defaults; ``go2w_bridge`` latches it TRANSIENT_LOCAL). Requesting
    TRANSIENT_LOCAL here makes the pairing with a VOLATILE publisher fail the
    QoS compatibility check, so every B/A event is silently dropped: pressing
    B stops the chassis but the controller keeps RUNNING, and the next path or
    goal then trips the 4 s stall detector and reports a spurious ``failed``.
    """
    return QoSProfile(
        depth=1,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.VOLATILE,
    )


# --------------------------------------------------------------------------------
# Learning model - RL Navigation Controller (ONNX Runtime)
# --------------------------------------------------------------------------------

# Model architecture constants
STATE_DIM = 16  # linear_vel(3) + angular_vel(3) + gravity(3) + last_action(3) + target_pos_log(4)
DEPTH_EMBEDDING_DIM = 2560  # 64 * 5 * 8 (flattened VAE output)
POLICY_INPUT_DIM = STATE_DIM + DEPTH_EMBEDDING_DIM  # 2576
LSTM_HIDDEN_DIM = 512


class LearningModel:
    """Neural network model for RL-based navigation policy using ONNX Runtime.

    Model Architecture:
        VAE Encoder:
            - Input: depth_image [batch, 1, 40, 64]
            - Output: mu [batch, 64, 5, 8] -> flattened to 2560

        Navigation Policy (LSTM-based):
            - Inputs:
                - obs: [batch, 2576] (16 state features + 2560 depth embedding)
                - h_in: [1, batch, 512] (LSTM hidden state)
                - c_in: [1, batch, 512] (LSTM cell state)
            - Outputs:
                - actions: [batch, 3]
                - h_out: [1, batch, 512]
                - c_out: [1, batch, 512]
    """

    def __init__(self, preprocess_model_path, policy_model_path):
        """Initialize learning model with preprocessing and policy networks.

        Args:
            preprocess_model_path: Path to depth image preprocessing model (.onnx)
            policy_model_path: Path to navigation policy model (.onnx)
        """
        # Determine available execution providers
        available_providers = ort.get_available_providers()

        # Prefer CUDA, then TensorRT (Jetson wheels often expose only TensorRT),
        # otherwise CPU.
        if 'CUDAExecutionProvider' in available_providers:
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
            print('\033[92m' + 'Using device: CUDA (ONNX Runtime)' + '\033[0m')
        elif 'TensorrtExecutionProvider' in available_providers:
            providers = ['TensorrtExecutionProvider', 'CPUExecutionProvider']
            print('\033[92m' + 'Using device: TensorRT (ONNX Runtime)' + '\033[0m')
        else:
            providers = ['CPUExecutionProvider']
            print('\033[93m' + 'Using device: CPU (ONNX Runtime)' + '\033[0m')

        # Session options for optimization
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # CPU 推理时少占线程，避免和 Super-LIO/相机/录包抢 CPU
        sess_options.intra_op_num_threads = 4 if providers[0] != 'CPUExecutionProvider' else 2

        # Load ONNX models
        self.preprocess_session = ort.InferenceSession(
            preprocess_model_path, sess_options=sess_options, providers=providers
        )
        self.policy_session = ort.InferenceSession(
            policy_model_path, sess_options=sess_options, providers=providers
        )

        # Get input/output names for the models
        self.preprocess_input_name = self.preprocess_session.get_inputs()[0].name
        self.preprocess_output_name = self.preprocess_session.get_outputs()[0].name

        # Policy model has 3 inputs: obs, h_in, c_in
        # and 3 outputs: actions, h_out, c_out
        self.policy_input_names = {inp.name: inp for inp in self.policy_session.get_inputs()}
        self.policy_output_names = [out.name for out in self.policy_session.get_outputs()]

        # Dynamically detect observation dimension and heading support
        obs_shape = self.policy_session.get_inputs()[0].shape
        self.policy_input_dim = obs_shape[1] if (len(obs_shape) > 1 and isinstance(obs_shape[1], int)) else POLICY_INPUT_DIM
        self.has_heading = (self.policy_input_dim == 2578)
        self.state_dim = 18 if self.has_heading else 16

        # Initialize LSTM hidden states
        self._h_state = np.zeros((1, 1, LSTM_HIDDEN_DIM), dtype=np.float32)
        self._c_state = np.zeros((1, 1, LSTM_HIDDEN_DIM), dtype=np.float32)

        # Policy output scaling
        self._policy_scale = np.array(constants.POLICY_SCALE, dtype=np.float32)

        # Warm up model with a fake run
        self.fake_run_once()

        print('\033[92m' + f'Learning model is ready (ONNX Runtime, state_dim={self.state_dim}, has_heading={self.has_heading}).' + '\033[0m')

    def _resize_bilinear(self, img: np.ndarray, target_size: tuple) -> np.ndarray:
        """Resize image using bilinear interpolation.

        Args:
            img: Input image of shape (H, W)
            target_size: Target size (H, W)

        Returns:
            Resized image of shape (target_H, target_W)
        """
        # cv2.resize expects (width, height), so we reverse target_size
        return cv2.resize(img, (target_size[1], target_size[0]), interpolation=cv2.INTER_LINEAR)

    def depth_preprocess(self, img: np.ndarray) -> np.ndarray:
        """Process depth image through the VAE encoder.

        Args:
            img: Depth image of shape (H, W)

        Returns:
            Flattened latent embedding of shape (2560,)
        """
        # Resize to (40, 64) using bilinear interpolation
        img_resized = self._resize_bilinear(img, (40, 64))

        # Add batch and channel dimensions: (H, W) -> (1, 1, H, W)
        img_tensor = img_resized.astype(np.float32)[np.newaxis, np.newaxis, :, :]

        # Run inference - output is [batch, 64, 5, 8]
        vae_output = self.preprocess_session.run(
            [self.preprocess_output_name],
            {self.preprocess_input_name: img_tensor}
        )[0]

        # Flatten the output: [1, 64, 5, 8] -> [2560]
        return vae_output.flatten()

    def normalize_target_position(self, target_pos_w, robot_pos_w, robot_orientation_w):
        """Normalize target position relative to robot frame.

        Args:
            target_pos_w: Target position in world frame [x, y, z]
            robot_pos_w: Robot position in world frame [x, y, z]
            robot_orientation_w: Robot orientation quaternion [w, x, y, z]

        Returns:
            Tuple of (normalized target position with log distance, target vector in base frame)
        """
        target_pos_w = np.array(target_pos_w, dtype=np.float32)[np.newaxis]
        robot_pos_w = np.array(robot_pos_w, dtype=np.float32)[np.newaxis]
        robot_orientation_w = np.array(robot_orientation_w, dtype=np.float32)[np.newaxis]

        inv_pos, inv_rot = subtract_frame_transforms(robot_pos_w, robot_orientation_w)
        target_vec_b = transform_points(target_pos_w, inv_pos, inv_rot)

        dist = np.linalg.norm(target_vec_b, axis=-1, keepdims=True) + 1e-6
        target_pos = target_vec_b / dist
        dist_log = np.log(dist + 1.0)

        target_pos = np.concatenate((target_pos, dist_log), axis=-1).reshape(-1)
        return target_pos, target_vec_b

    def reset_hidden_state(self):
        """Reset the LSTM hidden states to zeros."""
        self._h_state = np.zeros((1, 1, LSTM_HIDDEN_DIM), dtype=np.float32)
        self._c_state = np.zeros((1, 1, LSTM_HIDDEN_DIM), dtype=np.float32)

    def predict(
        self,
        linear_vel,
        angular_vel,
        gravity_vector,
        last_action,
        target_pos_w,
        robot_pos_w,
        robot_orientation_w,
        depth_image,
        target_yaw_w=None,
        is_reset=False
    ):
        """Run policy inference to get velocity command.

        Args:
            linear_vel: Linear velocity in base frame [vx, vy, vz]
            angular_vel: Angular velocity in base frame [wx, wy, wz]
            gravity_vector: Gravity vector in base frame [gx, gy, gz]
            last_action: Previous action [vx, vy, wz]
            target_pos_w: Target position in world frame
            robot_pos_w: Robot position in world frame
            robot_orientation_w: Robot orientation quaternion [w, x, y, z]
            depth_image: Depth image array
            target_yaw_w: Target yaw heading in world frame (radians)
            is_reset: Whether to reset hidden state

        Returns:
            Tuple of (velocity command, raw action, target vector in base frame)
        """
        # Reset hidden state if requested
        if is_reset:
            self.reset_hidden_state()

        # Preprocess depth image - returns flattened embedding of shape (2560,)
        depth_embedding = self.depth_preprocess(depth_image)

        # Normalize target position
        target_pos_log, target_vec_b = self.normalize_target_position(
            target_pos_w, robot_pos_w, robot_orientation_w
        )

        state_list = (
            list(linear_vel) + list(angular_vel) + list(gravity_vector) +
            list(last_action) + target_pos_log.tolist()
        )

        if self.has_heading:
            if target_yaw_w is not None and robot_orientation_w is not None:
                qw, qx, qy, qz = robot_orientation_w
                robot_yaw = np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
                yaw_err = (target_yaw_w - robot_yaw + np.pi) % (2.0 * np.pi) - np.pi
                target_heading = [float(np.cos(yaw_err)), float(np.sin(yaw_err))]
            else:
                target_heading = [1.0, 0.0]
            state_list.extend(target_heading)

        # Assemble state input tensor: 16 or 18 elements
        state_input = np.array(state_list, dtype=np.float32)

        # Combine state and depth embedding: [16/18] + [2560] = [2576/2578]
        obs = np.concatenate([state_input, depth_embedding])[np.newaxis].astype(np.float32)

        # Run policy inference with LSTM states
        outputs = self.policy_session.run(
            None,
            {
                'obs': obs,
                'h_in': self._h_state,
                'c_in': self._c_state
            }
        )

        raw_action, h_out, c_out = outputs

        # Update LSTM hidden states for next iteration
        self._h_state = h_out
        self._c_state = c_out

        # Apply tanh and scaling
        cmd_vel = np.tanh(raw_action) * self._policy_scale
        cmd_vel = cmd_vel.squeeze(0)
        raw_action = raw_action.squeeze(0)

        return cmd_vel, raw_action, target_vec_b

    def fake_run_once(self):
        """Warm up the model with a dummy inference."""
        linear_vel = [0.0, 0.0, 0.0]
        angular_vel = [0.0, 0.0, 0.0]
        gravity_vector = [0.0, 0.0, -1.0]
        target_pos_w = [1.0, 0.0, 0.0]
        robot_pos_w = [0.0, 0.0, 0.0]
        robot_orientation_w = [1.0, 0.0, 0.0, 0.0]
        last_action = [0.0, 0.0, 0.0]
        depth_image = np.random.rand(600, 960).astype(np.float32)

        cmd_vel, _, _ = self.predict(
            linear_vel,
            angular_vel,
            gravity_vector,
            last_action,
            target_pos_w,
            robot_pos_w,
            robot_orientation_w,
            depth_image,
            target_yaw_w=0.0,
            is_reset=True  # Reset hidden state for warmup
        )
        print(f'Predicted cmd_vel: linear_x={cmd_vel[0]:.4f}, '
              f'linear_y={cmd_vel[1]:.4f}, angular_z={cmd_vel[2]:.4f}')

        # Reset hidden state after warmup so it's clean for actual use
        self.reset_hidden_state()


# --------------------------------------------------------------------------------
# ROS2 Node
# --------------------------------------------------------------------------------
class NavigationPolicyNode(Node):
    def __init__(
        self,
        preprocess_model_path,
        policy_model_path,
        min_depth=constants.DEFAULT_MIN_DEPTH,
        max_depth=constants.DEFAULT_MAX_DEPTH,
        control_frequency=constants.DEFAULT_CONTROL_FREQUENCY,
        arrive_threshold=constants.ARRIVE_GOAL_THRESHOLD,
        use_sim=False
    ):
        """Initialize navigation policy node.

        Args:
            preprocess_model_path: Path to depth preprocessing model
            policy_model_path: Path to navigation policy model
            min_depth: Minimum valid depth value in meters
            max_depth: Maximum valid depth value in meters
            control_frequency: Control loop frequency in Hz
            arrive_threshold: Goal arrival distance threshold in meters
            use_sim: Whether running in simulation mode
        """
        super().__init__('navigation_policy_node')

        # Configuration parameters
        self.use_sim = use_sim
        self.min_depth = min_depth
        self.max_depth = max_depth
        self.control_frequency = control_frequency
        self.odom_ready = False
        self.arrive_goal_threshold = arrive_threshold
        self.arrive_heading_threshold = getattr(constants, 'ARRIVE_HEADING_THRESHOLD', 0.1745)
        self.last_run_time = 0.0
        self.system_delay = constants.JOYSTICK_TIMEOUT

        # Parameters for Global Navigation Integration (GLOBAL_NAV_INTEGRATION_SPEC.md)
        self.declare_parameter('path_topic', getattr(constants, 'DEFAULT_PATH_TOPIC', '/global_path'))
        self.declare_parameter('stop_topic', getattr(constants, 'DEFAULT_STOP_TOPIC', '/mission/control'))
        self.declare_parameter('status_topic', getattr(constants, 'DEFAULT_STATUS_TOPIC', '/local_planner/status'))
        self.declare_parameter('status_msgs_format', getattr(constants, 'DEFAULT_STATUS_MSGS_FORMAT', 'list'))
        self.declare_parameter('start_navi_topic', getattr(constants, 'DEFAULT_START_NAVI_TOPIC', '/startNavi'))
        self.declare_parameter('motion_enable_topic', getattr(constants, 'DEFAULT_MOTION_ENABLE_TOPIC', '/motion_enabled'))
        self.declare_parameter('odom_topic', getattr(constants, 'DEFAULT_ODOM_TOPIC', '/lio/robo/odom'))
        self.declare_parameter('cmd_vel_topic', getattr(constants, 'DEFAULT_CMD_VEL_TOPIC', '/cmd_vel'))
        self.declare_parameter('auto_unlock_bridge', True)
        self.declare_parameter('lookahead_distance', getattr(constants, 'LOOKAHEAD_DISTANCE', 2.0))
        self.declare_parameter('segment_arrive_threshold', getattr(constants, 'SEGMENT_ARRIVE_THRESHOLD', 0.20))
        self.declare_parameter('blocked_timeout', getattr(constants, 'BLOCKED_TIMEOUT', 4.0))
        self.declare_parameter('blocked_dist_threshold', getattr(constants, 'BLOCKED_DIST_THRESHOLD', 0.1))
        self.declare_parameter('blocked_vel_threshold', getattr(constants, 'BLOCKED_VEL_THRESHOLD', 0.1))
        self.declare_parameter('path_start_max_dist', getattr(constants, 'PATH_START_MAX_DIST', 2.5))
        self.declare_parameter('status_heartbeat_frequency', getattr(constants, 'STATUS_HEARTBEAT_FREQUENCY', 1.0))
        self.declare_parameter('camera_timeout', getattr(constants, 'CAMERA_TIMEOUT', 2.0))
        self.declare_parameter('goal_reached_timeout', getattr(constants, 'DEFAULT_GOAL_REACHED_TIMEOUT', 1.0))
        self.declare_parameter('report_failure', getattr(constants, 'REPORT_FAILURE', True))
        # Soft start: limit only speed-up; deceleration/braking stays immediate.
        self.declare_parameter('soft_start_enable', True)
        self.declare_parameter('soft_start_linear_accel', 1.0)  # m/s^2
        self.declare_parameter('soft_start_lateral_accel', 0.6)  # m/s^2
        # Policy output post-processing (live tunable).
        # Single-point defaults are the "B6" setting chosen by the 2026-12-14
        # real-robot A/B tests (3 m straight goal, 3+ runs each):
        #   vy_scale=0.2, wz_scale=0.3  -> lateral RMS -42%, robot yaw range -41%,
        #   actual wz RMS -52%, peak -53%, yaw accel -46% vs historical defaults
        #   (0.6 / 1.0), arrival time +0.3 s; obstacle avoidance still works.
        #   lateral_velocity_limit : clamp |vy| after low-pass/soft-start, m/s; <=0 disables
        #   angular_velocity_limit : clamp |wz| after low-pass/soft-start, rad/s; <=0 disables
        #   backward_velocity_limit : clamp -vx (max reverse speed magnitude) after
        #                             low-pass/soft-start, m/s; <=0 disables. The depth
        #                             camera cannot see behind/sideways, so reverse is
        #                             blind; default 0.1 caps reverse at -0.1 m/s.
        # Scaling keeps the waveform shape (no extra phase lag); limits flat-top peaks.
        self.declare_parameter('lateral_velocity_scale', 0.2)
        self.declare_parameter('lateral_velocity_limit', 0.0)
        self.declare_parameter('angular_velocity_scale', 0.3)
        self.declare_parameter('angular_velocity_limit', 0.0)
        self.declare_parameter('backward_velocity_limit', 0.1)
        # Frame of the odometry twist fed to the policy.
        #   base  = use the message twist as-is (ROS standard: twist is in
        #           child_frame_id; Super-LIO odometryTwists() publishes base axes)
        #   world = historical behaviour: treat the twist as world-frame and
        #           rotate it into base with the current orientation (double
        #           rotation when the publisher already sends base axes)
        self.declare_parameter('odom_twist_frame', 'base')  # world | base
        # Publish a compact JSON trace of every policy step (inputs, raw action,
        # filtered command) for offline attribution; see sru_ws/tools/.
        self.declare_parameter('debug_policy_trace', False)
        self.declare_parameter('debug_policy_trace_topic', '/sru/debug/policy_step')
        self.declare_parameter('path_frame_id', '')
        self.declare_parameter('depth_topic', getattr(constants, 'DEFAULT_DEPTH_TOPIC', '/camera/depth/image_rect_raw'))
        self.declare_parameter('min_depth', float(min_depth))
        self.declare_parameter('max_depth', float(max_depth))

        # VLN base-frame goal streaming (published on the existing /goal_pose topic)
        self.declare_parameter('goal_frame_mode', 'auto')  # auto | base | world
        self.declare_parameter('base_frame_ids', 'base,base_link,base_footprint,body,imu')
        self.declare_parameter('goal_stream_timeout', 0.0)  # 0 disables the stale-goal watchdog
        self.declare_parameter('base_goal_max_distance', 5.0)  # clamp for relative goals (m), 0 disables
        self.declare_parameter('base_goal_arrive_threshold', 0.10)  # arrival radius for VLN points (m)
        # Arrival of base-frame (VLN) goals:
        #   internal = this node stops the robot within base_goal_arrive_threshold
        #   external = the upstream decides arrival and stops the chassis itself
        #              via /motion_enabled; this node keeps following the latest
        #              point and never declares arrival on its own
        self.declare_parameter('goal_arrive_mode', 'internal')  # internal | external

        # Near-goal in-place heading alignment for VLN base-frame points.
        # The policy has no stop-at-goal behaviour and is out of distribution at
        # these ranges, so points closer than near_goal_align_radius are treated
        # as turn commands: only yaw is commanded, linear velocity stays zero.
        # exit_radius > radius adds hysteresis for the 2~5 Hz VLN point stream.
        self.declare_parameter('near_goal_align_enable', True)
        self.declare_parameter('near_goal_align_radius', 0.15)  # enter radius (m, base xy)
        self.declare_parameter('near_goal_align_exit_radius', 0.20)  # leave radius (m)
        self.declare_parameter('near_goal_align_tol', 0.15)  # aligned tolerance (rad)
        self.declare_parameter('near_goal_align_update_deadband', 0.10)  # rad
        self.declare_parameter('near_goal_align_timeout', 10.0)  # s; a 180° turn takes ~7 s

        # Terminal heading alignment parameters
        self.declare_parameter('enable_terminal_heading_align', getattr(constants, 'DEFAULT_ENABLE_TERMINAL_HEADING_ALIGN', True))
        self.declare_parameter('terminal_heading_tol', getattr(constants, 'DEFAULT_TERMINAL_HEADING_TOL', 0.26))
        self.declare_parameter('terminal_heading_kp', getattr(constants, 'DEFAULT_TERMINAL_HEADING_KP', 1.2))
        self.declare_parameter('terminal_heading_deadband', getattr(constants, 'DEFAULT_TERMINAL_HEADING_DEADBAND', 0.12))
        self.declare_parameter('terminal_heading_min_vel', getattr(constants, 'DEFAULT_TERMINAL_HEADING_MIN_VEL', 0.15))
        self.declare_parameter('terminal_heading_max_vel', getattr(constants, 'DEFAULT_TERMINAL_HEADING_MAX_VEL', 0.45))
        self.declare_parameter('terminal_heading_timeout', getattr(constants, 'DEFAULT_TERMINAL_HEADING_TIMEOUT', 5.0))
        self.declare_parameter('terminal_heading_drift_tol', getattr(constants, 'DEFAULT_TERMINAL_HEADING_DRIFT_TOL', 0.40))
        self.declare_parameter('terminal_heading_stable_frames', getattr(constants, 'DEFAULT_TERMINAL_HEADING_STABLE_FRAMES', 2))

        self.path_topic = str(self.get_parameter('path_topic').value)
        self.stop_topic = str(self.get_parameter('stop_topic').value)
        self.status_topic = str(self.get_parameter('status_topic').value)
        self.status_msgs_format = str(self.get_parameter('status_msgs_format').value).strip().lower()
        self.start_navi_topic = str(self.get_parameter('start_navi_topic').value)
        self.motion_enable_topic = str(self.get_parameter('motion_enable_topic').value)
        self.odom_topic = str(self.get_parameter('odom_topic').value)
        self.cmd_vel_topic = str(self.get_parameter('cmd_vel_topic').value)
        self.auto_unlock_bridge = bool(self.get_parameter('auto_unlock_bridge').value)
        self.lookahead_distance = float(self.get_parameter('lookahead_distance').value)
        self.report_failure = bool(self.get_parameter('report_failure').value)
        self.segment_arrive_threshold = float(self.get_parameter('segment_arrive_threshold').value)
        self.blocked_timeout = float(self.get_parameter('blocked_timeout').value)
        self.blocked_dist_threshold = float(self.get_parameter('blocked_dist_threshold').value)
        self.blocked_vel_threshold = float(self.get_parameter('blocked_vel_threshold').value)
        self.path_start_max_dist = float(self.get_parameter('path_start_max_dist').value)
        self.status_heartbeat_freq = float(self.get_parameter('status_heartbeat_frequency').value)
        self.camera_timeout = float(self.get_parameter('camera_timeout').value)
        self.goal_reached_timeout = float(self.get_parameter('goal_reached_timeout').value)
        self.soft_start_enable = bool(self.get_parameter('soft_start_enable').value)
        self.soft_start_linear_accel = float(self.get_parameter('soft_start_linear_accel').value)
        self.soft_start_lateral_accel = float(self.get_parameter('soft_start_lateral_accel').value)
        if self.soft_start_enable:
            self.get_logger().info(
                f'Soft-start: linear_accel<={self.soft_start_linear_accel:.2f}m/s² | '
                f'lateral_accel<={self.soft_start_lateral_accel:.2f}m/s² (deceleration unchanged)'
            )
        self.lateral_velocity_scale = float(self.get_parameter('lateral_velocity_scale').value)
        self.lateral_velocity_limit = float(self.get_parameter('lateral_velocity_limit').value)
        self.angular_velocity_scale = float(self.get_parameter('angular_velocity_scale').value)
        self.angular_velocity_limit = float(self.get_parameter('angular_velocity_limit').value)
        self.backward_velocity_limit = float(self.get_parameter('backward_velocity_limit').value)
        if self.lateral_velocity_scale < 0.0:
            self.get_logger().warn(
                f'Invalid lateral_velocity_scale={self.lateral_velocity_scale}; using 0.2.')
            self.lateral_velocity_scale = 0.2
        if self.angular_velocity_scale < 0.0:
            self.get_logger().warn(
                f'Invalid angular_velocity_scale={self.angular_velocity_scale}; using 0.3.')
            self.angular_velocity_scale = 0.3
        if self.lateral_velocity_limit < 0.0:
            self.lateral_velocity_limit = 0.0
        if self.angular_velocity_limit < 0.0:
            self.angular_velocity_limit = 0.0
        if self.backward_velocity_limit < 0.0:
            self.backward_velocity_limit = 0.0
        self.get_logger().info(
            f'Policy output shaping: vy_scale={self.lateral_velocity_scale:.2f} '
            f'vy_limit={self.lateral_velocity_limit:.2f}m/s | '
            f'wz_scale={self.angular_velocity_scale:.2f} '
            f'wz_limit={self.angular_velocity_limit:.2f}rad/s | '
            f'vx_back_limit={self.backward_velocity_limit:.2f}m/s '
            f'(0 limit = disabled)'
        )
        self.odom_twist_frame = str(self.get_parameter('odom_twist_frame').value).strip().lower()
        if self.odom_twist_frame not in ('world', 'base'):
            self.get_logger().warn(
                f"Unknown odom_twist_frame '{self.odom_twist_frame}', falling back to 'base'.")
            self.odom_twist_frame = 'base'
        self.debug_policy_trace = bool(self.get_parameter('debug_policy_trace').value)
        self.debug_policy_trace_topic = str(
            self.get_parameter('debug_policy_trace_topic').value).strip() or '/sru/debug/policy_step'
        self.get_logger().info(
            f'Odom twist fed to policy as: {self.odom_twist_frame}-frame'
            + (' (ROS child-frame twist is passed through)' if self.odom_twist_frame == 'base'
               else ' (legacy: rotated by orientation; double rotation if publisher sends child axes)')
        )
        self.last_depth_stamp = 0.0
        self.configured_path_frame_id = str(self.get_parameter('path_frame_id').value).strip()
        self.depth_topic = str(self.get_parameter('depth_topic').value).strip()
        self.min_depth = float(self.get_parameter('min_depth').value)
        self.max_depth = float(self.get_parameter('max_depth').value)

        self.goal_frame_mode = str(self.get_parameter('goal_frame_mode').value).strip().lower()
        if self.goal_frame_mode not in ('auto', 'base', 'world'):
            self.get_logger().warn(
                f"Unknown goal_frame_mode '{self.goal_frame_mode}', falling back to 'auto'.")
            self.goal_frame_mode = 'auto'
        self.base_frame_ids = {
            fid.strip() for fid in str(self.get_parameter('base_frame_ids').value).split(',')
            if fid.strip()
        }
        self.goal_stream_timeout = float(self.get_parameter('goal_stream_timeout').value)
        self.base_goal_max_distance = float(self.get_parameter('base_goal_max_distance').value)
        self.base_goal_arrive_threshold = float(self.get_parameter('base_goal_arrive_threshold').value)
        self.goal_arrive_mode = str(self.get_parameter('goal_arrive_mode').value).strip().lower()
        if self.goal_arrive_mode not in ('internal', 'external'):
            self.get_logger().warn(
                f"Unknown goal_arrive_mode '{self.goal_arrive_mode}', falling back to 'internal'.")
            self.goal_arrive_mode = 'internal'
        self.get_logger().info(
            f'Goal input: /goal_pose | frame_mode={self.goal_frame_mode} | '
            f'base_frames={sorted(self.base_frame_ids)} | '
            f'base_arrive={self.base_goal_arrive_threshold:.2f}m | '
            f'arrive_mode={self.goal_arrive_mode} | '
            f'stream_timeout={self.goal_stream_timeout:.2f}s | '
            f'max_base_goal_dist={self.base_goal_max_distance:.2f}m'
        )

        self.enable_terminal_heading_align = bool(self.get_parameter('enable_terminal_heading_align').value)
        self.terminal_heading_tol = float(self.get_parameter('terminal_heading_tol').value)
        self.terminal_heading_kp = float(self.get_parameter('terminal_heading_kp').value)
        self.terminal_heading_deadband = float(self.get_parameter('terminal_heading_deadband').value)
        self.terminal_heading_min_vel = float(self.get_parameter('terminal_heading_min_vel').value)
        self.terminal_heading_max_vel = float(self.get_parameter('terminal_heading_max_vel').value)
        self.terminal_heading_timeout = float(self.get_parameter('terminal_heading_timeout').value)
        self.terminal_heading_drift_tol = float(self.get_parameter('terminal_heading_drift_tol').value)
        self.terminal_heading_stable_frames = int(self.get_parameter('terminal_heading_stable_frames').value)

        self.near_goal_align_enable = bool(self.get_parameter('near_goal_align_enable').value)
        self.near_goal_align_radius = float(self.get_parameter('near_goal_align_radius').value)
        self.near_goal_align_exit_radius = float(self.get_parameter('near_goal_align_exit_radius').value)
        self.near_goal_align_tol = float(self.get_parameter('near_goal_align_tol').value)
        self.near_goal_align_update_deadband = float(self.get_parameter('near_goal_align_update_deadband').value)
        self.near_goal_align_timeout = float(self.get_parameter('near_goal_align_timeout').value)
        if self.near_goal_align_exit_radius <= self.near_goal_align_radius:
            self.get_logger().warn(
                f'near_goal_align_exit_radius ({self.near_goal_align_exit_radius:.2f}m) must be '
                f'> near_goal_align_radius ({self.near_goal_align_radius:.2f}m); using radius + 0.15m.')
            self.near_goal_align_exit_radius = self.near_goal_align_radius + 0.15
        if self.near_goal_align_enable:
            self.get_logger().info(
                f'Near-goal in-place alignment: enter<={self.near_goal_align_radius:.2f}m | '
                f'exit>{self.near_goal_align_exit_radius:.2f}m | '
                f'tol={np.degrees(self.near_goal_align_tol):.1f}° | '
                f'update_deadband={np.degrees(self.near_goal_align_update_deadband):.1f}° | '
                f'timeout={self.near_goal_align_timeout:.1f}s'
            )
        # Live tuning: ros2 param set /navigation_policy_node near_goal_align_radius X
        self.add_on_set_parameters_callback(self._on_parameter_update)

        # Publishers
        self.cmd_vel_publisher = self.create_publisher(
            Twist, '/path_manager/path_manager_ros/nav_vel', 10
        )
        self.cmd_vel_direct_publisher = self.create_publisher(
            Twist, self.cmd_vel_topic, 10
        )
        self.base_vel_publisher = self.create_publisher(
            Twist, '/walle_nav/robot_base_vel', 10
        )
        # Single publisher for all goal poses (moving goal, smart joystick, waypoints)
        self.goal_pose_publisher = self.create_publisher(
            PoseStamped, '/goal_pose', 1
        )
        # Optional per-policy-step trace for offline attribution (disabled by default).
        self.policy_trace_publisher = self.create_publisher(
            String, self.debug_policy_trace_topic, 10
        )

        # Global nav integration publishers (QoS: reliable + transient_local)
        status_qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.status_publisher = self.create_publisher(
            String, self.status_topic, status_qos
        )
        self.start_navi_publisher = self.create_publisher(
            Bool, self.start_navi_topic, 10
        )
        motion_enable_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.motion_enable_publisher = self.create_publisher(
            Bool, self.motion_enable_topic, motion_enable_qos
        )
        # The subscriber must be at least as permissive as the publisher: the
        # chassis bridge's /motion_enabled is VOLATILE by default, and a
        # TRANSIENT_LOCAL request is rejected by QoS compatibility checks, which
        # silently dropped every B/A event (pause was invisible to this node).
        motion_enable_sub_qos = motion_enable_subscription_qos()
        self.lookahead_marker_publisher = self.create_publisher(
            Marker, '/vis/lookahead_goal', 10
        )

        # Visualization publishers
        self.twist_marker_publisher = self.create_publisher(
            Marker, 'vis/twist_cmd_marker', 10
        )
        self.goal_vector_marker_publisher = self.create_publisher(
            Marker, 'vis/goal_vector_marker', 10
        )
        self.moving_goal_marker_publisher = self.create_publisher(
            Marker, 'vis/moving_goal_marker', 10
        )
        self.recorded_waypoints_marker_pub = self.create_publisher(
            Marker, 'vis/recorded_waypoints_marker', 10
        )

        # Subscribers
        self.odom_subscriber = self.create_subscription(
            Odometry, self.odom_topic, self.odom_callback, 10
        )
        if self.odom_topic != '/loc/robo/odom':
            self.loc_odom_subscriber = self.create_subscription(
                Odometry, '/loc/robo/odom', self.loc_odom_callback, 10
            )
        else:
            self.loc_odom_subscriber = None
        self._setup_depth_subscriptions()
        self.joy_subscriber = self.create_subscription(
            Joy, '/rsl_joy', self.joy_callback, 10
        )
        self.target_position_subscriber = self.create_subscription(
            PoseStamped, '/goal_pose', self.target_position_callback, 10
        )
        self.cur_goal_subscriber = self.create_subscription(
            PoseStamped, '/cur_goal', self.target_position_callback, 10
        )
        self.goal_3d_subscriber = self.create_subscription(
            PoseStamped, '/goal_3d', self.target_position_callback, 10
        )

        # Global path and mission control subscribers
        self.path_subscriber = self.create_subscription(
            Path, self.path_topic, self.global_path_callback, 10
        )
        self.stop_subscriber = self.create_subscription(
            String, self.stop_topic, self.mission_control_callback, 10
        )
        self.motion_enable_subscriber = self.create_subscription(
            Bool, self.motion_enable_topic, self.motion_enable_callback, motion_enable_sub_qos
        )

        # Utilities
        self.bridge = CvBridge()
        self.model = LearningModel(
            preprocess_model_path=preprocess_model_path,
            policy_model_path=policy_model_path
        )
        self.waypoint_manager = WaypointManager(self.get_logger())
        self.visualization_manager = VisualizationManager(self)

        # Global navigation components
        self.path_tracker = PathSegmentTracker(self.get_logger())
        self.blocked_detector = BlockedDetector(
            timeout=self.blocked_timeout,
            dist_threshold=self.blocked_dist_threshold,
            vel_threshold=self.blocked_vel_threshold
        )
        self.state = NavState.IDLE
        self.error_msg = ""
        self.goal_reached_latched = False
        self.chassis_unlocked = False

        # TF2 buffer & listener for coordinate transforms
        self.has_tf2 = HAS_TF2
        if self.has_tf2:
            try:
                self.tf_buffer = tf2_ros.Buffer()
                self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
            except Exception as e:
                self.get_logger().warn(f'Failed to initialize tf2_ros: {e}')
                self.has_tf2 = False
                self.tf_buffer = None
                self.tf_listener = None
        else:
            self.tf_buffer = None
            self.tf_listener = None

        # State variables - Robot state
        self.map_frame_id = None
        self.robot_frame_id = None
        self.robot_odom_time = 0.0
        self.robot_pos_w = None
        self.robot_orientation_w = None
        self.robot_pos_map = None
        self.robot_orientation_map = None
        self.linear_vel_w = None
        self.angular_vel_w = None
        self.linear_vel = None
        self.angular_vel = None
        self.gravity_vector = None
        self.depth_image = None
        self.last_depth_time = None
        self.last_state_change_time = time.time()

        # State variables - Navigation
        self.target_pos_w = None
        self.target_yaw_w = None
        self.last_target_pos = None
        self.is_reset_hidden_state = False
        self.last_action = self._reset_last_action()
        self.prev_cmd = np.zeros(3)  # For low-pass filtering
        self.is_abort_goal = False

        # VLN base-frame goal stream state
        self.goal_is_relative = False   # True while following base-frame (VLN) goals
        self.last_goal_rx_time = None   # wall-clock time of the latest base-frame goal
        self.user_pause_latched = False  # True after B / motion-disable / mission pause
        self.mission_pause_latched = False  # True only after /mission/control pause (SCAN-aligned stopped semantics)
        # /motion_enabled gate state. The node does not open this gate at
        # startup, so assume closed until an explicit enable arrives. While the
        # gate is closed the robot physically cannot move, so a "no progress"
        # window is not a blockage and must never be reported as FAILED.
        self.chassis_motion_enabled = False

        # Terminal heading alignment state
        self.is_aligning_heading = False
        self.heading_align_target_yaw = None
        self.heading_align_terminal_pos = None
        self.heading_align_start_time = None
        self.heading_align_stable_count = 0
        # None = use the world/odom pose (single goals); a frame name = use that frame (global paths).
        self.heading_align_frame_id = None
        # Whether the active single goal carries an explicit heading constraint.
        self.goal_has_heading = False

        # VLN near-goal in-place alignment state. While active the policy is
        # bypassed and only yaw is commanded (linear velocity stays zero).
        self.near_goal_align_active = False
        self.near_goal_align_target_yaw = None  # world/odom frame yaw
        self.near_goal_align_start_time = None
        self.near_goal_align_stable_count = 0
        self.near_goal_align_done = False
        self.near_goal_align_timed_out = False

        # Joystick state
        self.joy_linear_x = 0.0
        self.joy_linear_y = 0.0
        self.joy_angular_z = 0.0
        self.cmd_vel_ratio = 1.0
        self.joy_time = time.time()
        self.last_trigger_time = time.time()
        self.joy_active = False

        # Moving goal state
        self.moving_goal_delta = [0.0, 0.0, 0.0]

        # Smart joystick state
        self.smart_joystick_goal = [0.0, 0.0, 0.0]
        self.prev_smart_joystick_goal = [0.0, 0.0, 0.0]
        self.smart_joystick_mode_active = False
        self.smart_joystick_goal_aborted = False
        self.latest_joystick_axes = [0.0, 0.0, 0.0]

        # Timers
        self.create_timer(constants.WAYPOINT_PUBLISH_INTERVAL, self.publish_recorded_waypoints)
        self.create_timer(constants.TARGET_VECTOR_PUBLISH_INTERVAL, self.publish_target_vector)
        smart_joystick_interval = 1.0 / constants.SMART_JOYSTICK_UPDATE_FREQUENCY
        self.create_timer(smart_joystick_interval, self.update_smart_joystick_goal)

        # 1Hz status heartbeat timer (GLOBAL_NAV_INTEGRATION_SPEC.md)
        status_heartbeat_interval = 1.0 / max(0.1, self.status_heartbeat_freq)
        self.create_timer(status_heartbeat_interval, self.publish_status_heartbeat)

        # 5Hz sensor watchdog timer (monitors depth camera frames)
        self.create_timer(0.2, self.check_sensor_health)

        # 10Hz VLN goal-stream watchdog: brake when no new base-frame goal arrives
        self.create_timer(0.1, self.check_goal_stream_timeout)

        # Initial status broadcast: IDLE
        self.publish_status_message()

        self.get_logger().info(
            '\033[92m' +
            f'Navigation policy node ready (Global Nav Segmented Mode active, state={self.state.value}).' +
            '\033[0m'
        )

    def odom_callback(self, odom_msg: Odometry):
        """Process odometry messages and update robot state.

        Args:
            odom_msg: Odometry message from the localization system
        """
        # 1) Update "time" from odom header
        self.robot_odom_time = odom_msg.header.stamp.sec + odom_msg.header.stamp.nanosec * 1e-9

        # 2) Frame IDs (once)
        if self.map_frame_id is None:
            self.map_frame_id = odom_msg.header.frame_id
        if self.robot_frame_id is None:
            self.robot_frame_id = odom_msg.child_frame_id

        # 3) Store robot position & orientation
        _qw = odom_msg.pose.pose.orientation.w
        _qx = odom_msg.pose.pose.orientation.x
        _qy = odom_msg.pose.pose.orientation.y
        _qz = odom_msg.pose.pose.orientation.z
        _q_norm_sq = _qw * _qw + _qx * _qx + _qy * _qy + _qz * _qz
        if (not np.isfinite(_q_norm_sq)) or _q_norm_sq < 1e-12:
            # Super-LIO may publish a not-yet-initialized identity-less pose at startup.
            # Do not feed a zero-norm quaternion to scipy; wait for a valid odometry.
            if not getattr(self, 'odom_ready', False):
                self.get_logger().warn('Waiting for valid odometry orientation (zero-norm quaternion received).')
            return
        self.robot_pos_w = [
            odom_msg.pose.pose.position.x,
            odom_msg.pose.pose.position.y,
            odom_msg.pose.pose.position.z
        ]
        self.robot_orientation_w = [_qw, _qx, _qy, _qz]

        # 4) Extract raw linear & angular vel from odom (child-frame twist).
        #    ROS convention: odom.twist is expressed in child_frame_id axes;
        #    Super-LIO's odometryTwists() publishes base-frame axes.
        self.linear_vel_w = [
            odom_msg.twist.twist.linear.x,
            odom_msg.twist.twist.linear.y,
            odom_msg.twist.twist.linear.z
        ]
        self.angular_vel_w = [
            odom_msg.twist.twist.angular.x,
            odom_msg.twist.twist.angular.y,
            odom_msg.twist.twist.angular.z
        ]
        self.odom_twist_raw = list(self.linear_vel_w) + list(self.angular_vel_w)

        # 5) Feed the twist in the robot (base) frame to the policy.
        if self.use_sim or self.odom_twist_frame == 'base':
            self.linear_vel = list(self.linear_vel_w)
            self.angular_vel = list(self.angular_vel_w)
        else:
            self.linear_vel = self.convert_vel_frame(self.linear_vel_w, self.robot_orientation_w)
            self.angular_vel = self.convert_vel_frame(self.angular_vel_w, self.robot_orientation_w)

        # 6) Publish "converted" base velocity
        self.publish_base_vel(self.linear_vel, self.angular_vel)

        # 7) Compute projected gravity vector in base frame
        self.gravity_vector = self.projected_gravity_vector(self.robot_orientation_w)

        # 8) Mark that odom is now available and set the navigation gate.
        #    /motion_enabled is deliberately NOT opened here: the platform may
        #    not be ready to move at startup. The motion gate opens only on an
        #    explicit START/A press (or an external /motion_enabled=True).
        if not self.odom_ready:
            self.odom_ready = True
            if self.auto_unlock_bridge and not self.chassis_unlocked:
                self.unlock_chassis(open_motion_gate=False)

        if odom_msg.header.frame_id == 'map':
            self.robot_pos_map = list(self.robot_pos_w)
            self.robot_orientation_map = list(self.robot_orientation_w)

    def loc_odom_callback(self, odom_msg: Odometry):
        """Process map-localized odometry from /loc/robo/odom in 'map' frame."""
        self.robot_pos_map = [
            odom_msg.pose.pose.position.x,
            odom_msg.pose.pose.position.y,
            odom_msg.pose.pose.position.z
        ]
        self.robot_orientation_map = [
            odom_msg.pose.pose.orientation.w,
            odom_msg.pose.pose.orientation.x,
            odom_msg.pose.pose.orientation.y,
            odom_msg.pose.pose.orientation.z
        ]

    def get_robot_pose_in_frame(self, target_frame: str = 'map'):
        """Query the robot pose in the requested frame (default 'map').
        Prioritizes /loc/robo/odom when target_frame == 'map', then TF2 lookup, then fallback to odom."""
        if target_frame == 'map' and self.robot_pos_map is not None:
            return self.robot_pos_map, self.robot_orientation_map
        if self.map_frame_id == target_frame and self.robot_pos_w is not None:
            return self.robot_pos_w, self.robot_orientation_w
        if self.has_tf2 and self.tf_buffer is not None:
            try:
                base_frame = self.robot_frame_id if self.robot_frame_id else 'base'
                tf_stamped = self.tf_buffer.lookup_transform(
                    target_frame, base_frame, rclpy.time.Time(),
                    timeout=Duration(seconds=0.05)
                )
                pos = [
                    tf_stamped.transform.translation.x,
                    tf_stamped.transform.translation.y,
                    tf_stamped.transform.translation.z
                ]
                ori = [
                    tf_stamped.transform.rotation.w,
                    tf_stamped.transform.rotation.x,
                    tf_stamped.transform.rotation.y,
                    tf_stamped.transform.rotation.z
                ]
                return pos, ori
            except Exception:
                pass
        return self.robot_pos_w, self.robot_orientation_w

    def unlock_chassis(self, open_motion_gate=True):
        """Set the navigation gate; open the motion gate only when asked to.

        Startup calls this with ``open_motion_gate=False`` so only
        ``/startNavi`` is set: the platform may not be ready to move yet, and
        ``/motion_enabled`` must come from an explicit START/A press.
        """
        if getattr(self, 'user_pause_latched', False):
            # Never let the auto-unlock publish undo a manual pause (B): its own
            # /motion_enabled=True would otherwise come back to this node and
            # resume the paused path.
            self.get_logger().warn(
                '\033[93m[Auto-Unlock] Skipped: manual pause is latched; press A to resume.\033[0m'
            )
            return
        msg = Bool()
        msg.data = True
        if hasattr(self, 'start_navi_publisher') and self.start_navi_publisher is not None:
            self.start_navi_publisher.publish(msg)
        self.chassis_unlocked = True
        if not open_motion_gate:
            self.get_logger().info(
                '\033[92m' + f'[Auto-Unlock] {self.start_navi_topic} set True; '
                f'{self.motion_enable_topic} left to START/A.\033[0m'
            )
            return
        if hasattr(self, 'motion_enable_publisher') and self.motion_enable_publisher is not None:
            self.motion_enable_publisher.publish(msg)
        self.chassis_motion_enabled = True
        self.get_logger().info(
            '\033[92m' + f'[Auto-Unlock] Chassis gate unlocked: published {self.motion_enable_topic} & {self.start_navi_topic} = True' + '\033[0m'
        )

    def lock_chassis(self):
        """Lock chassis gate by publishing False to /motion_enabled and /startNavi on shutdown."""
        if self.auto_unlock_bridge and getattr(self, 'chassis_unlocked', False):
            self.chassis_unlocked = False
            self.chassis_motion_enabled = False
            try:
                msg = Bool()
                msg.data = False
                if rclpy.ok() and getattr(self, 'motion_enable_publisher', None) is not None:
                    self.motion_enable_publisher.publish(msg)
                if rclpy.ok() and getattr(self, 'start_navi_publisher', None) is not None:
                    self.start_navi_publisher.publish(msg)
                if rclpy.ok():
                    self.get_logger().info(
                        f'[Auto-Unlock] Chassis gate locked: published {self.motion_enable_topic} & {self.start_navi_topic} = False'
                    )
            except Exception:
                pass

    def motion_enable_callback(self, msg: Bool):
        """Handle chassis motion enable/disable events from /motion_enabled.

        Triggered when:
        1. Unitree wireless remote controller button B is pressed -> msg.data = False (emergency stop)
        2. Unitree wireless remote controller button A is pressed -> msg.data = True (resume motion)
        3. External safety monitor or bridge toggles motion enable.

        B only emergency-stops the chassis; it does not abort the task. The
        state therefore deliberately stays RUNNING (the platform keeps
        reporting ``running`` because the mission is still in progress) and the
        stall detector is kept fresh while the gate is closed, so an emergency
        stop can never be reported as FAILED. A re-opens the gate and restarts
        the 4.0 s stall window: only if the robot still makes no progress after
        A does the normal ``failed`` verdict apply.
        """
        enabled = bool(msg.data)
        self.chassis_motion_enabled = enabled
        now = time.monotonic()
        # A duplicate is the same A press delivered twice (two bridges) or a
        # replayed sample; it must not count as a new resume request.
        duplicate_true = enabled and (now - getattr(
            self, '_last_motion_enable_true_time', -1.0e9)) < 0.4
        if enabled:
            self._last_motion_enable_true_time = now
        self.get_logger().info(
            f'[MotionGate] {self.motion_enable_topic}={enabled} (state={self.state.value})'
        )

        if not enabled:
            self.user_pause_latched = True
            self.is_abort_goal = False
            # B = chassis emergency stop, not a task abort: brake, retain the
            # path, and keep the reported state (RUNNING while a task is in
            # progress). The control loop resets the stall window every cycle
            # while the gate is closed, so this can never trip FAILED.
            self._stop_robot()
            if hasattr(self, 'blocked_detector') and hasattr(self, 'path_tracker') and self.path_tracker.has_path():
                self.blocked_detector.reset(self.robot_odom_time, self.path_tracker.current_progress)
            self.get_logger().warn(
                '\033[93m[MotionGate] Chassis motion disabled by remote B: emergency stop '
                f'(cmd_vel=0, path retained in memory); state stays {self.state.value} and '
                'will never be reported as FAILED. Press A to resume.\033[0m'
            )
            return

        # A duplicate True must never undo an explicit pause: it would clear
        # the latch while the chassis gate is still closed.
        if self.state == NavState.STOPPED and self.user_pause_latched and duplicate_true:
            self.get_logger().info(
                '\033[93m[MotionGate] Duplicate /motion_enabled=True while paused: ignored '
                '(only a fresh A press resumes).\033[0m'
            )
            return
        self.mission_pause_latched = False
        if self.state == NavState.STOPPED:
            # STOPPED is only reached through an explicit /mission/control
            # pause now; A resumes it exactly as before.
            self.user_pause_latched = False
            if hasattr(self, 'path_tracker') and self.path_tracker.has_path():
                self.is_abort_goal = False
                self.goal_reached_latched = False
                tracking_frame = getattr(self.path_tracker, 'frame_id', 'map') if hasattr(self, 'path_tracker') else 'map'
                pos_in_frame, _ = self.get_robot_pose_in_frame(tracking_frame) if hasattr(self, 'get_robot_pose_in_frame') else (None, None)
                pos_check = pos_in_frame if pos_in_frame is not None else self.robot_pos_w
                if pos_check is not None:
                    self.path_tracker.realign_to_robot(pos_check[:2])
                if hasattr(self, 'blocked_detector'):
                    self.blocked_detector.reset(self.robot_odom_time, self.path_tracker.current_progress)
                self.set_state(NavState.RUNNING, reason="Chassis motion resumed by remote A button (/motion_enabled=True)")
                self.get_logger().info(
                    '\033[92m[MotionGate] Chassis motion enabled: Resumed path tracking -> RUNNING!\033[0m'
                )
            else:
                self.set_state(NavState.IDLE, reason="Chassis motion enabled with no active path -> IDLE")
        else:
            # Fresh A edge in any other state (typically the B emergency stop
            # left us in RUNNING): clear the pause intent and restart the stall
            # window so the 4.0 s "no movement -> FAILED" rule starts from A.
            self.user_pause_latched = False
            if self.state == NavState.RUNNING and hasattr(self, 'path_tracker') and self.path_tracker.has_path():
                tracking_frame = getattr(self.path_tracker, 'frame_id', 'map')
                pos_in_frame, _ = self.get_robot_pose_in_frame(tracking_frame) if hasattr(self, 'get_robot_pose_in_frame') else (None, None)
                pos_check = pos_in_frame if pos_in_frame is not None else self.robot_pos_w
                if pos_check is not None:
                    self.path_tracker.realign_to_robot(pos_check[:2])
                if hasattr(self, 'blocked_detector'):
                    self.blocked_detector.reset(self.robot_odom_time, self.path_tracker.current_progress)
                self.get_logger().info(
                    '\033[92m[MotionGate] Chassis motion enabled by remote A: robot resumes RUNNING '
                    f'(stall watchdog re-armed, {self.blocked_timeout:.1f}s without motion -> FAILED).\033[0m'
                )
            else:
                self.get_logger().info(
                    f'[MotionGate] Chassis motion enabled by remote A: pause latch cleared '
                    f'(state stays {self.state.value}).'
                )

    def set_state(self, new_state: NavState, reason: str = "", error_msg: str = ""):
        """Transition navigation state and trigger immediate event-driven status dispatch."""
        # ERROR is a latched terminal state (matches SCAN-Planner): the only way
        # out is restarting the node. Never let pause/resume/goal clear it.
        if self.state == NavState.ERROR and new_state != NavState.ERROR:
            self.get_logger().error(
                '\033[91m[NavState] Refused transition error -> ' + new_state.value +
                (f' ({reason})' if reason else '') +
                '. ERROR is latched; restart the navigation node to clear it.\033[0m'
            )
            return
        # STOPPED is a pause latch: per the state diagram its only exit is an
        # explicit resume (A / "resume") back to RUNNING. Never let it fall
        # through into FAILED, no matter which watchdog fires.
        if self.state == NavState.STOPPED and new_state == NavState.FAILED:
            self.get_logger().error(
                '\033[91m[NavState] Refused illegal transition stopped -> failed'
                + (f' ({reason})' if reason else '')
                + '. STOPPED can only be resumed explicitly (A / resume).\033[0m'
            )
            return
        # While the chassis motion gate is closed (B / external motion
        # disable) the robot is not allowed to move, so a stalled-task verdict
        # would be false: keep the state untouched until A re-opens the gate.
        if new_state == NavState.FAILED and not getattr(self, 'chassis_motion_enabled', True):
            self.get_logger().warn(
                '\033[93m[NavState] Ignored failed while chassis motion is disabled by B'
                + (f' ({reason})' if reason else '')
                + '. The task stays in its current state; press A to resume.\033[0m'
            )
            return
        if new_state == NavState.ERROR:
            new_msg = error_msg if error_msg else "unknown"
        elif new_state == NavState.FAILED:
            new_msg = error_msg if error_msg else (reason or "failed")
        else:
            new_msg = ""
        if self.state != new_state or (new_state in (NavState.ERROR, NavState.FAILED) and new_msg != self.error_msg):
            old_state = self.state
            self.state = new_state
            self.last_state_change_time = time.time()
            self.error_msg = new_msg

            if new_state == NavState.GOAL_REACHED:
                self.goal_reached_latched = True
            else:
                self.goal_reached_latched = False

            self.get_logger().info(
                f'\033[96m[NavState] Transition: {old_state.value} -> {new_state.value}' +
                (f' ({reason})' if reason else '') +
                (f' [msgs="{self.error_msg}"]' if self.error_msg else '') + '\033[0m'
            )
            # Immediate millisecond-level event dispatch on state transition
            self.publish_status_message()

    def _has_active_task(self):
        """True when a path or goal is currently being tracked (SCAN has_task)."""
        tracker = getattr(self, 'path_tracker', None)
        for method in ('is_active', 'has_path'):
            fn = getattr(tracker, method, None)
            if callable(fn):
                try:
                    if fn():
                        return True
                except Exception:
                    pass
        return getattr(self, 'target_pos_w', None) is not None

    def _report_failed_and_idle(self, reason):
        """SCAN-Planner-compatible failed event: one failed frame, then clear task and go idle."""
        self._stop_robot()
        self.set_state(NavState.FAILED, reason=reason)
        tracker = getattr(self, 'path_tracker', None)
        if tracker is not None and hasattr(tracker, 'clear'):
            tracker.clear()
        self.target_pos_w = None
        self.target_yaw_w = None
        self.is_aligning_heading = False
        for attr in ('heading_align_target_yaw', 'heading_align_terminal_pos',
                     'heading_align_start_time', 'heading_align_frame_id'):
            if hasattr(self, attr):
                setattr(self, attr, None)
        if hasattr(self, 'heading_align_stable_count'):
            self.heading_align_stable_count = 0
        if hasattr(self, 'goal_has_heading'):
            self.goal_has_heading = False
        if hasattr(self, 'last_target_pos'):
            self.last_target_pos = None
        if hasattr(self, 'is_reset_hidden_state'):
            self.is_reset_hidden_state = True
        if hasattr(self, 'slope_gate'):
            self.slope_gate.reset()
        if hasattr(self, '_reset_near_goal_align'):
            try:
                self._reset_near_goal_align(reset_policy_state=False)
            except Exception:
                pass
        if hasattr(self, '_reset_last_action'):
            try:
                self.last_action = self._reset_last_action()
            except Exception:
                pass
        if hasattr(self, 'blocked_detector'):
            self.blocked_detector.reset(self.robot_odom_time, 0.0)
        self.set_state(NavState.IDLE, reason="Failed reported, task cleared")

    def check_sensor_health(self):
        """Safety watchdog: monitor depth camera frames and trigger error on timeout."""
        if self.state == NavState.RUNNING:
            now = time.time()
            if self.last_depth_time is None:
                elapsed = now - self.last_state_change_time
            else:
                elapsed = now - self.last_depth_time

            if elapsed > self.camera_timeout:
                if self.report_failure:
                    self._stop_robot()
                    self.set_state(
                        NavState.ERROR,
                        reason=f"Camera depth frame timeout ({elapsed:.1f}s > {self.camera_timeout:.1f}s)",
                        error_msg="camera_lost"
                    )
                    self.get_logger().error(
                        '\033[91m' +
                        f'[Safety Watchdog] Camera depth frames lost ({elapsed:.1f}s > {self.camera_timeout:.1f}s)! Robot stopped, state -> ERROR (msgs="camera_lost").' +
                        '\033[0m'
                    )
                else:
                    self.get_logger().warn(
                        f'[Safety Watchdog] Camera depth frame delayed ({elapsed:.1f}s > {self.camera_timeout:.1f}s), waiting for frame (report_failure=False)...',
                        throttle_duration_sec=3.0
                    )

    def check_goal_stream_timeout(self):
        """Brake when the optional VLN goal-stream watchdog expires.

        Position-based arrival (``base_goal_arrive_threshold``) is the primary
        stop condition for base-frame goals. This watchdog is disabled by
        default (``goal_stream_timeout <= 0``) and only exists as an optional
        safety net for upstreams that stop publishing without reaching a point.
        """
        if not self.goal_is_relative or self.goal_stream_timeout <= 0.0:
            return
        # During in-place heading alignment the alignment watchdog owns the
        # timeout; a stale point stream must not brake the rotating robot.
        if self.is_aligning_heading:
            return
        if self.last_goal_rx_time is None or self.state != NavState.RUNNING:
            return

        age = time.time() - self.last_goal_rx_time
        if age <= self.goal_stream_timeout:
            return

        try:
            # Stale stream: brake immediately and drop the expired target so a
            # later joystick resume cannot chase an outdated VLN point.
            self._stop_robot()
            self.target_pos_w = None
            self.target_yaw_w = None
            self.last_target_pos = None
            self.last_action = self._reset_last_action()
            self.goal_is_relative = False
            self.last_goal_rx_time = None
            self.is_aligning_heading = False
            self._reset_near_goal_align(reset_policy_state=False)
            self.heading_align_frame_id = None
            self.goal_has_heading = False
            self.set_state(
                NavState.STOPPED,
                reason=(f"VLN goal stream stale ({age:.2f}s > {self.goal_stream_timeout:.2f}s): "
                        "braked, waiting for the next VLN goal")
            )
            self.get_logger().warn(
                '\033[93m' +
                f'[VLN Watchdog] No new base-frame goal for {age:.2f}s: robot braked, state -> STOPPED. '
                'Waiting for the next VLN goal.'
                '\033[0m'
            )
        except Exception:
            import traceback
            self.get_logger().error(f'[VLN Watchdog] exception while braking:\n{traceback.format_exc()}')

    def format_status_json(self) -> str:
        """Format current state as standard JSON string per local_planner_status_diagram (1).html:
        {"state":"<state>", "msgs":[]} (where msgs is a real JSON array []).
        Compatible with multiple msgs styles via self.status_msgs_format:
          - 'list' / 'array' (default): non-error -> [], error/failed -> [error_msg]
          - 'string_brackets': non-error -> "[]", error/failed -> '["error_msg"]'
          - 'empty_string': non-error -> "", error/failed -> error_msg
        """
        curr_state_val = self.state.value
        is_error = (self.state in (NavState.ERROR, NavState.FAILED) and bool(self.error_msg))

        # If failure reporting is suppressed by user request, never report 'error' or 'failed'
        if not self.report_failure and self.state in (NavState.ERROR, NavState.FAILED):
            curr_state_val = NavState.RUNNING.value if self.path_tracker.is_active() else NavState.IDLE.value
            is_error = False

        if self.status_msgs_format in ('string_brackets', 'string_array'):
            msgs_val = json.dumps([self.error_msg]) if is_error else "[]"
        elif self.status_msgs_format in ('empty_string', 'string_empty', 'empty'):
            msgs_val = self.error_msg if is_error else ""
        elif self.status_msgs_format == 'brackets_all':
            msgs_val = f"[{self.error_msg}]" if is_error else "[]"
        else:
            # Default: 'list' (matches local_planner_status_diagram (1).html: msgs is real JSON array [])
            msgs_val = [self.error_msg] if is_error else []

        status_dict = {
            "state": curr_state_val,
            "msgs": msgs_val
        }
        return json.dumps(status_dict, separators=(',', ':'))

    def publish_status_message(self):
        """Publish current state as JSON to status topic (/local_planner/status)."""
        msg = String()
        msg.data = self.format_status_json()
        self.status_publisher.publish(msg)

    def publish_status_heartbeat(self):
        """Periodic 1Hz heartbeat to publish current state if unchanged.
        Per specification: running / idle / stopped / error repeat at 1Hz.
        """
        if self.state == NavState.GOAL_REACHED:
            self.set_state(NavState.IDLE, reason="Auto transition to IDLE")
            return
        self.publish_status_message()

    def _stop_robot(self):
        """Immediately brake and publish zero velocity to cmd_vel topics."""
        twist = Twist()
        twist.linear.x = 0.0 + self.joy_linear_x
        twist.linear.y = 0.0 + self.joy_linear_y
        twist.angular.z = 0.0 + self.joy_angular_z
        self.prev_cmd = np.zeros(3)
        self.cmd_vel_publisher.publish(twist)
        self.cmd_vel_direct_publisher.publish(twist)

    def _finish_terminal_goal(self, reason="Terminal goal reached"):
        """Finish the terminal goal, actively brake, clear tracking, and transition state."""
        self._stop_robot()
        self.goal_is_relative = False
        self.last_goal_rx_time = None
        self.is_aligning_heading = False
        self._reset_near_goal_align(reset_policy_state=False)
        self.heading_align_target_yaw = None
        self.heading_align_terminal_pos = None
        self.heading_align_start_time = None
        self.heading_align_stable_count = 0
        self.heading_align_frame_id = None
        self.goal_has_heading = False
        self.path_tracker.clear()
        self.target_pos_w = None
        self.target_yaw_w = None
        self.last_action = self._reset_last_action()
        if hasattr(self, 'slope_gate'):
            self.slope_gate.reset()
        self.set_state(NavState.GOAL_REACHED, reason=reason)
        self.get_logger().info(
            '\033[92m' +
            f'[Path] {reason}! Actively braked (/cmd_vel=0), state -> GOAL_REACHED.' +
            '\033[0m'
        )
        self.set_state(NavState.IDLE, reason="Goal reached reported, immediate transition to IDLE")

    def _handle_terminal_heading_alignment(self, frame_id=None):
        """Execute in-place heading alignment with deadband compensation and low-pass filtering.

        ``frame_id=None`` uses the world/odom pose (single-goal heading is
        expressed in that frame); passing a frame name uses the localized pose
        in that frame (global-path terminal heading).
        """
        if frame_id is None:
            curr_robot_pos = self.robot_pos_w
            curr_robot_ori = self.robot_orientation_w
        else:
            pos_in_frame, ori_in_frame = (
                self.get_robot_pose_in_frame(frame_id) if hasattr(self, 'get_robot_pose_in_frame') else (None, None)
            )
            curr_robot_pos = pos_in_frame if pos_in_frame is not None else self.robot_pos_w
            curr_robot_ori = ori_in_frame if ori_in_frame is not None else self.robot_orientation_w
        if curr_robot_pos is None or curr_robot_ori is None:
            self._stop_robot()
            return

        # Calculate yaw error (wrap to [-pi, pi])
        qw, qx, qy, qz = (
            float(curr_robot_ori[0]), float(curr_robot_ori[1]),
            float(curr_robot_ori[2]), float(curr_robot_ori[3])
        )
        robot_yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        target_yaw = self.heading_align_target_yaw

        yaw_err = math.atan2(math.sin(target_yaw - robot_yaw), math.cos(target_yaw - robot_yaw))

        # 4. Check convergence
        if abs(yaw_err) <= self.terminal_heading_tol:
            self.heading_align_stable_count += 1
            if self.heading_align_stable_count >= self.terminal_heading_stable_frames:
                deg_err = math.degrees(abs(yaw_err))
                self.get_logger().info(
                    '\033[92m' +
                    f'[TerminalHeading] Heading aligned! Error={deg_err:.1f}° <= {math.degrees(self.terminal_heading_tol):.1f}°. '
                    '\033[0m'
                )
                self._finish_terminal_goal(
                    reason=f"Terminal goal reached and heading aligned (err={deg_err:.1f}° <= {math.degrees(self.terminal_heading_tol):.1f}°)"
                )
                return
        else:
            self.heading_align_stable_count = 0

        # 5. Smooth P control with deadband compensation and clamp
        abs_err = abs(yaw_err)
        sign = 1.0 if yaw_err >= 0.0 else -1.0
        raw_wz = abs_err * self.terminal_heading_kp + self.terminal_heading_deadband
        wz_mag = float(np.clip(raw_wz, self.terminal_heading_min_vel, self.terminal_heading_max_vel))
        target_wz = sign * wz_mag

        # Smooth low-pass filtering using constants.LOW_PASS_FILTER_COEF
        filter_coef = np.array(constants.LOW_PASS_FILTER_COEF)
        cmd_vec = np.array([0.0, 0.0, target_wz])
        filt_model = filter_coef * cmd_vec + (1.0 - filter_coef) * self.prev_cmd
        self.prev_cmd = filt_model

        twist = Twist()
        twist.linear.x = 0.0 + self.joy_linear_x
        twist.linear.y = 0.0 + self.joy_linear_y
        twist.angular.z = float(filt_model[2]) + self.joy_angular_z

        self.cmd_vel_publisher.publish(twist)
        self.cmd_vel_direct_publisher.publish(twist)

        # Publish visualization markers
        self.visualization_manager.publish_twist_marker(
            twist, self.robot_odom_time, self.robot_frame_id, self.twist_marker_publisher
        )

        self.get_logger().info(
            f'[TerminalHeading] Aligning: err={math.degrees(yaw_err):.1f}°, target_wz={target_wz:.2f}rad/s, filt_wz={twist.angular.z:.2f}rad/s',
            throttle_duration_sec=0.5
        )

    def _is_repeated_goal_during_alignment(self, target_pos_w, target_yaw, has_heading):
        """Whether a newly received goal is the one we are already aligning to.

        VLN typically keeps publishing the final point at 2~5 Hz. Re-latching it
        every message would restart the in-place turn forever (the relative
        heading is re-evaluated against the rotating robot), so near-identical
        points are swallowed while alignment is in progress. A genuinely new
        point, or a different requested heading, still cancels the alignment.
        """
        if not self.is_aligning_heading or self.heading_align_terminal_pos is None:
            return False
        if target_pos_w is None or len(target_pos_w) < 2:
            return False

        radius = max(float(self.base_goal_arrive_threshold), 0.10)
        dist = float(np.linalg.norm(
            np.array(target_pos_w[:2], dtype=float) -
            np.array(self.heading_align_terminal_pos[:2], dtype=float)
        ))
        if dist > radius:
            return False

        if has_heading and target_yaw is not None and self.heading_align_target_yaw is not None:
            yaw_diff = abs(math.atan2(
                math.sin(float(target_yaw) - self.heading_align_target_yaw),
                math.cos(float(target_yaw) - self.heading_align_target_yaw)
            ))
            if yaw_diff > self.terminal_heading_tol:
                return False
        return True

    @staticmethod
    def _wrap_angle(angle):
        """Wrap an angle to [-pi, pi]."""
        return math.atan2(math.sin(angle), math.cos(angle))

    def _on_parameter_update(self, params):
        """Apply live updates to the near-goal alignment parameters.

        Lets ``ros2 param set /navigation_policy_node near_goal_align_radius X``
        take effect without restarting the node, which is convenient when
        tuning the smallest workable entry radius on the robot.
        """
        new_enable = self.near_goal_align_enable
        new_radius = self.near_goal_align_radius
        new_exit = self.near_goal_align_exit_radius
        new_tol = self.near_goal_align_tol
        new_deadband = self.near_goal_align_update_deadband
        new_timeout = self.near_goal_align_timeout
        new_soft_enable = self.soft_start_enable
        new_soft_linear = self.soft_start_linear_accel
        new_soft_lateral = self.soft_start_lateral_accel
        near_changed = False
        soft_changed = False
        radius_given = False
        exit_given = False
        for p in params:
            try:
                if p.name == 'near_goal_align_enable':
                    new_enable = bool(p.value)
                    near_changed = True
                elif p.name == 'near_goal_align_radius':
                    new_radius = float(p.value)
                    radius_given = True
                    near_changed = True
                elif p.name == 'near_goal_align_exit_radius':
                    new_exit = float(p.value)
                    exit_given = True
                    near_changed = True
                elif p.name == 'near_goal_align_tol':
                    new_tol = float(p.value)
                    near_changed = True
                elif p.name == 'near_goal_align_update_deadband':
                    new_deadband = float(p.value)
                    near_changed = True
                elif p.name == 'near_goal_align_timeout':
                    new_timeout = float(p.value)
                    near_changed = True
                elif p.name == 'soft_start_enable':
                    new_soft_enable = bool(p.value)
                    soft_changed = True
                elif p.name == 'soft_start_linear_accel':
                    new_soft_linear = float(p.value)
                    soft_changed = True
                elif p.name == 'soft_start_lateral_accel':
                    new_soft_lateral = float(p.value)
                    soft_changed = True
                elif p.name == 'lateral_velocity_scale':
                    value = float(p.value)
                    if value < 0.0:
                        return SetParametersResult(
                            successful=False,
                            reason='lateral_velocity_scale must be >= 0')
                    self.lateral_velocity_scale = value
                    self.get_logger().warn(
                        f'[OutputShaping] lateral_velocity_scale={value:.2f}')
                elif p.name == 'lateral_velocity_limit':
                    value = float(p.value)
                    if value < 0.0:
                        return SetParametersResult(
                            successful=False,
                            reason='lateral_velocity_limit must be >= 0 (0 disables)')
                    self.lateral_velocity_limit = value
                    self.get_logger().warn(
                        f'[OutputShaping] lateral_velocity_limit={value:.2f} m/s (0=off)')
                elif p.name == 'angular_velocity_scale':
                    value = float(p.value)
                    if value < 0.0:
                        return SetParametersResult(
                            successful=False,
                            reason='angular_velocity_scale must be >= 0')
                    self.angular_velocity_scale = value
                    self.get_logger().warn(
                        f'[OutputShaping] angular_velocity_scale={value:.2f}')
                elif p.name == 'angular_velocity_limit':
                    value = float(p.value)
                    if value < 0.0:
                        return SetParametersResult(
                            successful=False,
                            reason='angular_velocity_limit must be >= 0 (0 disables)')
                    self.angular_velocity_limit = value
                    self.get_logger().warn(
                        f'[OutputShaping] angular_velocity_limit={value:.2f} rad/s (0=off)')
                elif p.name == 'backward_velocity_limit':
                    value = float(p.value)
                    if value < 0.0:
                        return SetParametersResult(
                            successful=False,
                            reason='backward_velocity_limit must be >= 0 (magnitude, e.g. 0.1 caps vx at -0.1 m/s; 0 disables)')
                    self.backward_velocity_limit = value
                    self.get_logger().warn(
                        f'[OutputShaping] backward_velocity_limit={value:.2f} m/s (vx >= -{value:.2f}; 0=off)')
                elif p.name == 'odom_twist_frame':
                    value = str(p.value).strip().lower()
                    if value not in ('world', 'base'):
                        return SetParametersResult(
                            successful=False,
                            reason="odom_twist_frame must be 'world' or 'base'")
                    self.odom_twist_frame = value
                    self.get_logger().warn(
                        f'[OdomTwist] live change: policy velocity input frame = {value}')
                elif p.name == 'debug_policy_trace':
                    self.debug_policy_trace = bool(p.value)
                    self.get_logger().info(
                        f'[PolicyTrace] live change: debug_policy_trace={self.debug_policy_trace}')
                else:
                    continue
            except (TypeError, ValueError) as exc:
                return SetParametersResult(
                    successful=False, reason=f'invalid value for {p.name}: {exc}')

        if not near_changed and not soft_changed:
            return SetParametersResult(successful=True)

        if near_changed:
            if new_exit <= new_radius:
                return SetParametersResult(
                    successful=False,
                    reason='near_goal_align_exit_radius must be greater than near_goal_align_radius')

            # Tuning only the enter radius should not leave the exit radius far
            # above it: while active, the exit radius is what decides whether a
            # new point stays in in-place alignment.
            exit_clamped = False
            max_exit = new_radius + constants.NEAR_GOAL_ALIGN_MAX_HYSTERESIS
            if radius_given and not exit_given and new_exit > max_exit:
                new_exit = max_exit
                exit_clamped = True

            self.near_goal_align_enable = new_enable
            self.near_goal_align_radius = new_radius
            self.near_goal_align_exit_radius = new_exit
            self.near_goal_align_tol = new_tol
            self.near_goal_align_update_deadband = new_deadband
            self.near_goal_align_timeout = new_timeout
            if not new_enable and getattr(self, 'near_goal_align_active', False):
                self._reset_near_goal_align()
            clamp_str = ' (exit auto-clamped)' if exit_clamped else ''
            self.get_logger().info(
                f'[VLN NearAlign] live params: enable={new_enable} | '
                f'radius={new_radius:.2f}m | exit={new_exit:.2f}m{clamp_str} | '
                f'tol={np.degrees(new_tol):.1f}° | '
                f'update_deadband={np.degrees(new_deadband):.1f}° | '
                f'timeout={new_timeout:.1f}s'
            )

        if soft_changed:
            if new_soft_linear < 0.0 or new_soft_lateral < 0.0:
                return SetParametersResult(
                    successful=False,
                    reason='soft_start accel limits must be non-negative')
            self.soft_start_enable = new_soft_enable
            self.soft_start_linear_accel = new_soft_linear
            self.soft_start_lateral_accel = new_soft_lateral
            self.get_logger().info(
                f'[SoftStart] live params: enable={new_soft_enable} | '
                f'linear_accel={new_soft_linear:.2f}m/s² | '
                f'lateral_accel={new_soft_lateral:.2f}m/s²'
            )
        return SetParametersResult(successful=True)

    def _reset_near_goal_align(self, reset_policy_state=True):
        """Clear the VLN near-goal in-place alignment state.

        ``reset_policy_state`` also drops the last action and requests an LSTM
        hidden-state reset, so an in-place turn cannot leak into the following
        policy rollout.
        """
        was_active = bool(getattr(self, 'near_goal_align_active', False))
        self.near_goal_align_active = False
        self.near_goal_align_target_yaw = None
        self.near_goal_align_start_time = None
        self.near_goal_align_stable_count = 0
        self.near_goal_align_done = False
        self.near_goal_align_timed_out = False
        if was_active and reset_policy_state:
            self.prev_cmd = np.zeros(3)
            self.last_action = self._reset_last_action()
            self.is_reset_hidden_state = True

    def _update_near_goal_align(self, dist_xy, p_b, robot_yaw, target_yaw_w, goal_has_heading):
        """Enter/update the near-goal in-place heading alignment for VLN points.

        A base-frame point closer than ``near_goal_align_radius`` is treated as
        a turn command: the robot only aligns its heading and never translates.
        The desired heading comes from the message orientation when it carries
        one, otherwise from the direction of the point itself.

        Returns True while near-goal alignment is active.
        """
        if not self.near_goal_align_enable:
            if getattr(self, 'near_goal_align_active', False):
                self._reset_near_goal_align()
            return False

        if self.near_goal_align_active:
            if dist_xy > self.near_goal_align_exit_radius:
                self.get_logger().info(
                    f'[VLN NearAlign] New point at {dist_xy:.2f}m > exit radius '
                    f'{self.near_goal_align_exit_radius:.2f}m: leaving in-place alignment.'
                )
                self._reset_near_goal_align()
                return False
        elif dist_xy > self.near_goal_align_radius:
            return False

        if goal_has_heading and target_yaw_w is not None:
            desired_yaw = float(target_yaw_w)
            yaw_source = 'goal orientation'
        elif dist_xy > 1e-3:
            desired_yaw = float(robot_yaw) + math.atan2(float(p_b[1]), float(p_b[0]))
            yaw_source = 'point bearing'
        else:
            desired_yaw = float(robot_yaw)
            yaw_source = 'current heading'
        desired_yaw = self._wrap_angle(desired_yaw)

        if not self.near_goal_align_active:
            self.near_goal_align_active = True
            self.near_goal_align_target_yaw = desired_yaw
            self.near_goal_align_start_time = self.robot_odom_time
            self.near_goal_align_stable_count = 0
            self.near_goal_align_done = False
            self.near_goal_align_timed_out = False
            self.prev_cmd = np.zeros(3)
            self.last_action = self._reset_last_action()
            self.get_logger().info(
                '\033[96m' +
                f'[VLN NearAlign] Point at {dist_xy:.2f}m <= {self.near_goal_align_radius:.2f}m: '
                f'in-place heading alignment ({yaw_source}), no translation. '
                f'target_yaw={math.degrees(desired_yaw):.1f}°' +
                '\033[0m'
            )
            return True

        yaw_diff = self._wrap_angle(desired_yaw - self.near_goal_align_target_yaw)
        if abs(yaw_diff) > self.near_goal_align_update_deadband:
            self.near_goal_align_target_yaw = desired_yaw
            self.near_goal_align_start_time = self.robot_odom_time
            self.near_goal_align_stable_count = 0
            self.near_goal_align_done = False
            self.near_goal_align_timed_out = False
            self.get_logger().info(
                f'[VLN NearAlign] Target heading updated by {math.degrees(yaw_diff):+.1f}° '
                f'({yaw_source}) -> {math.degrees(desired_yaw):.1f}°.',
                throttle_duration_sec=1.0
            )
        return True

    def _maybe_enter_near_goal_align_from_target(self):
        """Switch to in-place alignment when the robot is within the radius of
        the latched single goal.

        A one-shot base-frame point can be far (e.g. 1 m) at receipt, so the
        message-side check in ``_handle_base_frame_goal`` never sees it close.
        This check uses the current robot-to-target distance, so the terminal
        approach also turns in place instead of letting the policy oscillate.
        """
        if not self.near_goal_align_enable or not self.goal_is_relative:
            return False
        if self.near_goal_align_active:
            return True
        if self.target_pos_w is None or self.robot_pos_w is None or self.robot_orientation_w is None:
            return False

        dx = float(self.target_pos_w[0]) - float(self.robot_pos_w[0])
        dy = float(self.target_pos_w[1]) - float(self.robot_pos_w[1])
        dist_xy = math.hypot(dx, dy)
        if dist_xy > self.near_goal_align_radius:
            return False

        qw, qx, qy, qz = (float(v) for v in self.robot_orientation_w)
        robot_yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        cos_yaw, sin_yaw = math.cos(robot_yaw), math.sin(robot_yaw)
        target_vec_b = np.array([
            cos_yaw * dx + sin_yaw * dy,
            -sin_yaw * dx + cos_yaw * dy,
        ], dtype=np.float32)
        return self._update_near_goal_align(
            dist_xy, target_vec_b, robot_yaw, self.target_yaw_w, self.goal_has_heading
        )

    def _publish_in_place_twist(self, wz=0.0):
        """Publish a translation-free Twist (in-place rotation or hold)."""
        twist = Twist()
        twist.linear.x = 0.0
        twist.linear.y = 0.0
        twist.angular.z = float(wz)
        self.cmd_vel_publisher.publish(twist)
        self.cmd_vel_direct_publisher.publish(twist)
        return twist

    def _handle_near_goal_alignment(self):
        """Rotate in place toward the latched VLN near-goal heading.

        Linear velocity is always zero: translation and arrival stay with the
        upstream for these points. On convergence or timeout the robot simply
        holds; the state stays RUNNING so the upper layer can stop the chassis
        via /motion_enabled when it decides the goal is reached.
        """
        if self.near_goal_align_target_yaw is None or self.robot_orientation_w is None:
            self.prev_cmd = np.zeros(3)
            self._publish_in_place_twist(0.0)
            return

        if self.near_goal_align_done:
            # The terminal in-place turn is complete. Hold zero and do not
            # correct the heading again: a manual joystick rotation after the
            # alignment must not be fought. A new distinct target heading
            # re-arms the alignment in _update_near_goal_align.
            self.prev_cmd = np.zeros(3)
            self._publish_in_place_twist(0.0)
            return

        qw, qx, qy, qz = (float(v) for v in self.robot_orientation_w)
        robot_yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        yaw_err = self._wrap_angle(self.near_goal_align_target_yaw - robot_yaw)

        if (self.near_goal_align_start_time is not None
                and self.robot_odom_time - self.near_goal_align_start_time > self.near_goal_align_timeout):
            if not self.near_goal_align_timed_out:
                self.get_logger().warn(
                    f'[VLN NearAlign] Heading alignment timeout '
                    f'({self.near_goal_align_timeout:.1f}s, err={math.degrees(yaw_err):.1f}°); '
                    'holding zero velocity.'
                )
                self.near_goal_align_timed_out = True
            self.prev_cmd = np.zeros(3)
            self._publish_in_place_twist(0.0)
            return

        if abs(yaw_err) <= self.near_goal_align_tol:
            self.near_goal_align_stable_count += 1
            if self.near_goal_align_stable_count >= self.terminal_heading_stable_frames:
                if not self.near_goal_align_done:
                    self.get_logger().info(
                        '\033[92m' +
                        f'[VLN NearAlign] Heading aligned (err={math.degrees(abs(yaw_err)):.1f}° '
                        f'<= {math.degrees(self.near_goal_align_tol):.1f}°); holding zero velocity.' +
                        '\033[0m'
                    )
                    self.near_goal_align_done = True
                self.prev_cmd = np.zeros(3)
                self._publish_in_place_twist(0.0)
                return
        else:
            self.near_goal_align_stable_count = 0

        abs_err = abs(yaw_err)
        sign = 1.0 if yaw_err >= 0.0 else -1.0
        raw_wz = abs_err * self.terminal_heading_kp + self.terminal_heading_deadband
        wz_mag = float(np.clip(raw_wz, self.terminal_heading_min_vel, self.terminal_heading_max_vel))
        target_wz = sign * wz_mag

        filter_coef = np.array(constants.LOW_PASS_FILTER_COEF)
        filt_model = filter_coef * np.array([0.0, 0.0, target_wz]) + (1.0 - filter_coef) * self.prev_cmd
        self.prev_cmd = filt_model
        twist = self._publish_in_place_twist(float(filt_model[2]))

        self.visualization_manager.publish_twist_marker(
            twist, self.robot_odom_time, self.robot_frame_id, self.twist_marker_publisher
        )
        self.get_logger().info(
            f'[VLN NearAlign] In-place turn: err={math.degrees(yaw_err):.1f}°, '
            f'target_wz={target_wz:.2f}rad/s, filt_wz={twist.angular.z:.2f}rad/s',
            throttle_duration_sec=0.5
        )

    def _should_finish_single_goal(self):
        """Whether the active single goal should finish on the internal check.

        With ``goal_arrive_mode=external`` the upstream owns arrival: it stops
        the chassis itself via ``/motion_enabled``, so base-frame goals never
        finish here and the robot keeps following the latest published point.
        World-frame goals always keep the internal distance check.
        """
        if self.goal_is_relative and self.goal_arrive_mode == 'external':
            return False
        arrive_threshold = (
            self.base_goal_arrive_threshold if self.goal_is_relative
            else self.arrive_goal_threshold
        )
        return self._check_goal_reached(
            self.target_pos_w, self.robot_pos_w, self.target_yaw_w, self.robot_orientation_w,
            arrive_threshold=arrive_threshold,
            require_heading=False
        )

    def _handle_single_goal_arrival(self, arrive_threshold=None):
        """Complete a single goal, turning in place first if a heading was given.

        Position arrival is checked by the caller. When ``goal_has_heading`` is
        set, the same terminal alignment state machine used by global paths is
        entered, so the 16-D policy (which cannot encode heading) still ends up
        facing the requested direction. Goals without a heading keep the legacy
        position-only behaviour.
        """
        was_relative = bool(self.goal_is_relative)
        target_yaw = self.target_yaw_w
        has_heading = bool(getattr(self, 'goal_has_heading', False))
        if arrive_threshold is None:
            arrive_threshold = float(self.arrive_goal_threshold)

        if (getattr(self, 'enable_terminal_heading_align', False) and has_heading
                and target_yaw is not None and self.robot_orientation_w is not None):
            qw, qx, qy, qz = (float(v) for v in self.robot_orientation_w)
            robot_yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
            yaw_err = math.atan2(
                math.sin(float(target_yaw) - robot_yaw),
                math.cos(float(target_yaw) - robot_yaw)
            )

            if abs(yaw_err) > self.terminal_heading_tol:
                self._stop_robot()
                self.is_aligning_heading = True
                self.heading_align_target_yaw = float(target_yaw)
                self.heading_align_terminal_pos = (
                    list(self.robot_pos_w[:2]) if self.robot_pos_w is not None else None
                )
                self.heading_align_start_time = self.robot_odom_time
                self.heading_align_stable_count = 0
                self.heading_align_frame_id = None  # target_yaw_w is in world/odom frame
                self.last_action = self._reset_last_action()
                self.get_logger().info(
                    '\033[93m' +
                    f'[Goal] Position reached ({arrive_threshold:.2f}m), heading err='
                    f'{math.degrees(yaw_err):.1f}° > {math.degrees(self.terminal_heading_tol):.1f}°. '
                    'Turning in place to align with the goal heading.'
                    '\033[0m'
                )
                return

            reason = (
                "Single goal reached and heading already aligned "
                f"(err={math.degrees(abs(yaw_err)):.1f}°)"
            )
            self._finish_terminal_goal(reason=reason)
            return

        # No heading constraint (or alignment disabled): legacy position-only finish.
        self._stop_robot()
        self.target_pos_w = None
        self.target_yaw_w = None
        self.goal_has_heading = False
        self.last_action = self._reset_last_action()
        self.set_state(NavState.GOAL_REACHED, reason="Single goal reached")
        if was_relative:
            self.get_logger().info('VLN point reached: waiting for the next base-frame goal.')
        else:
            self.get_logger().info('Target reached: Target position reset, state -> GOAL_REACHED.')
        self.set_state(NavState.IDLE, reason="Single goal reached reported, immediate transition to IDLE")

    def mission_control_callback(self, msg: String):
        """Process incoming /mission/control commands ("pause", "resume", "stop", "continue").

        Args:
            msg: String message containing mission command.
        """
        raw = msg.data.strip()
        cmd = raw.lower()
        # Defensive: support both plain string ("pause"/"resume") and JSON (e.g. {"command":"pause"} or {"action":"pause"})
        if raw.startswith("{") and raw.endswith("}"):
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    cmd = str(parsed.get("command") or parsed.get("action") or parsed.get("cmd") or parsed.get("state") or raw).strip().lower()
            except Exception:
                pass

        if cmd in ("pause", "stop"):
            if self.state == NavState.ERROR:
                self.get_logger().error(
                    '\033[91m' +
                    f"Cannot pause: Controller is in latched ERROR state ({self.error_msg}). " +
                    'Restart the navigation node to clear.' +
                    '\033[0m'
                )
                return
            self._stop_robot()
            self.user_pause_latched = True
            self.mission_pause_latched = True
            # SCAN-Planner semantics: stopped is only reported when a task exists;
            # pause with no active task stays idle.
            if self._has_active_task():
                self.set_state(NavState.STOPPED, reason=f"/mission/control received '{cmd}'")
                self.get_logger().warn(f'Navigation STOPPED by /mission/control ("{cmd}"). Current task retained in memory.')
            else:
                self.set_state(NavState.IDLE, reason=f"/mission/control received '{cmd}' with no active task")
                self.get_logger().warn(f'/mission/control "{cmd}" received with no active task: state stays IDLE.')
        elif cmd in ("resume", "continue"):
            # Resume if an active path/goal exists (from STOPPED, IDLE, or FAILED)
            self.user_pause_latched = False
            self.mission_pause_latched = False
            if self.state == NavState.ERROR:
                self.get_logger().error(
                    '\033[91m' +
                    f'Cannot resume: Controller is in latched ERROR state ({self.error_msg}). ' +
                    'Restart the navigation node to clear.' +
                    '\033[0m'
                )
            elif self.state in (NavState.STOPPED, NavState.IDLE, NavState.FAILED):
                if self._has_active_task():
                    self.goal_reached_latched = False
                    tracker = getattr(self, 'path_tracker', None)
                    if tracker is not None and hasattr(tracker, 'is_active') and tracker.is_active():
                        self.blocked_detector.reset(self.robot_odom_time, tracker.current_progress)
                    self.set_state(NavState.RUNNING, reason=f"/mission/control received '{cmd}' (resumed)")
                    self.get_logger().info('Navigation RESUMED, continuing retained task.')
                else:
                    self.set_state(NavState.IDLE, reason=f"/mission/control received '{cmd}' but no active task")
                    self.get_logger().info('Navigation remains in IDLE: no task retained.')
        else:
            self.get_logger().warn(f"Unknown command on {self.stop_topic}: '{msg.data}'. Expected 'pause' or 'resume'.")

    # Alias for backward compatibility
    nav_stop_callback = mission_control_callback

    def global_path_callback(self, path_msg: Path):
        """Process incoming segmented global path.

        Args:
            path_msg: nav_msgs/msg/Path message.
        """
        # A global path supersedes any VLN base-frame goal stream.
        self.goal_is_relative = False
        self.last_goal_rx_time = None

        # ERROR is latched (SCAN-Planner-compatible): only a node restart clears it.
        if self.state == NavState.ERROR:
            self._stop_robot()
            self.get_logger().error(
                '\033[91m' +
                f'[Path Rejected] Cannot accept new path: controller is in latched ERROR (msgs="{self.error_msg}"). ' +
                'Restart the navigation node to clear.' +
                '\033[0m'
            )
            return

        if not path_msg.poses or len(path_msg.poses) == 0:
            self._stop_robot()
            self.path_tracker.clear()
            self.set_state(NavState.IDLE, reason="Empty Path received (Task Cancelled)")
            self.get_logger().warn('Received empty Path segment: task cancelled, state set to IDLE.')
            return

        # 1) Coordinate frame check & TF2 transformation
        target_frame = self.map_frame_id if self.map_frame_id else 'world'
        frame_id = path_msg.header.frame_id.strip()

        # If configured path_frame_id parameter is set, prioritize it if header is empty
        if not frame_id and self.configured_path_frame_id:
            frame_id = self.configured_path_frame_id

        pts = []
        if frame_id and frame_id != target_frame and frame_id not in {'world', 'map', 'odom'}:
            if self.has_tf2 and self.tf_buffer is not None:
                try:
                    for pose_stamped in path_msg.poses:
                        transformed_pose = self.tf_buffer.transform(
                            pose_stamped, target_frame, timeout=Duration(seconds=0.2)
                        )
                        pts.append([
                            transformed_pose.pose.position.x,
                            transformed_pose.pose.position.y,
                            transformed_pose.pose.position.z
                        ])
                except Exception as e:
                    self.get_logger().error(
                        '\033[91m' +
                        f'[FATAL TF ERROR] Cannot transform path from frame "{frame_id}" to "{target_frame}": {e}. Rejecting path!' +
                        '\033[0m'
                    )
                    return
            else:
                self.get_logger().error(
                    '\033[91m' +
                    f'[FATAL ERROR] Path frame "{frame_id}" does not match "{target_frame}" and TF2 is unavailable! Rejecting path!' +
                    '\033[0m'
                )
                return
        else:
            if not frame_id:
                self.get_logger().warn(f'Path header.frame_id is empty, defaulting to onboard map frame: "{target_frame}".')
            for p in path_msg.poses:
                pts.append([p.pose.position.x, p.pose.position.y, p.pose.position.z])

        # 2) Extract terminal yaw if specified in last pose
        final_q = path_msg.poses[-1].pose.orientation
        norm_sq = final_q.x**2 + final_q.y**2 + final_q.z**2 + final_q.w**2
        terminal_yaw = None
        if norm_sq > 0.5:
            terminal_yaw = float(np.arctan2(
                2.0 * (final_q.w * final_q.z + final_q.x * final_q.y),
                1.0 - 2.0 * (final_q.y**2 + final_q.z**2)
            ))

        # 3) Safety sanity check: check distance from robot to first path point in the path frame
        robot_pos_in_frame, _ = self.get_robot_pose_in_frame(frame_id if frame_id else 'map')
        pos_check = robot_pos_in_frame if robot_pos_in_frame is not None else self.robot_pos_w
        if pos_check is not None:
            first_pt_dist = float(np.linalg.norm(np.array(pts[0][:2]) - np.array(pos_check[:2])))
            if first_pt_dist > self.path_start_max_dist:
                self.get_logger().warn(
                    '\033[93m' +
                    f'[SAFETY WARNING] Path start point is {first_pt_dist:.2f}m away from robot (> {self.path_start_max_dist}m). ' +
                    f'Path frame: "{frame_id}", Check localization alignment!' +
                    '\033[0m'
                )

        # 4) Load path into tracker and reset blocked detector
        self.goal_reached_latched = False
        self.is_aligning_heading = False
        self._reset_near_goal_align()
        self.heading_align_target_yaw = None
        self.heading_align_terminal_pos = None
        self.heading_align_start_time = None
        self.heading_align_stable_count = 0
        self.heading_align_frame_id = None
        self.goal_has_heading = False
        self.path_tracker.set_path(pts, terminal_yaw=terminal_yaw)
        self.blocked_detector.reset(self.robot_odom_time, progress_s=0.0)

        # 5) State transition to RUNNING.
        #    An explicit /mission/control pause (STOPPED) keeps the path
        #    retained until "resume". A B emergency stop keeps the task state
        #    RUNNING: the new path is retained, but the robot stays braked and
        #    cannot trip the stall detector while the chassis gate is closed.
        if self.state == NavState.STOPPED or getattr(self, 'mission_pause_latched', False):
            self._stop_robot()
            self.set_state(NavState.STOPPED, reason="Paused: new path retained until resume")
            self.get_logger().info(
                '\033[93m' +
                f'Received new path segment ({len(pts)} points, {self.path_tracker.total_length:.2f}m) while paused: ' +
                'retained path updated in memory. Robot remains STOPPED until "resume".' +
                '\033[0m'
            )
        else:
            self.set_state(
                NavState.RUNNING,
                reason=f"New path segment loaded ({len(pts)} points, {self.path_tracker.total_length:.2f}m)"
            )
            if self.user_pause_latched:
                self._stop_robot()
                self.get_logger().info(
                    '\033[93m' +
                    f'Received new path segment ({len(pts)} points, {self.path_tracker.total_length:.2f}m) while the '
                    'chassis motion gate is closed by B: state stays RUNNING, robot braked until A.' +
                    '\033[0m'
                )
            else:
                self.get_logger().info(
                    '\033[92m' +
                    f'Received new path segment: {len(pts)} points, total_length={self.path_tracker.total_length:.2f}m, ' +
                    f'start=[{pts[0][0]:.2f}, {pts[0][1]:.2f}], terminal=[{pts[-1][0]:.2f}, {pts[-1][1]:.2f}]' +
                    '\033[0m'
                )

    def _setup_depth_subscriptions(self):
        """Subscribe target depth topic plus known fallback (single/double camera namespace)."""
        for attr in ('depth_subscriber', 'depth_fallback_subscriber'):
            sub = getattr(self, attr, None)
            if sub is not None:
                self.destroy_subscription(sub)
                setattr(self, attr, None)
        self._depth_topic_last_rx = {}
        self._active_depth_topic = None
        topics = constants.depth_topic_candidates(self.depth_topic)
        self.depth_topic_candidates = topics
        self.depth_subscriber = self.create_subscription(
            Image, topics[0],
            (lambda msg, topic=topics[0]: self.depth_callback(msg, source_topic=topic)),
            10,
        )
        if len(topics) > 1:
            self.depth_fallback_subscriber = self.create_subscription(
                Image, topics[1],
                (lambda msg, topic=topics[1]: self.depth_callback(msg, source_topic=topic)),
                10,
            )
        if len(topics) > 1:
            log = self.get_logger()
            log.info(f'[Depth] subscribing primary={topics[0]} fallback={topics[1]}')

    def depth_callback(self, depth_msg: Image, source_topic=None):
        """Process depth image and trigger policy execution.

        Args:
            depth_msg: Depth image from the camera
            source_topic: Topic the image arrived on (primary or fallback)
        """
        source = source_topic or self.depth_topic
        now = time.time()
        last_rx = getattr(self, '_depth_topic_last_rx', None)
        if last_rx is None:
            last_rx = {}
            self._depth_topic_last_rx = last_rx
        last_rx[source] = now
        if source != self.depth_topic:
            primary_last = last_rx.get(self.depth_topic, 0.0)
            if (now - primary_last) < constants.DEPTH_FALLBACK_SWITCH_WINDOW:
                # Primary topic is alive; ignore duplicate frames from the fallback topic.
                return
        if getattr(self, '_active_depth_topic', None) != source:
            self._active_depth_topic = source
            self.get_logger().info(f'[Depth] active depth topic: {source}')

        # Update timestamp of last received depth frame
        self.last_depth_time = time.time()

        # 1) Don't proceed until odometry has come in at least once
        if not self.odom_ready:
            self.get_logger().warn('\033[93m' + 'Odometry not ready, skipping depth callback.' + '\033[0m')
            return

        # 2) Convert ROS Image → cv2 / NumPy, clamp NaNs / Infs / min/max
        try:
            depth_array = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='passthrough')

            # Auto-convert encoding:
            # - RealSense (D435/D435i/D455) outputs 16UC1 / mono16 (integer millimeters)
            # - ZED (2i/X) outputs 32FC1 (float meters)
            if getattr(depth_msg, 'encoding', '') in ('16UC1', 'mono16'):
                depth_array = depth_array.astype(np.float32) / 1000.0
            elif getattr(depth_msg, 'encoding', '') in ('32FC1',):
                depth_array = depth_array.astype(np.float32)

            # Fix near-wall vs far-distance 0.0 ambiguity:
            # 1. Distinguish between far distance (> max_depth or +inf) and close proximity / blindzone (< min_depth or nan/-inf)
            # Far/open space is mapped to 0.0 (aligned with VAE distant background representation).
            # Close obstacles, near-wall blindzone, and negative/close NaNs are clamped to min_depth (e.g. 0.25m),
            # preventing the robot from perceiving close walls/obstacles as open void!
            is_nan = np.isnan(depth_array)
            is_posinf = np.isposinf(depth_array)
            is_neginf = np.isneginf(depth_array)

            far_mask = is_posinf | (depth_array > self.max_depth)
            close_mask = is_neginf | ((depth_array < self.min_depth) & ~is_nan & ~far_mask)
            nan_mask = is_nan

            depth_array[far_mask] = 0.0
            depth_array[close_mask] = self.min_depth
            depth_array[nan_mask] = self.min_depth
            self.depth_image = depth_array
            self.last_depth_stamp = (
                float(depth_msg.header.stamp.sec)
                + float(depth_msg.header.stamp.nanosec) * 1e-9
            )
        except Exception as e:
            self.get_logger().error(f'Error converting depth image: {e}')
            return

        # 3) Respect control frequency (Hz)
        interval = 1.0 / self.control_frequency
        if (self.robot_odom_time - self.last_run_time) < interval:
            return

        self.last_run_time = self.robot_odom_time

        # 4) Everything is ready → run policy
        self.generate_cmd_vel()

    def _limit_start_acceleration(self, cmd):
        """Limit speed-up only; deceleration and braking stay immediate.

        The policy can jump from a stationary in-place turn to ~1 m/s within
        one 5 Hz cycle; the low-pass filter barely damps linear x (coefficient
        0.9). This asymmetric slew limit clamps changes that increase speed,
        while slowing down, stopping and reversing pass through unchanged.
        """
        out = np.array(cmd, dtype=float)
        if not self.soft_start_enable or out.size < 2:
            return out
        dt = 1.0 / max(float(self.control_frequency), 1e-3)
        limits = (self.soft_start_linear_accel, self.soft_start_lateral_accel)
        limited = False
        for i, limit in enumerate(limits):
            if limit <= 0.0:
                continue
            prev = float(self.prev_cmd[i])
            target = float(out[i])
            # Only speed-up is limited; braking or reversing is immediate.
            if prev * target < 0.0 or abs(target) <= abs(prev):
                continue
            max_step = limit * dt
            delta = target - prev
            if abs(delta) > max_step:
                out[i] = prev + math.copysign(max_step, delta)
                limited = True
        if limited:
            self.get_logger().info(
                f'[SoftStart] Ramping model cmd: vx={out[0]:.2f}, vy={out[1]:.2f} '
                f'(linear<={self.soft_start_linear_accel:.2f}m/s², '
                f'lateral<={self.soft_start_lateral_accel:.2f}m/s²)',
                throttle_duration_sec=1.0
            )
        return out

    def _apply_output_limits(self, cmd):
        """Clamp policy output components after low-pass/soft-start (0 disables).

        vy and wz are symmetric magnitude limits; vx is only limited in the
        reverse direction, since forward motion is guided by the front camera
        while reverse is blind.
        """
        out = np.array(cmd, dtype=float)
        if out.size < 3:
            return out
        if self.lateral_velocity_limit > 0.0:
            lim = self.lateral_velocity_limit
            out[1] = float(np.clip(out[1], -lim, lim))
        if self.angular_velocity_limit > 0.0:
            lim = self.angular_velocity_limit
            out[2] = float(np.clip(out[2], -lim, lim))
        if self.backward_velocity_limit > 0.0:
            out[0] = max(float(out[0]), -self.backward_velocity_limit)
        return out

    def generate_cmd_vel(self):
        """Generate and publish velocity command from policy network."""
        # Visualize moving goal marker
        self.visualization_manager.publish_moving_goal_marker(
            self.moving_goal_delta, self.robot_pos_w, self.robot_orientation_w,
            self.robot_odom_time, self.map_frame_id, self.moving_goal_marker_publisher
        )

        # Log smart joystick mode status
        if self.smart_joystick_mode_active:
            self.get_logger().info(
                f'Smart joystick mode active - Goal: [{self.smart_joystick_goal[0]:.2f}, '
                f'{self.smart_joystick_goal[1]:.2f}, {self.smart_joystick_goal[2]:.2f}]'
            )

        # 0) Chassis motion gate closed (B / external motion disable). The task
        #    stays RUNNING, but the robot must not be driven: brake every cycle
        #    and keep the stall window fresh so an emergency stop can never be
        #    reported as FAILED. After A the normal 4.0 s stall rule resumes.
        if not getattr(self, 'chassis_motion_enabled', True):
            self._stop_robot()
            if self.near_goal_align_active:
                # A closed motion gate (B) must not consume the near-goal
                # alignment timeout: restart the window once motion is allowed.
                self.near_goal_align_start_time = self.robot_odom_time
                self.near_goal_align_timed_out = False
            if self.state == NavState.RUNNING and hasattr(self, 'blocked_detector') and hasattr(self, 'path_tracker') and self.path_tracker.has_path():
                self.blocked_detector.reset(self.robot_odom_time, self.path_tracker.current_progress)
            return

        # 1) Check blocked / stopped / error states
        if self.state in (NavState.ERROR, NavState.FAILED, NavState.STOPPED):
            self._stop_robot()
            self.is_aligning_heading = False
            self.heading_align_frame_id = None
            if self.state == NavState.STOPPED and self.near_goal_align_active:
                # A mission pause also must not consume the alignment timeout.
                self.near_goal_align_start_time = self.robot_odom_time
                self.near_goal_align_timed_out = False
            # A mission pause keeps the near-goal turn latched: after resume it
            # continues in place instead of handing the close point to the
            # policy. Hard failures drop it.
            if self.state in (NavState.ERROR, NavState.FAILED):
                self._reset_near_goal_align()
            # If in STOPPED state and path is present, keep blocked_detector window refreshed
            # so pausing does not accumulate stale stationary time into stall timeout
            if self.state == NavState.STOPPED and hasattr(self, 'blocked_detector') and hasattr(self, 'path_tracker') and self.path_tracker.has_path():
                self.blocked_detector.reset(self.robot_odom_time, self.path_tracker.current_progress)
            return

        # Check aborted goal
        if self.is_abort_goal:
            self._stop_robot()
            self.is_aligning_heading = False
            self._reset_near_goal_align()
            if self.target_pos_w is not None:
                self.waypoint_manager.re_add_aborted_waypoint(self.target_pos_w)
            self.target_pos_w = None
            self.target_yaw_w = None
            self.heading_align_frame_id = None
            self.goal_has_heading = False
            self.path_tracker.clear()
            self.is_abort_goal = False
            self.last_action = self._reset_last_action()
            self.set_state(NavState.STOPPED, reason="Goal aborted")
            self.get_logger().info('Target aborted: State set to STOPPED.')
            return

        # Check active terminal heading alignment phase (global path or single goal)
        if self.is_aligning_heading:
            frame_id = getattr(self, 'heading_align_frame_id', None)
            self._handle_terminal_heading_alignment(frame_id=frame_id)
            return

        # VLN near-goal mode: a point closer than near_goal_align_radius is a
        # turn command. The policy is bypassed and only yaw is published, so
        # the robot rotates in place and never translates.
        if self.near_goal_align_active:
            self._handle_near_goal_alignment()
            return

        # 2) Segmented Path tracking logic (lookahead carrot point & blocked detection)
        pos_for_tracking = None
        ori_for_tracking = None
        if self.path_tracker.is_active():
            # Query robot pose in map frame (same frame as global path waypoints)
            pos_map, ori_map = self.get_robot_pose_in_frame('map')
            pos_for_tracking = pos_map if pos_map is not None else self.robot_pos_w
            ori_for_tracking = ori_map if ori_map is not None else self.robot_orientation_w

            if pos_for_tracking is None:
                self._stop_robot()
                return

            robot_xy = pos_for_tracking[:2]
            progress_s = self.path_tracker.update_progress(robot_xy)

            # Check if reached terminal goal of current segment
            if self.path_tracker.check_arrived(robot_xy, arrive_threshold=self.segment_arrive_threshold):
                terminal_pt, terminal_yaw = self.path_tracker.get_terminal_pose()
                need_heading_align = (
                    self.enable_terminal_heading_align and
                    terminal_yaw is not None
                )

                if need_heading_align:
                    curr_ori = ori_for_tracking if ori_for_tracking is not None else self.robot_orientation_w
                    robot_yaw = 0.0
                    if curr_ori is not None:
                        qw, qx, qy, qz = float(curr_ori[0]), float(curr_ori[1]), float(curr_ori[2]), float(curr_ori[3])
                        robot_yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))

                    yaw_err = math.atan2(math.sin(terminal_yaw - robot_yaw), math.cos(terminal_yaw - robot_yaw))
                    if abs(yaw_err) <= self.terminal_heading_tol:
                        self.get_logger().info(
                            '\033[92m' +
                            f'[Path] Arrived at terminal goal and heading already within {math.degrees(self.terminal_heading_tol):.1f}° '
                            f'(err={math.degrees(abs(yaw_err)):.1f}°). Actively braked (/cmd_vel=0), state -> GOAL_REACHED.' +
                            '\033[0m'
                        )
                        self._finish_terminal_goal(
                            reason=f"Terminal goal reached (< {self.segment_arrive_threshold}m, heading within {math.degrees(self.terminal_heading_tol):.1f}°)"
                        )
                        return
                    else:
                        self._stop_robot()
                        self.is_aligning_heading = True
                        self.heading_align_target_yaw = terminal_yaw
                        self.heading_align_terminal_pos = list(terminal_pt[:2]) if terminal_pt else list(robot_xy)
                        self.heading_align_start_time = self.robot_odom_time
                        self.heading_align_stable_count = 0
                        self.heading_align_frame_id = getattr(self.path_tracker, 'frame_id', 'map')
                        self.path_tracker.clear()
                        self.target_pos_w = None
                        self.target_yaw_w = None
                        self.last_action = self._reset_last_action()
                        if hasattr(self, 'slope_gate'):
                            self.slope_gate.reset()
                        self.get_logger().info(
                            '\033[93m' +
                            f'[Path] Arrived at terminal position (< {self.segment_arrive_threshold}m). '
                            f'Current heading err={math.degrees(yaw_err):.1f}° > {math.degrees(self.terminal_heading_tol):.1f}°. '
                            f'Entering terminal heading alignment phase (state stays RUNNING).' +
                            '\033[0m'
                        )
                        return
                else:
                    self.get_logger().info(
                        '\033[92m' +
                        f'[Path] Arrived at segment terminal goal! Actively braked (/cmd_vel=0), state -> GOAL_REACHED.' +
                        '\033[0m'
                    )
                    self._finish_terminal_goal(reason=f"Terminal goal reached (< {self.segment_arrive_threshold}m)")
                    return

            # Check if blocked / stalled against obstacles -> Transition to FAILED
            robot_vel_xy = self.linear_vel[:2] if self.linear_vel else [0.0, 0.0]
            if not self.chassis_motion_enabled:
                # Chassis gate closed (B / motion disabled): the robot is not allowed
                # to move, so no progress is expected. Keep the window fresh and never
                # report a stall — STOPPED can only be left by an explicit resume.
                self.blocked_detector.reset(self.robot_odom_time, progress_s)
            elif self.blocked_detector.update(self.robot_odom_time, progress_s, robot_vel_xy):
                if self.report_failure:
                    failure_reason = (
                        f"Stalled: progress < {self.blocked_dist_threshold}m and vel < {self.blocked_vel_threshold}m/s "
                        f"for {self.blocked_timeout}s"
                    )
                    self.get_logger().warn(
                        '\033[91m' +
                        '[Path] Robot is BLOCKED / STALLED! Reporting FAILED (single-shot) then IDLE, task cleared.' +
                        '\033[0m'
                    )
                    self._report_failed_and_idle(failure_reason)
                    return
                else:
                    self.get_logger().info(
                        f'[Path] Robot currently stalled/slow near obstacle ({self.blocked_timeout:.1f}s), continuing obstacle avoidance (report_failure=False)...',
                        throttle_duration_sec=3.0
                    )

            # Extract dynamic lookahead carrot point along the path
            carrot_pt, carrot_yaw = self.path_tracker.get_lookahead_point(lookahead_dist=self.lookahead_distance)
            self.target_pos_w = carrot_pt
            self.target_yaw_w = carrot_yaw

            # Publish lookahead marker for RViz (/vis/lookahead_goal)
            self.visualization_manager.publish_lookahead_goal_marker(
                self.target_pos_w, self.robot_odom_time, self.map_frame_id, self.lookahead_marker_publisher
            )

        elif self.target_pos_w is None:
            # No path and no target: stop
            self._stop_robot()
            if self.state in (NavState.RUNNING, NavState.GOAL_REACHED):
                self.set_state(NavState.IDLE, reason="No active target or path")
            return
        else:
            # Single goal tracking mode (e.g. from /goal_pose)
            if self._maybe_enter_near_goal_align_from_target():
                # One-shot VLN points can be far when received; switch to
                # in-place alignment as soon as the robot gets within the
                # radius of the latched target.
                self._handle_near_goal_alignment()
                return
            if self._should_finish_single_goal():
                # VLN base-frame goals use a tighter arrival radius (default 10 cm);
                # world-frame goals keep the historical threshold.
                arrive_threshold = (
                    self.base_goal_arrive_threshold if self.goal_is_relative
                    else self.arrive_goal_threshold
                )
                self._handle_single_goal_arrival(arrive_threshold=arrive_threshold)
                return

        # 3) Joystick timeout logic
        if self.joy_active and (self.robot_odom_time - self.joy_time > self.system_delay):
            self.cmd_vel_ratio = 0.0
            diff = self.robot_odom_time - self.joy_time
            self.get_logger().warn(
                '\033[93m' +
                f'Joystick timeout, stopping the robot. Time diff: {diff:.4f}s' +
                '\033[0m'
            )
        elif not self.joy_active:
            self.cmd_vel_ratio = 1.0

        self.get_logger().info(f'Joystick cmd_vel ratio: {self.cmd_vel_ratio:.4f}')

        # 4) Call the learning model
        curr_robot_pos = pos_for_tracking if (pos_for_tracking is not None) else self.robot_pos_w
        curr_robot_ori = ori_for_tracking if (ori_for_tracking is not None) else self.robot_orientation_w

        last_action_in = list(self.last_action) if self.last_action is not None else None
        cmd, action, target_vec_b = self.model.predict(
            self.linear_vel,
            self.angular_vel,
            self.gravity_vector,
            self.last_action,
            self.target_pos_w,
            curr_robot_pos,
            curr_robot_ori,
            self.depth_image,
            target_yaw_w=self.target_yaw_w,
            is_reset=self.is_reset_hidden_state
        )

        if self.is_reset_hidden_state:
            self.get_logger().warn('\033[93m' + 'Resetting hidden state.' + '\033[0m')
            self.is_reset_hidden_state = False
            self.last_action = self._reset_last_action()

        self.last_action = action.tolist()

        # Apply low-pass filter and form Twist message
        twist = Twist()
        # Policy command (no joystick)
        model_cmd = np.array([
            cmd[0].item() * self.cmd_vel_ratio,
            cmd[1].item() * self.cmd_vel_ratio * self.lateral_velocity_scale,
            cmd[2].item() * self.cmd_vel_ratio * self.angular_velocity_scale
        ])
        filter_coef = np.array(constants.LOW_PASS_FILTER_COEF)
        # Low-pass filter on model command
        filt_model = filter_coef * model_cmd + (1 - filter_coef) * self.prev_cmd
        # Soft start: limit speed-up only, so starting/accelerating is smooth
        # while braking and stopping remain immediate.
        limited_model = self._limit_start_acceleration(filt_model)
        # Optional output limits (0 disables). Applied after low-pass/soft-start
        # and before joystick mixing, so manual teleop is never clamped.
        limited_model = self._apply_output_limits(limited_model)
        # Add joystick inputs without filtering
        twist.linear.x = float(limited_model[0]) + self.joy_linear_x
        twist.linear.y = float(limited_model[1]) + self.joy_linear_y
        twist.angular.z = float(limited_model[2]) + self.joy_angular_z
        # Update previous command (post-clamp, avoids filter wind-up)
        self.prev_cmd = limited_model
        self.cmd_vel_publisher.publish(twist)
        self.cmd_vel_direct_publisher.publish(twist)

        if self.debug_policy_trace:
            self._publish_policy_trace(
                curr_robot_pos, curr_robot_ori, target_vec_b,
                last_action_in, action, cmd, limited_model, twist
            )

        # Publish visualization markers
        self.visualization_manager.publish_twist_marker(
            twist, self.robot_odom_time, self.robot_frame_id, self.twist_marker_publisher
        )

        target_info = ''
        if target_vec_b is not None:
            tv = np.ravel(target_vec_b)
            if tv.size >= 2:
                target_info = (
                    f', target_b=[{float(tv[0]):.2f}, {float(tv[1]):.2f}]'
                    f', target_d={float(np.linalg.norm(tv[:2])):.2f}m'
                )
        self.get_logger().info(
            f'Published cmd_vel: linear_x={twist.linear.x:.4f}, '
            f'linear_y={twist.linear.y:.4f}, angular_z={twist.angular.z:.4f}' + target_info
        )
        # Reset joystick deltas for next cycle
        self._reset_joystick()

    # ------------------------------
    # Optional policy-step trace (offline attribution)
    # ------------------------------
    def _publish_policy_trace(self, curr_robot_pos, curr_robot_ori, target_vec_b,
                              last_action_in, action, cmd, limited_model, twist):
        """Publish the exact policy inputs/outputs of this control step as JSON.

        A recorder (sru_ws/tools/sru_record.py) pairs it with the depth frames
        and the raw odometry, so a run can be replayed offline and the S-shaped
        path attributed to policy inputs rather than guessed at.
        """
        def _vec(value):
            if value is None:
                return None
            return [float(x) for x in np.ravel(value)]

        trace = {
            'wall': time.time(),
            'odom_stamp': float(self.robot_odom_time),
            'depth_stamp': float(self.last_depth_stamp),
            'state': self.state.value,
            'pos_w': _vec(curr_robot_pos),
            'quat_w': _vec(curr_robot_ori),
            'pos_map': _vec(getattr(self, 'robot_pos_map', None)),
            'quat_map': _vec(getattr(self, 'robot_orientation_map', None)),
            'target_w': _vec(self.target_pos_w),
            'target_b': _vec(target_vec_b),
            'target_dist': float(np.linalg.norm(np.ravel(target_vec_b))) if target_vec_b is not None else None,
            'target_yaw': None if self.target_yaw_w is None else float(self.target_yaw_w),
            'goal_is_relative': bool(self.goal_is_relative),
            'goal_has_heading': bool(self.goal_has_heading),
            'lin_vel': _vec(self.linear_vel),
            'ang_vel': _vec(self.angular_vel),
            'gravity': _vec(self.gravity_vector),
            'odom_twist_raw': _vec(getattr(self, 'odom_twist_raw', None)),
            'odom_twist_frame': self.odom_twist_frame,
            'last_action_in': _vec(last_action_in),
            'raw_action': _vec(action),
            'cmd_model': _vec(cmd),
            'cmd_filtered': _vec(limited_model),
            'lateral_velocity_scale': float(self.lateral_velocity_scale),
            'lateral_velocity_limit': float(self.lateral_velocity_limit),
            'angular_velocity_scale': float(self.angular_velocity_scale),
            'angular_velocity_limit': float(self.angular_velocity_limit),
            'backward_velocity_limit': float(self.backward_velocity_limit),
            'twist': [float(twist.linear.x), float(twist.linear.y), float(twist.angular.z)],
            'near_align_active': bool(self.near_goal_align_active),
            'motion_enabled': bool(getattr(self, 'chassis_motion_enabled', True)),
        }
        self.policy_trace_publisher.publish(String(data=json.dumps(trace, separators=(',', ':'))))

    # ------------------------------
    # "Base‐frame" velocity publisher (called from odom_callback)
    # ------------------------------
    def publish_base_vel(self, linear_vel, angular_vel):
        twist = Twist()
        twist.linear.x = linear_vel[0]
        twist.linear.y = linear_vel[1]
        twist.angular.z = angular_vel[2]
        self.base_vel_publisher.publish(twist)

    # ------------------------------
    # Convert a vector in world frame → robot (base) frame
    # ------------------------------
    def convert_vel_frame(self, vel_vec, orientation_w):
        quat_xyzw = [orientation_w[1], orientation_w[2], orientation_w[3], orientation_w[0]]
        quat = np.asarray(quat_xyzw, dtype=float)
        if (not np.all(np.isfinite(quat))) or np.linalg.norm(quat) < 1e-6:
            return [0.0] * len(vel_vec)
        rotation = R.from_quat(quat)
        inv_rot = rotation.inv()
        out = inv_rot.apply(np.array(vel_vec))
        return out.tolist()

    # ------------------------------
    # Compute projected gravity in robot frame
    # ------------------------------
    def projected_gravity_vector(self, robot_orientation_w):
        quat_xyzw = [robot_orientation_w[1], robot_orientation_w[2], robot_orientation_w[3], robot_orientation_w[0]]
        quat = np.asarray(quat_xyzw, dtype=float)
        if (not np.all(np.isfinite(quat))) or np.linalg.norm(quat) < 1e-6:
            return [0.0, 0.0, -1.0]
        rotation = R.from_quat(quat)
        inv_rot = rotation.inv()

        gravity = np.array([0.0, 0.0, -9.81])
        proj = inv_rot.apply(gravity)
        proj = proj / (np.linalg.norm(proj) + 1e-6)
        return proj.tolist()

    def joy_callback(self, joy_msg: Joy):
        """Process joystick input and update control state.

        Args:
            joy_msg: Joystick message with axes and button states
        """
        self.joy_active = True
        self.cmd_vel_ratio = (1.0 + joy_msg.axes[4]) * 1.0

        btn_pause = getattr(constants, 'BUTTON_PAUSE', 1)  # Button B (暂停/急停)
        btn_start = getattr(constants, 'BUTTON_START', 0)  # Button A (启动/恢复)
        btn_abort = getattr(constants, 'BUTTON_ABORT', 1)

        # 1. 按钮 B (Pause / Stop): 急停并即时刹停，任务状态保持不变 (保持 running)，路径不清除
        if (len(joy_msg.buttons) > btn_pause and joy_msg.buttons[btn_pause] == 1) or \
           (len(joy_msg.buttons) > btn_abort and joy_msg.buttons[btn_abort] == 1):
            self.is_abort_goal = False
            self.user_pause_latched = True
            self._stop_robot()
            if hasattr(self, 'blocked_detector') and hasattr(self, 'path_tracker'):
                self.blocked_detector.reset(
                    self.robot_odom_time,
                    self.path_tracker.current_progress if self.path_tracker.has_path() else 0.0
                )
            self.get_logger().warn(
                '\033[93m[Joystick] Button B pressed: Chassis EMERGENCY STOP (cmd_vel=0, path retained). '
                f'State stays {self.state.value} (never FAILED); press A to resume.\033[0m'
            )

        dx, dy, dz = self._moving_xyz_with_buttons(joy_msg, scale=constants.MOVING_SCALE)
        self.moving_goal_delta[0] += dx
        self.moving_goal_delta[1] += dy
        self.moving_goal_delta[2] += dz

        current_time = time.time()
        cooldown = constants.TRIGGER_BUTTON_COOLDOWN

        # 2. 按钮 A (Start / Resume): 启动导航或从暂停状态恢复
        if (current_time - self.last_trigger_time) > cooldown and \
           len(joy_msg.buttons) > btn_start and joy_msg.buttons[btn_start] == 1:
            self.last_trigger_time = current_time
            self.is_abort_goal = False
            self.goal_reached_latched = False
            self.user_pause_latched = False
            self.mission_pause_latched = False
            self.unlock_chassis()

            if self.path_tracker.has_path():
                # Realign path tracker to current robot pose before resuming
                pos_in_frame, _ = self.get_robot_pose_in_frame('map')
                pos_check = pos_in_frame if pos_in_frame is not None else self.robot_pos_w
                if pos_check is not None:
                    self.path_tracker.realign_to_robot(pos_check[:2])

                # Reset blocked detector so resuming has a clean 4.0s stall detection window
                if hasattr(self, 'blocked_detector'):
                    self.blocked_detector.reset(self.robot_odom_time, self.path_tracker.current_progress)

                self.set_state(NavState.RUNNING, reason="Joystick A button (Resume Path) pressed")
                self.get_logger().info(
                    '\033[92m[Joystick] Button A pressed: Resumed global path navigation with realigned progress!\033[0m'
                )
            elif self.target_pos_w is not None or self.last_target_pos is not None:
                if self.target_pos_w is None and self.last_target_pos is not None:
                    self.target_pos_w = list(self.last_target_pos)
                self.set_state(NavState.RUNNING, reason="Joystick A button (Start/Resume Goal) pressed")
                self.get_logger().info(
                    '\033[92m' +
                    f'[Joystick] Button A pressed: Started/Resumed goal navigation to [{self.target_pos_w[0]:.2f}, {self.target_pos_w[1]:.2f}, {self.target_pos_w[2]:.2f}]!' +
                    '\033[0m'
                )
            elif self.waypoint_manager.has_home_waypoints():
                self.get_logger().info('\033[92m[Joystick] Button A pressed: Starting home waypoint sequence!\033[0m')
                self.waypoint_manager.start_home_waypoint_sequence()
            elif self.waypoint_manager.has_inversed_waypoints():
                self.get_logger().info('\033[92m[Joystick] Button A pressed: Starting inversed waypoint sequence!\033[0m')
                self.waypoint_manager.start_inversed_waypoint_sequence()
            else:
                self.get_logger().info(
                    '\033[93m[Joystick] Button A pressed: Chassis unlocked, waiting for target goal or path.\033[0m'
                )

        if not self.is_abort_goal and (current_time - self.last_trigger_time) > cooldown and \
           len(joy_msg.buttons) > constants.BUTTON_SEND_GOAL and joy_msg.buttons[constants.BUTTON_SEND_GOAL] == 1:
            self.get_logger().warn('Trigger moving goal')
            self._publish_moving_goal()
            self.last_trigger_time = current_time

        if (current_time - self.last_trigger_time) > cooldown and \
           len(joy_msg.buttons) > constants.BUTTON_RECORD_WAYPOINT and joy_msg.buttons[constants.BUTTON_RECORD_WAYPOINT] == 1:
            self.waypoint_manager.record_waypoint(self.robot_pos_w)
            self.last_trigger_time = current_time

        if (current_time - self.last_trigger_time) > cooldown and \
           len(joy_msg.buttons) > constants.BUTTON_CLEAR_WAYPOINT and joy_msg.buttons[constants.BUTTON_CLEAR_WAYPOINT] == 1:
            self.waypoint_manager.remove_last_waypoint()
            self.last_trigger_time = current_time

        if joy_msg.axes[constants.JOYSTICK_AXIS_SMART] < -0.5:
            # Smart joystick mode enabled
            if not self.smart_joystick_mode_active:
                # Entering smart joystick mode for the first time
                self.smart_joystick_mode_active = True
                self.smart_joystick_goal_aborted = False

            # Abort current goal only once when entering smart joystick mode
            if not self.smart_joystick_goal_aborted and self.target_pos_w is not None:
                self.is_abort_goal = True
                self.smart_joystick_goal_aborted = True
                self.get_logger().info('Smart joystick mode: aborting current navigation goal')

            # Store the latest joystick axes values
            # Goal will be updated at controlled frequency in a timer callback
            self.latest_joystick_axes = [
                joy_msg.axes[constants.JOYSTICK_AXIS_LINEAR_X],
                joy_msg.axes[constants.JOYSTICK_AXIS_LINEAR_Y],
                joy_msg.axes[constants.JOYSTICK_AXIS_LINEAR_Z]
            ]

        else:
            # Smart joystick mode disabled - use direct joystick control
            if self.smart_joystick_mode_active:
                # Exiting smart joystick mode
                self.smart_joystick_mode_active = False
                self.is_abort_goal = True
                self.get_logger().info('Exiting smart joystick mode: aborting current navigation goal')

            self._reset_smart_joystick_goal()
            # Use the joystick axes to directly control the robot
            self.joy_linear_x = joy_msg.axes[constants.JOYSTICK_AXIS_LINEAR_X] * constants.LINEAR_SCALE * 1.5
            self.joy_linear_y = joy_msg.axes[constants.JOYSTICK_AXIS_LINEAR_Y] * constants.LINEAR_SCALE
            self.joy_angular_z = joy_msg.axes[constants.JOYSTICK_AXIS_ANGULAR_Z] * constants.ANGULAR_SCALE

        if joy_msg.buttons[constants.BUTTON_RESET_HIDDEN_STATE] == 1:
            self.is_reset_hidden_state = True
            self.get_logger().warn('Force Reset hidden state')

        self.joy_time = time.time()

    def _generate_waypoint_using_joystick(self, linear_x, linear_y, linear_z):
        """Generate a waypoint using joystick inputs relative to robot's current position.

        The goal is always calculated as an offset from the current robot position,
        preventing unbounded accumulation. Low-pass filtering is applied for smoothness.

        Args:
            linear_x: Joystick input for forward/backward
            linear_y: Joystick input for left/right
            linear_z: Joystick input for up/down
        """
        if self.robot_pos_w is None or self.robot_orientation_w is None:
            return

        # Scale joystick inputs to goal offset in robot frame
        goal_offset_robot = np.array([
            linear_x * constants.SMART_JOYSTICK_SCALE,
            linear_y * constants.SMART_JOYSTICK_SCALE,
            linear_z * constants.SMART_JOYSTICK_SCALE * constants.SMART_JOYSTICK_Z_SCALE
        ], dtype=np.float32)

        # Transform the offset from robot frame to world frame
        robot_ori = np.array(self.robot_orientation_w, dtype=np.float32)
        robot_yaw_ori = yaw_quat(robot_ori)

        # Transform the offset (rotation only, no translation)
        goal_offset_world = transform_points(
            goal_offset_robot[np.newaxis],
            np.zeros(3, dtype=np.float32)[np.newaxis],  # Zero translation
            robot_yaw_ori[np.newaxis]
        )[0]

        # Calculate target goal as robot position + offset (always relative to current position)
        target_goal_world = [
            self.robot_pos_w[0] + goal_offset_world[0].item(),
            self.robot_pos_w[1] + goal_offset_world[1].item(),
            self.robot_pos_w[2] + goal_offset_world[2].item()
        ]

        # Apply low-pass filter to smooth goal changes
        # If this is the first update or goal was reset, initialize to target
        if self.prev_smart_joystick_goal == [0.0, 0.0, 0.0]:
            self.smart_joystick_goal = target_goal_world
        else:
            alpha = constants.SMART_JOYSTICK_FILTER_ALPHA
            self.smart_joystick_goal = [
                alpha * target_goal_world[0] + (1 - alpha) * self.prev_smart_joystick_goal[0],
                alpha * target_goal_world[1] + (1 - alpha) * self.prev_smart_joystick_goal[1],
                alpha * target_goal_world[2] + (1 - alpha) * self.prev_smart_joystick_goal[2]
            ]

        # Update previous goal for next iteration
        self.prev_smart_joystick_goal = list(self.smart_joystick_goal)

    def _publish_smart_joystick_goal(self):
        """Publish the smart joystick goal (already in world frame)."""
        if self.robot_pos_w is None or self.robot_orientation_w is None:
            self.get_logger().warn('Cannot publish smart joystick goal: robot pose not available')
            return

        # Goal is already in world frame, just publish it directly
        self._publish_goal(self.smart_joystick_goal)

    def _reset_smart_joystick_goal(self):
        """Reset smart joystick goal state to origin."""
        self.smart_joystick_goal = [0.0, 0.0, 0.0]
        self.prev_smart_joystick_goal = [0.0, 0.0, 0.0]


    def _moving_xyz_with_buttons(self, joy_msg: Joy, scale=1.0):
        """Map discrete button presses to movement increments.

        Args:
            joy_msg: Joystick message
            scale: Scale factor for movement

        Returns:
            Tuple of (dx, dy, dz) increments
        """
        dx = scale * (bool(joy_msg.buttons[constants.BUTTON_FORWARD]) -
                      bool(joy_msg.buttons[constants.BUTTON_BACKWARD]))
        dy = scale * (bool(joy_msg.buttons[constants.BUTTON_LEFT]) -
                      bool(joy_msg.buttons[constants.BUTTON_RIGHT]))
        dz = (scale / 5.0) * (bool(joy_msg.buttons[constants.BUTTON_UP]) -
                               bool(joy_msg.buttons[constants.BUTTON_DOWN]))
        return dx, dy, dz

    def _publish_goal(self, goal_pos):
        """Publish a goal pose to the unified goal_pose topic.

        Args:
            goal_pos: Goal position [x, y, z] in world frame
        """
        goal_pose = PoseStamped()
        goal_pose.header = Header()
        goal_pose.header.stamp = Time(nanoseconds=int(self.robot_odom_time * 1e9)).to_msg()
        goal_pose.header.frame_id = self.map_frame_id
        goal_pose.pose.position.x = goal_pos[0]
        goal_pose.pose.position.y = goal_pos[1]
        goal_pose.pose.position.z = goal_pos[2]
        self.goal_pose_publisher.publish(goal_pose)

    def _publish_moving_goal(self):
        """Convert moving goal delta from robot frame to world frame and publish."""
        if self.robot_pos_w is None or self.robot_orientation_w is None:
            self.get_logger().warn('Cannot publish moving goal: robot pose/orientation not yet set.')
            return

        robot_pos = np.array(self.robot_pos_w, dtype=np.float32)
        robot_ori = np.array(self.robot_orientation_w, dtype=np.float32)
        robot_yaw_ori = yaw_quat(robot_ori)

        moving_goal_pos = np.array(self.moving_goal_delta, dtype=np.float32)
        # Transform robot-frame delta to world-frame coordinate
        moving_goal_pos_w = transform_points(
            moving_goal_pos[np.newaxis],
            robot_pos[np.newaxis],
            robot_yaw_ori[np.newaxis]
        )

        # Publish the world-frame goal
        self._publish_goal(moving_goal_pos_w[0].tolist())

        # Reset the moving_goal_delta
        self._reset_moving_goal()

    def publish_recorded_waypoints(self):
        """Timer callback to publish recorded waypoints sequentially."""
        if self.robot_pos_w is None:
            self.get_logger().warn(
                'Waiting for robot position to initialize (waiting for odometry on "/lio/robo/odom")...',
                throttle_duration_sec=4.0
            )
            return

        # Visualize waypoints
        self.visualization_manager.publish_waypoints_marker(
            self.waypoint_manager.waypoints_visualization,
            self.map_frame_id,
            self.get_clock(),
            self.recorded_waypoints_marker_pub
        )

        # Publish home waypoints
        if self.waypoint_manager.is_home_sequence_active() and self.waypoint_manager.has_home_waypoints():
            if self.target_pos_w is None or self._check_near_goal(self.target_pos_w, self.robot_pos_w):
                next_wp = self.waypoint_manager.get_next_waypoint_home()
                self.get_logger().info(f'Publishing next waypoint: {next_wp}')
                self._publish_goal(next_wp)
            else:
                self.get_logger().info('Tracking the current waypoint ...')

            if not self.waypoint_manager.has_home_waypoints():
                self.waypoint_manager.stop_home_waypoint_sequence()

        # Publish inversed waypoints
        if self.waypoint_manager.is_inversed_sequence_active() and self.waypoint_manager.has_inversed_waypoints():
            if self.target_pos_w is None or self._check_near_goal(self.target_pos_w, self.robot_pos_w):
                next_wp = self.waypoint_manager.get_next_waypoint_inversed()
                self.get_logger().info(f'Publishing next inversed waypoint: {next_wp}')
                self._publish_goal(next_wp)
            else:
                self.get_logger().info('Tracking the current waypoint ...')

            if not self.waypoint_manager.has_inversed_waypoints():
                self.waypoint_manager.stop_inversed_waypoint_sequence()

        # Reset visualization if all waypoints published
        self.waypoint_manager.reset_visualization_if_complete()

    def _check_near_goal(self, target_pos_w, robot_pos_w):
        """Check if robot is near the goal (wider threshold than arrival).

        Args:
            target_pos_w: Target position in world frame
            robot_pos_w: Robot position in world frame

        Returns:
            True if near the goal, False otherwise
        """
        if target_pos_w is None or robot_pos_w is None:
            return False

        dist = np.linalg.norm(np.array(target_pos_w[:2]) - np.array(robot_pos_w[:2]))
        threshold = self.arrive_goal_threshold * constants.NEAR_GOAL_THRESHOLD_MULTIPLIER
        if dist > threshold:
            return False
        else:
            self.get_logger().info('Near the current goal position.')
            return True

    def _check_goal_reached(self, target_pos_w, robot_pos_w, target_yaw_w=None, robot_orientation_w=None,
                            arrive_threshold=None, require_heading=True):
        """Check if robot has arrived at the goal.

        Args:
            target_pos_w: Target position in world frame
            robot_pos_w: Robot position in world frame
            target_yaw_w: Target yaw heading in world frame (radians)
            robot_orientation_w: Robot orientation quaternion [w, x, y, z]
            arrive_threshold: Optional arrival radius override (m)
            require_heading: Legacy heading gate for heading-aware policies.
                Single goals set this to False and perform explicit in-place
                alignment after position arrival instead.

        Returns:
            True if arrived, False otherwise
        """
        if target_pos_w is None or robot_pos_w is None:
            return False

        threshold = self.arrive_goal_threshold if arrive_threshold is None else arrive_threshold
        dist = np.linalg.norm(np.array(target_pos_w[:2]) - np.array(robot_pos_w[:2]))
        if dist > threshold:
            return False

        if (require_heading and getattr(self.model, 'has_heading', False)
                and target_yaw_w is not None and robot_orientation_w is not None):
            qw, qx, qy, qz = robot_orientation_w
            robot_yaw = np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
            yaw_diff = abs((target_yaw_w - robot_yaw + np.pi) % (2.0 * np.pi) - np.pi)
            if yaw_diff > self.arrive_heading_threshold:
                self.get_logger().info(
                    f'At goal position ({dist:.2f}m <= {threshold:.2f}m), '
                    f'aligning heading: {np.degrees(yaw_diff):.1f}° > {np.degrees(self.arrive_heading_threshold):.1f}°'
                )
                return False

        suffix = " and heading" if require_heading else " (heading handled after arrival)"
        self.get_logger().info(f'Arrived at the goal position{suffix}. Distance: {dist:.3f}m <= {threshold:.3f}m')
        return True

    def _is_base_frame_goal(self, frame_id: str) -> bool:
        """Decide whether an incoming goal is expressed in the robot base frame."""
        if self.goal_frame_mode == 'base':
            return True
        if self.goal_frame_mode == 'world':
            return False
        return frame_id in self.base_frame_ids

    def _handle_base_frame_goal(self, msg: PoseStamped):
        """Transform a base-frame (VLN) goal into the world frame.

        The goal is transformed once, at receipt time, using the current robot
        pose from odometry. Its orientation, when present, is treated as a
        heading offset relative to the robot's current heading.

        Arrival uses ``base_goal_arrive_threshold`` (default 10 cm). Every
        incoming point is re-latched to the world frame at receipt time, so
        VLN may refine a point near the previous one; the robot simply follows
        the newest target and stops once it is within the arrival radius.

        Points closer than ``near_goal_align_radius`` (default 0.15 m) are
        treated as turn commands instead: the policy has no stop-at-goal
        behaviour and oscillates at such ranges, so the node only rotates in
        place toward the point/orientation and never translates. A one-shot
        point that was far at receipt is switched when the robot gets within
        the radius of the latched target (see generate_cmd_vel).
        """
        if self.robot_pos_w is None or self.robot_orientation_w is None:
            self.get_logger().warn(
                'Base-frame goal received before odometry is ready; ignoring it.',
                throttle_duration_sec=2.0
            )
            return

        p_b = np.array([
            msg.pose.position.x,
            msg.pose.position.y,
            msg.pose.position.z
        ], dtype=np.float32)
        if not np.all(np.isfinite(p_b)):
            self.get_logger().warn('Ignoring base-frame goal with non-finite position.')
            return

        dist_b = float(np.linalg.norm(p_b))
        if self.base_goal_max_distance > 0.0 and dist_b > self.base_goal_max_distance:
            p_b = p_b * (self.base_goal_max_distance / dist_b)
            self.get_logger().warn(
                f'Base-frame goal clamped from {dist_b:.2f}m to {self.base_goal_max_distance:.2f}m.',
                throttle_duration_sec=2.0
            )

        robot_pos = np.array(self.robot_pos_w, dtype=np.float32)[np.newaxis]
        robot_ori = np.array(self.robot_orientation_w, dtype=np.float32)[np.newaxis]
        p_w = transform_points(p_b[np.newaxis], robot_pos, robot_ori)[0]

        goal_pos = [float(p_w[0]), float(p_w[1]), float(p_w[2])]

        # Heading: relative yaw offset applied on top of the current robot yaw.
        q = msg.pose.orientation
        norm_sq = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w
        goal_has_heading = norm_sq > 0.5
        qw, qx, qy, qz = self.robot_orientation_w
        robot_yaw = np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        if goal_has_heading:
            rel_yaw = np.arctan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
            target_yaw = robot_yaw + rel_yaw
            target_yaw = float(np.arctan2(np.sin(target_yaw), np.cos(target_yaw)))
        else:
            target_yaw = float(robot_yaw)

        dist_xy = float(np.hypot(float(p_b[0]), float(p_b[1])))
        near_align = self._update_near_goal_align(
            dist_xy, p_b, robot_yaw, target_yaw, goal_has_heading
        )

        if not near_align and self._is_repeated_goal_during_alignment(goal_pos, target_yaw, goal_has_heading):
            # Keep turning to the already latched heading; merely refresh the
            # watchdog timestamp so the stream is not mistaken for a stale one.
            self.last_goal_rx_time = time.time()
            self.get_logger().info(
                '[VLN] Repeated final goal ignored while aligning heading.',
                throttle_duration_sec=1.0
            )
            return

        self.target_pos_w = goal_pos
        self.last_target_pos = list(goal_pos)
        self.target_yaw_w = (
            float(self.near_goal_align_target_yaw)
            if near_align and self.near_goal_align_target_yaw is not None
            else target_yaw
        )
        self.goal_has_heading = goal_has_heading

        self.goal_is_relative = True
        self.last_goal_rx_time = time.time()

        self.path_tracker.clear()
        self.blocked_detector.reset(self.robot_odom_time, progress_s=0.0)
        self.is_aligning_heading = False
        self.heading_align_target_yaw = None
        self.heading_align_terminal_pos = None
        self.heading_align_start_time = None
        self.heading_align_stable_count = 0
        self.heading_align_frame_id = None
        if self.state == NavState.STOPPED or getattr(self, 'mission_pause_latched', False):
            # Explicit /mission/control pause: the continuously publishing VLN
            # stream must not override it.
            self._stop_robot()
            self.set_state(NavState.STOPPED, reason="Paused: new goal retained until resume")
            self.get_logger().info(
                'VLN goal updated, but the robot stays STOPPED (mission pause). '
                'Press A / resume to continue.',
                throttle_duration_sec=2.0
            )
        else:
            self.set_state(NavState.RUNNING, reason="VLN base-frame goal received")
            if self.user_pause_latched:
                # B emergency stop: the mission stays RUNNING, but the chassis
                # gate is closed so the robot must not drive until A.
                self._stop_robot()

        robot_pos_str = f"[{self.robot_pos_w[0]:.2f}, {self.robot_pos_w[1]:.2f}, {self.robot_pos_w[2]:.2f}]"
        goal_stamp = msg.header.stamp
        goal_stamp_s = goal_stamp.sec + goal_stamp.nanosec * 1e-9
        # The point is projected with the pose at receipt; this age shows how
        # stale the upstream frame was (capture -> latch latency).
        goal_age = self.robot_odom_time - goal_stamp_s if goal_stamp_s > 0.0 else None
        age_str = f' stamp_age={goal_age * 1000.0:.0f}ms' if goal_age is not None else ""
        align_str = ' [near-align: in place, no translation]' if near_align else ''
        self.get_logger().info(
            '\033[96m' +
            f'[VLN] base goal=[{p_b[0]:.2f}, {p_b[1]:.2f}, {p_b[2]:.2f}] ({dist_b:.2f}m) '
            f'frame={msg.header.frame_id.strip() or "-"}{age_str} -> '
            f'world=[{self.target_pos_w[0]:.2f}, {self.target_pos_w[1]:.2f}, {self.target_pos_w[2]:.2f}], '
            f'target_yaw: {self.target_yaw_w:.2f} rad ({np.degrees(self.target_yaw_w):.1f}°), '
            f'Robot: {robot_pos_str}. Arrival radius: {self.base_goal_arrive_threshold:.2f}m'
            f'{align_str}.'
            '\033[0m',
            throttle_duration_sec=0.5
        )

    def target_position_callback(self, msg: PoseStamped):
        """Process incoming goal pose messages.

        Two goal interpretations are supported (parameter ``goal_frame_mode``):
          * ``world`` / ``auto``: absolute goal in the odometry frame
            (``map`` / ``world`` / ``odom`` / matching ``map_frame_id``).
          * ``base`` (or a ``frame_id`` listed in ``base_frame_ids``, e.g.
            ``base_link``): goal expressed in the robot base frame, intended
            for an upstream VLN module. The point is transformed into the
            world frame using the current robot pose and followed until the
            robot is within ``base_goal_arrive_threshold`` (default 10 cm).

        Args:
            msg: PoseStamped message with goal position
        """
        frame_id = msg.header.frame_id.strip()

        if self._is_base_frame_goal(frame_id):
            self._handle_base_frame_goal(msg)
            return

        # Accept map, world, odom, empty string, or matching map_frame_id
        valid_frames = {self.map_frame_id, 'world', 'map', 'odom', ''}
        if self.map_frame_id and frame_id not in valid_frames:
            self.get_logger().error(
                '\033[91m' +
                f'Target frame_id "{frame_id}" does not match odometry frame_id "{self.map_frame_id}"' +
                '\033[0m'
            )
            return

        # If the received goal z is zero or very close to zero, use the robot's current z
        goal_z = msg.pose.position.z
        if abs(goal_z) < 1e-3:
            # Use robot's current z if available, otherwise fallback to received z
            if self.robot_pos_w is not None:
                goal_z = self.robot_pos_w[2]
            else:
                self.get_logger().warn('Robot position not available, using received z for target.')
        goal_pos = [
            msg.pose.position.x,
            msg.pose.position.y,
            goal_z
        ]
        # State fields are assigned after the duplicate-alignment check below.

        # Parse target orientation
        q = msg.pose.orientation
        norm_sq = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w
        goal_has_heading = norm_sq > 0.5
        if goal_has_heading:
            target_yaw = np.arctan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        else:
            if self.robot_orientation_w is not None:
                qw, qx, qy, qz = self.robot_orientation_w
                target_yaw = np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
            else:
                target_yaw = 0.0

        if self._is_repeated_goal_during_alignment(goal_pos, target_yaw, goal_has_heading):
            self.get_logger().info(
                'Repeated goal ignored while aligning heading.',
                throttle_duration_sec=1.0
            )
            return

        # Absolute goal: leave VLN streaming mode.
        self.goal_is_relative = False
        self.last_goal_rx_time = None
        self.target_pos_w = goal_pos
        self.last_target_pos = list(goal_pos)
        self.target_yaw_w = target_yaw
        self.goal_has_heading = goal_has_heading

        dist = np.linalg.norm(np.array(self.target_pos_w[:2]) - np.array(self.robot_pos_w[:2])) if self.robot_pos_w is not None else -1.0
        robot_pos_str = f"[{self.robot_pos_w[0]:.2f}, {self.robot_pos_w[1]:.2f}, {self.robot_pos_w[2]:.2f}]" if self.robot_pos_w else "N/A"
        self.path_tracker.clear()
        self.blocked_detector.reset(self.robot_odom_time, progress_s=0.0)
        self.is_aligning_heading = False
        self._reset_near_goal_align()
        self.heading_align_target_yaw = None
        self.heading_align_terminal_pos = None
        self.heading_align_start_time = None
        self.heading_align_stable_count = 0
        self.heading_align_frame_id = None
        if self.state == NavState.STOPPED or getattr(self, 'mission_pause_latched', False):
            # Explicit /mission/control pause: keep the goal latched and stay
            # STOPPED until A / resume.
            self._stop_robot()
            self.set_state(NavState.STOPPED, reason="Paused: new goal retained until resume")
            self.get_logger().info(
                '\033[93m' +
                'New target received, but the robot stays STOPPED (mission pause). '
                'Press A / resume to continue.' +
                '\033[0m'
            )
        else:
            self.set_state(NavState.RUNNING, reason="Single goal received")
            if self.user_pause_latched:
                # B emergency stop: the mission stays RUNNING, but the chassis
                # gate is closed so the robot must not drive until A.
                self._stop_robot()
                self.get_logger().info(
                    '\033[93m' +
                    'New target received while the chassis motion gate is closed by B: '
                    'state stays RUNNING, robot braked until A.' +
                    '\033[0m'
                )
        self.get_logger().info(
            '\033[92m' +
            f'Received new target position: [{self.target_pos_w[0]:.2f}, {self.target_pos_w[1]:.2f}, {self.target_pos_w[2]:.2f}], ' +
            f'target_yaw: {self.target_yaw_w:.2f} rad ({np.degrees(self.target_yaw_w):.1f}°), ' +
            f'Robot: {robot_pos_str}, Distance: {dist:.2f}m' +
            '\033[0m'
        )

    def _reset_last_action(self):
        """Reset the last action vector and filter state.

        Returns:
            Zero action vector [0, 0, 0]
        """
        self.prev_cmd = np.zeros(3)
        return [0.0, 0.0, 0.0]

    def _reset_joystick(self):
        """Reset joystick control deltas to zero."""
        self.joy_linear_x = 0.0
        self.joy_linear_y = 0.0
        self.joy_angular_z = 0.0

    def _reset_moving_goal(self):
        """Reset moving goal delta to zero."""
        self.moving_goal_delta = [0.0, 0.0, 0.0]
        self.get_logger().info('Reset moving goal delta.')

    def publish_target_vector(self):
        """Timer callback to continuously publish target vector marker."""
        if self.robot_pos_w is None or self.robot_orientation_w is None:
            return

        # Use current or last target
        tgt = self.target_pos_w if self.target_pos_w is not None else self.last_target_pos
        if tgt is None:
            return

        # Transform target position to robot frame
        _, target_vec_b = self.model.normalize_target_position(
            tgt, self.robot_pos_w, self.robot_orientation_w
        )

        # Publish visualization marker
        self.visualization_manager.publish_target_vector_marker(
            target_vec_b, self.robot_odom_time, self.robot_frame_id,
            self.goal_vector_marker_publisher
        )

    def update_smart_joystick_goal(self):
        """Timer callback to update smart joystick goal at controlled frequency."""
        if not self.smart_joystick_mode_active:
            return

        # Generate and publish waypoint using the latest joystick axes
        self._generate_waypoint_using_joystick(
            self.latest_joystick_axes[0],
            self.latest_joystick_axes[1],
            self.latest_joystick_axes[2]
        )
        self._publish_smart_joystick_goal()


# --------------------------------------------------------------------------------
# Main: initialize and spin
# --------------------------------------------------------------------------------
def main(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--sim', action='store_true', help='run in simulation mode')
    parser.add_argument('--policy-path', type=str, default=None, help='Path to custom nav_policy.onnx')
    # Legacy alias. Must default to None: a non-None default silently overrides
    # the ROS parameter ``segment_arrive_threshold`` (see the elif below), which
    # is how ``-p segment_arrive_threshold:=X`` used to be ignored.
    parser.add_argument('--arrive-threshold', type=float, default=None,
                        help='Legacy alias of --segment-arrive-threshold '
                             '(absent: the ROS segment_arrive_threshold parameter wins)')
    parser.add_argument('--path-topic', type=str, default=None, help='Global path topic name (default: /global_path)')
    parser.add_argument('--stop-topic', type=str, default=None, help='Mission control topic name (default: /mission/control)')
    parser.add_argument('--control-topic', type=str, default=None, help='Mission control topic alias (default: /mission/control)')
    parser.add_argument('--status-topic', type=str, default=None, help='Local planner status topic name (default: /local_planner/status)')
    parser.add_argument('--status-msgs-format', type=str, default=None, choices=['string_brackets', 'list', 'empty_string', 'brackets_all'], help='Format for msgs in status JSON: string_brackets ("[]"), list ([]), empty_string ("")')
    parser.add_argument('--cmd-vel-topic', type=str, default=None, help='Velocity command topic name (default: /cmd_vel)')
    parser.add_argument('--motion-enable-topic', type=str, default=None, help='Chassis motion enable topic name (default: /motion_enabled)')
    parser.add_argument('--odom-topic', type=str, default=None, help='Robot odometry topic name (default: /lio/robo/odom)')
    parser.add_argument('--lookahead-distance', type=float, default=None, help='Dynamic lookahead distance in meters (default: 2.0)')
    parser.add_argument('--report-failure', dest='report_failure', action='store_true', default=None, help='Enable reporting FAILED/ERROR states (default: True)')
    parser.add_argument('--no-report-failure', dest='report_failure', action='store_false', help='Disable reporting FAILED/ERROR states')
    parser.add_argument('--segment-arrive-threshold', type=float, default=None, help='Segment arrival distance threshold in meters (default: 0.15)')
    parser.add_argument('--blocked-timeout', type=float, default=None, help='Stall detection timeout in seconds (default: 4.0)')
    known_args, ros_args = parser.parse_known_args(args=args)
    rclpy.init(args=ros_args)
    use_sim = known_args.sim

    pkg_name = 'rl_nav_controller'
    pkg_path = get_package_share_directory(pkg_name)
    preprocess_model_path = os.path.join(pkg_path, 'deployment_policies', 'vae_realsense_3.onnx')
    
    if known_args.policy_path:
        policy_model_path = os.path.expanduser(known_args.policy_path)
    else:
        policy_model_path = os.path.join(pkg_path, 'deployment_policies', 'nav_policy.onnx')

    navigation_policy_node = NavigationPolicyNode(
        preprocess_model_path=preprocess_model_path,
        policy_model_path=policy_model_path,
        min_depth=0.25,
        max_depth=10.0,
        control_frequency=5.0,
        # Single-goal arrival radius. ``--arrive-threshold`` is an alias of the
        # segment threshold, so absence of the flag keeps the historical 0.45 m
        # here instead of leaking None into arrive_goal_threshold.
        arrive_threshold=(known_args.arrive_threshold
                          if known_args.arrive_threshold is not None else 0.45),
        use_sim=use_sim
    )

    if known_args.path_topic:
        navigation_policy_node.path_topic = known_args.path_topic
    if known_args.control_topic:
        navigation_policy_node.stop_topic = known_args.control_topic
    elif known_args.stop_topic:
        navigation_policy_node.stop_topic = known_args.stop_topic
    if known_args.status_topic:
        navigation_policy_node.status_topic = known_args.status_topic
    if known_args.status_msgs_format:
        navigation_policy_node.status_msgs_format = known_args.status_msgs_format
    if known_args.cmd_vel_topic:
        navigation_policy_node.cmd_vel_topic = known_args.cmd_vel_topic
    if known_args.motion_enable_topic:
        navigation_policy_node.motion_enable_topic = known_args.motion_enable_topic
    if known_args.odom_topic:
        navigation_policy_node.odom_topic = known_args.odom_topic
    if known_args.lookahead_distance is not None:
        navigation_policy_node.lookahead_distance = known_args.lookahead_distance
    if known_args.report_failure is not None:
        navigation_policy_node.report_failure = known_args.report_failure
    if known_args.segment_arrive_threshold is not None:
        navigation_policy_node.segment_arrive_threshold = known_args.segment_arrive_threshold
    elif known_args.arrive_threshold is not None:
        navigation_policy_node.segment_arrive_threshold = known_args.arrive_threshold
    if known_args.blocked_timeout is not None:
        navigation_policy_node.blocked_timeout = known_args.blocked_timeout
        navigation_policy_node.blocked_detector.timeout = known_args.blocked_timeout

    navigation_policy_node.get_logger().info(
        f'RL Navigation launched in {"SIMULATION" if use_sim else "REAL-HARDWARE"} mode. '
        f'Segment arrive threshold: {navigation_policy_node.segment_arrive_threshold:.3f}m, '
        f'Lookahead: {navigation_policy_node.lookahead_distance:.2f}m, '
        f'Report failure: {navigation_policy_node.report_failure}'
    )
    navigation_policy_node.get_logger().info(
        '\033[92m' + f'Active navigation policy model: {policy_model_path}' + '\033[0m'
    )

    try:
        rclpy.spin(navigation_policy_node)
    except KeyboardInterrupt:
        pass
    except Exception as e:
        import traceback
        traceback.print_exc()
        try:
            navigation_policy_node.get_logger().error(f'Uncaught exception in spin: {e}')
        except Exception:
            pass
    finally:
        try:
            navigation_policy_node.lock_chassis()
        except Exception:
            pass
        try:
            navigation_policy_node.destroy_node()
        except Exception:
            pass
        try:
            if rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass

if __name__ == '__main__':
    main()
