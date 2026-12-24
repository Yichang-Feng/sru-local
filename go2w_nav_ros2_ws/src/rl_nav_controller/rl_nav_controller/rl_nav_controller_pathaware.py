#!/usr/bin/env python3
"""Path-aware SRU local planner node (ROS 2).

Same role as the old ``rl_nav_controller_stairs`` node -- subscribe to the global path, publish
``/cmd_vel`` and ``/local_planner/status`` -- but the observation and the policy are the
path-aware pair:

    obs 2596 = [proprio 12 | target_path_local 24 | depth 2560]
    path 24  = 6 local points at 0.4/0.8/1.2/2.0/3.0/4.5 m from `s_track` (see path_obs.py)
    policy.onnx      : obs -> pre-tanh action (3), with explicit h/c inputs and outputs
    vae_encoder.onnx : 1x1x40x64 depth -> 1x64x5x8 features, flattened to 2560

The actor sees **only** the six-point local path window (no global `target_path`, no
`target_position`; actor-local-only contract, 2026-12-18) plus depth; the export uses the
PathContextFiLM + near/far query split architecture. The node's job is to hand it the local path
exactly as the simulation encoded it and to keep the episode semantics (hidden-state reset per
segment, arrival at the path terminal, watchdogs). The forward vx command is non-negative
(`vx = 1.5 * max(tanh(a_vx), 0)`, 2026-12-21 no-reverse action space).

Topics (defaults match ``config/path_aware.yaml`` and the sru-local stack):

    in  : /global_path (nav_msgs/Path), /goal_3d (PoseStamped, optional override),
          /odom (nav_msgs/Odometry), depth (sensor_msgs/Image),
          /mission/control (std_msgs/String: pause/stop/resume/continue),
          /motion_enabled (std_msgs/Bool: A/B gate from the chassis bridge)
    out : /cmd_vel (geometry_msgs/Twist), /local_planner/status (std_msgs/String JSON),
          /startNavi (std_msgs/Bool)

Placement: copy this file into ``go2w_nav_ros2_ws/src/rl_nav_controller/rl_nav_controller/``
next to ``path_obs.py``, and the two ONNX files into ``deployment_policies/``. The import and model
fallbacks below also let it run straight from this repository.
"""

from __future__ import annotations

import json
import os
import sys
import time
from enum import Enum

import cv2
import numpy as np
import onnxruntime as ort
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from rclpy.time import Time
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, Float64MultiArray, String

try:  # installed package layout
    from rl_nav_controller.path_obs import (
        LOCAL_DISTANCES_M,
        LOCAL_HORIZON_M,
        OBS_DIM,
        PathObsBuilder,
        assemble_policy_obs,
    )
except ImportError:  # running from the source tree
    _here = os.path.dirname(os.path.abspath(__file__))
    for _candidate in (_here, os.path.dirname(_here), os.path.dirname(os.path.dirname(_here))):
        if _candidate not in sys.path:
            sys.path.insert(0, _candidate)
    from path_obs import (  # type: ignore[no-redef]
        LOCAL_DISTANCES_M,
        LOCAL_HORIZON_M,
        OBS_DIM,
        PathObsBuilder,
        assemble_policy_obs,
    )

try:
    import tf2_ros

    HAS_TF2 = True
except ImportError:  # pragma: no cover - depends on the robot image
    HAS_TF2 = False

ACTION_SCALE = np.array([1.5, 1.0, 1.0], dtype=np.float64)


class NavState(str, Enum):
    """States reported on /local_planner/status (same vocabulary as the old node)."""

    IDLE = "idle"
    RUNNING = "running"
    GOAL_REACHED = "goal_reached"
    FAILED = "failed"
    ERROR = "error"
    STOPPED = "stopped"


def _motion_enable_qos() -> QoSProfile:
    """VOLATILE + RELIABLE: the chassis bridges publish these topics VOLATILE (see sru-local)."""
    return QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE)


def _concrete_shape(spec) -> tuple[int, ...]:
    """ONNX Runtime reports symbolic dims as strings; the node always runs batch size 1."""
    return tuple(d if isinstance(d, int) else 1 for d in spec.shape)


def _as_bool(value) -> bool:
    """YAML gives real bools, a launch file may hand over the string 'false'."""
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def projected_gravity(quat: np.ndarray) -> np.ndarray:
    """World gravity (0, 0, -1) expressed in the base frame -- the training ``projected_gravity``."""
    w, x, y, z = quat
    qv = np.array([-x, -y, -z], dtype=np.float64)
    p = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    uv = np.cross(qv, p)
    uuv = np.cross(qv, uv)
    return p + 2.0 * (w * uv + uuv)


class PathAwareController(Node):
    """Path-aware tracking controller: global path + depth + odom -> velocity command."""

    def __init__(self) -> None:
        super().__init__("rl_nav_controller_pathaware")

        # ---------------------------------------------------------------- parameters
        self.path_topic = self.declare_parameter("path_topic", "/global_path").value
        self.goal_topic = self.declare_parameter("goal_topic", "/goal_3d").value
        self.stop_topic = self.declare_parameter("stop_topic", "/mission/control").value
        self.status_topic = self.declare_parameter("status_topic", "/local_planner/status").value
        self.status_msgs_format = str(self.declare_parameter("status_msgs_format", "list").value).lower()
        self.report_failure = _as_bool(self.declare_parameter("report_failure", False).value)
        self.cmd_vel_topic = self.declare_parameter("cmd_vel_topic", "/cmd_vel").value
        self.start_navi_topic = self.declare_parameter("start_navi_topic", "/startNavi").value
        self.motion_enable_topic = self.declare_parameter("motion_enable_topic", "/motion_enabled").value
        self.odom_topic = self.declare_parameter("odom_topic", "/lio/robo/odom").value
        self.depth_topic = self.declare_parameter("depth_topic", "/camera/depth/image_rect_raw").value
        self.map_frame = str(self.declare_parameter("map_frame", "world").value).strip()
        odom_frame_param = str(self.declare_parameter("odom_frame", "").value).strip()
        self._odom_frame_locked = bool(odom_frame_param)
        self.odom_frame = odom_frame_param or self.map_frame or "world"
        # Super-LIO publishes the base twist in the ODOM/WORLD frame (see `ESKF::Predict`:
        # "state_robot.v and state_robot.w ... both in the ODOM frame"), for `/lio/robo/odom` and
        # `/loc/robo/odom` alike. The policy was trained on base-frame velocities, so rotate.
        self.odom_twist_frame = str(self.declare_parameter("odom_twist_frame", "world").value).lower()

        self.policy_onnx = self.declare_parameter("policy_onnx", "").value
        self.depth_encoder_onnx = self.declare_parameter("depth_encoder_onnx", "").value
        self.use_cuda = _as_bool(self.declare_parameter("use_cuda", True).value)

        self.control_frequency = float(self.declare_parameter("control_frequency", 5.0).value)
        self.min_depth = float(self.declare_parameter("min_depth", 0.25).value)
        self.max_depth = float(self.declare_parameter("max_depth", 10.0).value)
        self.invalid_depth_value = float(self.declare_parameter("invalid_depth_value", 0.0).value)

        # Height contract. Training observes the path at `terrain + 0.5 m` and the goal at
        # `terrain + U(0.2, 0.8)`. The global planner already lifts `/global_path` by its own
        # `path_z_offset` (0.5 m in go2w_nav_ros2_ws/src/global_planner/config/global_planner.yaml),
        # so only the *remaining* difference may be added here -- adding 0.5 again put the whole
        # path 1 m above the base and turned every observed path vector upwards.
        self.path_z_offset = float(self.declare_parameter("path_z_offset", 0.5).value)
        self.goal_z_offset = float(self.declare_parameter("goal_z_offset", 0.5).value)
        self.planner_path_z_offset = float(
            self.declare_parameter("planner_path_z_offset", 0.5).value
        )
        self._extra_path_z = self.path_z_offset - self.planner_path_z_offset
        self._extra_goal_z = self.goal_z_offset - self.planner_path_z_offset
        self.local_horizon_m = float(self.declare_parameter("local_horizon_m", LOCAL_HORIZON_M).value)

        self.camera_timeout = float(self.declare_parameter("camera_timeout", 0.5).value)
        self.odom_timeout = float(self.declare_parameter("odom_timeout", 0.5).value)
        self.blocked_timeout = float(self.declare_parameter("blocked_timeout", 4.0).value)
        self.blocked_min_progress = float(self.declare_parameter("blocked_min_progress", 0.1).value)
        self.blocked_speed = float(self.declare_parameter("blocked_speed", 0.1).value)

        # Arrival -- the same rule as `~/sru-local` main in global-path mode:
        #   path_tracker.check_arrived(robot_xy, arrive_threshold=segment_arrive_threshold)
        # i.e. the 2D distance from the path's **terminal point** alone, no speed gate and no
        # dwell. Their launch files and start_*.sh run it at 0.45 m; the code fallback there is
        # 0.20 m. The first tick inside the threshold brakes, reports goal_reached and goes idle.
        self.segment_arrive_threshold = float(
            self.declare_parameter("segment_arrive_threshold", 0.45).value
        )

        self.alpha_vx = float(self.declare_parameter("action_alpha_vx", 0.1).value)
        self.alpha_vy = float(self.declare_parameter("action_alpha_vy", 0.5).value)
        self.alpha_wz = float(self.declare_parameter("action_alpha_wz", 0.5).value)
        # Forward-only action parameterization of the 2026-12-21+ policy: the training action maps
        # `vx = 1.5 * max(tanh(a_vx), 0)`. The default 0.0 clamps reverse commands to zero both
        # before and after the low-pass filter (and on the filter state); a negative value (e.g.
        # -1.5) restores a reverse-capable command envelope for old checkpoints / A-B tests.
        self.min_forward_velocity = float(
            self.declare_parameter("min_forward_velocity", 0.0).value
        )
        # Forward speed cap (m/s, <=0 disables). The policy was trained with a 1.5 m/s vx range
        # but on the real Go2W that cruises at ~1.0-1.3 m/s, which leaves too little time for the
        # front-only depth to react before/while detouring. 0.8 m/s matches the proven old deploy
        # operating point (3 m straight A/B runs averaged 0.73-0.78 m/s at a 1.5 m/s ceiling) and
        # the rl_sar low-level's manual 0.8 m/s stair-climbing pace. Clamped before and after the
        # low-pass filter and on the filter state, like min_forward_velocity.
        self.max_forward_speed = float(
            self.declare_parameter("max_forward_speed", 0.8).value
        )

        # Output deadband, active only within `cmd_deadband_radius` of the goal. Near the goal the
        # policy keeps emitting a few cm/s (it was trained with the episode ending there, never
        # with "hold station"), and the chassis turns that into a visible forward/back rock. Any
        # axis below `cmd_deadband_*` is published as 0 until it exceeds `cmd_deadband_exit` times
        # the threshold again (hysteresis), and the low-pass state is zeroed with it so resuming
        # starts from rest. 0 disables the axis.
        self.cmd_deadband_v = max(0.0, float(self.declare_parameter("cmd_deadband_v", 0.08).value))
        self.cmd_deadband_w = max(0.0, float(self.declare_parameter("cmd_deadband_w", 0.08).value))
        self.cmd_deadband_exit = max(1.0, float(self.declare_parameter("cmd_deadband_exit", 2.0).value))
        # Only inside this radius around the goal, so normal path following is untouched.
        # <= 0 applies the deadband everywhere. Keep it <= `segment_arrive_threshold`: a wider
        # radius lets the deadband park the robot outside the arrival threshold (measured: it
        # stopped at 0.62 m with the policy asking +-0.2 m/s, all of it below the exit gate).
        self.cmd_deadband_radius = float(self.declare_parameter("cmd_deadband_radius", 0.45).value)
        # Pre-low-pass policy command, for `tools/record_session.py` (empty string = don't publish).
        self.policy_cmd_topic = str(
            self.declare_parameter("policy_cmd_topic", "/path_aware/policy_cmd").value
        ).strip()
        # Optional per-tick policy trace for offline reproduction (see sru_ws/replay_pathaware.py).
        # Empty string disables publishing. Payload is a fixed-length Float64MultiArray (float64 keeps
        # epoch timestamps exact and raw actions bit-exact):
        #   7 header + raw_action 3 + cmd_pre_lowpass 3 + published_cmd 3 + h_in 512 + c_in 512 + obs 2596
        # header = [wall_sec, segment_id, s_track, distance_to_path, dist_goal,
        #           depth_stamp_sec, trace_step]
        self.trace_topic = str(
            self.declare_parameter("trace_topic", "/path_aware/trace").value
        ).strip()
        # Optional low-res (64x40) processed depth stream for recording/trace diagnostics:
        # Float64MultiArray [depth_stamp_sec, 2560 float32-cast-to-float64 depth values].
        self.depth64_topic = str(
            self.declare_parameter("depth64_topic", "/path_aware/depth64").value
        ).strip()

        self.auto_unlock_bridge = _as_bool(self.declare_parameter("auto_unlock_bridge", True).value)
        self.debug_log = _as_bool(self.declare_parameter("debug_log", False).value)

        # ---------------------------------------------------------------- models
        policy_path = self._resolve_model(self.policy_onnx, "policy.onnx")
        encoder_path = self._resolve_model(self.depth_encoder_onnx, "vae_encoder.onnx")
        self._policy_name = os.path.basename(policy_path)
        self._encoder_name = os.path.basename(encoder_path)

        self.policy_session, policy_inputs = self._load_session(policy_path)
        self.depth_session, depth_inputs = self._load_session(encoder_path)

        self._obs_name = "obs"
        self._h_name = "h_in"
        self._c_name = "c_in"
        for name in (self._obs_name, self._h_name, self._c_name):
            if name not in policy_inputs:
                raise RuntimeError(f"policy.onnx has no '{name}' input (got {list(policy_inputs)})")
        self._h = np.zeros(policy_inputs[self._h_name], dtype=np.float32)
        self._c = np.zeros(policy_inputs[self._c_name], dtype=np.float32)
        self._depth_input = next(iter(depth_inputs))

        # ---------------------------------------------------------------- state
        self.state = NavState.IDLE
        self.error_msg = ""
        self.last_state_change_time = time.monotonic()
        self.goal_reached_latched = False
        self.user_pause_latched = False
        # Same convention as ~/sru-local: the motion gate is closed until an explicit
        # /motion_enabled=True arrives (the chassis bridge publishes it on the A/B buttons).
        # While it is closed the robot cannot move, so "no progress" is not a blockage.
        self.chassis_motion_enabled = False
        self._last_motion_enable_true_time = -1.0e9

        self.robot_pos_w = None
        self.robot_quat_w = None
        self.robot_lin_vel = np.zeros(3, dtype=np.float64)
        self.robot_ang_vel = np.zeros(3, dtype=np.float64)
        self.odom_time = None
        self.odom_ready = False
        if self.odom_twist_frame not in ("body", "world"):
            self.get_logger().warn(
                f"[PathAware] unknown odom_twist_frame '{self.odom_twist_frame}'; assuming 'world'"
            )
            self.odom_twist_frame = "world"
        self.odom_twist_is_body = self.odom_twist_frame == "body"

        self.depth_image = None
        self.last_depth_time = None
        self.last_depth_stamp = None
        self.trace_step = 0
        self.last_control_time = 0.0

        self.raw_path_w = None  # planner points in world, terrain-surface z
        self.segment_goal_w = None
        self.goal_override_w = None
        self.segment_id = 0

        self.blocked_ref_time = time.monotonic()
        self.blocked_ref_progress = 0.0
        self.last_action = np.zeros(3, dtype=np.float64)
        self.prev_cmd = np.zeros(3, dtype=np.float64)
        self._deadband_on = np.zeros(3, dtype=bool)
        self._start_navi_sent = False
        self._tf_buffer = None
        self._tf_listener = None

        self.path_builder = PathObsBuilder(
            z_offset=self._extra_path_z,
            horizon_m=self.local_horizon_m,
            distances_m=LOCAL_DISTANCES_M,
        )

        # ---------------------------------------------------------------- ROS I/O
        self.bridge = CvBridge()
        self.cmd_vel_pub = self.create_publisher(Twist, self.cmd_vel_topic, 10)
        self.policy_cmd_pub = (
            self.create_publisher(Twist, self.policy_cmd_topic, 10) if self.policy_cmd_topic else None
        )
        self.trace_pub = (
            self.create_publisher(Float64MultiArray, self.trace_topic, 10) if self.trace_topic else None
        )
        self.depth64_pub = (
            self.create_publisher(Float64MultiArray, self.depth64_topic, 10) if self.depth64_topic else None
        )
        self.status_pub = self.create_publisher(String, self.status_topic, 10)
        self.start_navi_pub = self.create_publisher(Bool, self.start_navi_topic, 10)

        self.create_subscription(Path, self.path_topic, self.global_path_callback, 10)
        self.create_subscription(PoseStamped, self.goal_topic, self.goal_callback, 10)
        self.create_subscription(Odometry, self.odom_topic, self.odom_callback, 10)
        self.create_subscription(Image, self.depth_topic, self.depth_callback, qos_profile_sensor_data)
        self.create_subscription(String, self.stop_topic, self.mission_control_callback, 10)
        self.create_subscription(
            Bool, self.motion_enable_topic, self.motion_enable_callback, _motion_enable_qos()
        )

        self._last_status_time = 0.0
        if HAS_TF2:
            # The global planner publishes /global_path in `map`, while /odom lives in `world`/
            # `odom`; the path and goal must be expressed in the odom frame before they enter
            # the observations. TransformListener spins its own node in a thread.
            self._tf_buffer = tf2_ros.Buffer()
            self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)
        self.create_timer(0.1, self.health_timer)  # 10 Hz watchdog + braking + 1 Hz status

        self.get_logger().info(
            f"[PathAware] ready: policy={self._policy_name}, encoder={self._encoder_name}, "
            f"{self.control_frequency:.1f} Hz, obs={OBS_DIM}"
        )

    # ------------------------------------------------------------------ model helpers
    def _resolve_model(self, explicit: str, filename: str) -> str:
        """Find the ONNX file: explicit param, ../models, then deployment_policies / share."""
        here = os.path.dirname(os.path.abspath(__file__))
        candidates = []
        if explicit:
            candidates.append(explicit)
        candidates += [
            os.path.normpath(os.path.join(here, "..", "models", filename)),
            os.path.join(here, "deployment_policies", filename),
            os.path.join(os.path.dirname(here), "deployment_policies", filename),
        ]
        try:
            from ament_index_python.packages import get_package_share_directory

            candidates.append(
                os.path.join(get_package_share_directory("rl_nav_controller"), "deployment_policies", filename)
            )
        except Exception:
            pass
        for path in candidates:
            if os.path.isfile(path):
                return path
        raise RuntimeError(f"{filename} not found; looked in: {candidates}")

    def _load_session(self, path: str):
        available = ort.get_available_providers()
        providers = ["CPUExecutionProvider"]
        if self.use_cuda and "CUDAExecutionProvider" in available:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        session = ort.InferenceSession(path, providers=providers)
        shapes = {spec.name: _concrete_shape(spec) for spec in session.get_inputs()}
        warmup = {name: np.zeros(shape, dtype=np.float32) for name, shape in shapes.items()}
        session.run(None, warmup)  # fail fast on a broken graph
        self.get_logger().info(f"[PathAware] loaded {os.path.basename(path)} ({providers[0]})")
        return session, shapes

    # ------------------------------------------------------------------ topic callbacks
    def odom_callback(self, msg: Odometry) -> None:
        self.robot_pos_w = np.array(
            [msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z], dtype=np.float64
        )
        self.robot_quat_w = np.array(
            [
                msg.pose.pose.orientation.w,
                msg.pose.pose.orientation.x,
                msg.pose.pose.orientation.y,
                msg.pose.pose.orientation.z,
            ],
            dtype=np.float64,
        )
        lin = np.array(
            [msg.twist.twist.linear.x, msg.twist.twist.linear.y, msg.twist.twist.linear.z], dtype=np.float64
        )
        ang = np.array(
            [msg.twist.twist.angular.x, msg.twist.twist.angular.y, msg.twist.twist.angular.z], dtype=np.float64
        )
        if not self.odom_twist_is_body:
            q_inv = _quat_conj(self.robot_quat_w)
            lin = _rotate(lin, q_inv)
            ang = _rotate(ang, q_inv)
        self.robot_lin_vel = lin
        self.robot_ang_vel = ang
        self.odom_time = time.monotonic()
        self.odom_ready = True

        frame = msg.header.frame_id.strip()
        if frame and not self._odom_frame_locked and frame != self.odom_frame:
            self.odom_frame = frame
            self.get_logger().info(f"[PathAware] odom frame: {frame}")

        if not self._start_navi_sent and self.auto_unlock_bridge:
            self.start_navi_pub.publish(Bool(data=True))
            self._start_navi_sent = True
            self.get_logger().info(f"[PathAware] first odom received: {self.start_navi_topic}=True")

        if self.state == NavState.ERROR and self.error_msg == "odom_lost" and self.path_builder.has_path:
            self.set_state(NavState.RUNNING, reason="odometry recovered")

    def goal_callback(self, msg: PoseStamped) -> None:
        """Optional goal override; the path endpoint is the default segment goal.

        The goal is transformed into the odom frame, so `/goal_3d` may arrive in `map`.
        """
        raw = np.array(
            [[msg.pose.position.x, msg.pose.position.y, msg.pose.position.z]], dtype=np.float64
        )
        try:
            point = self._transform_points_to_odom(raw, msg.header.frame_id.strip())[0]
        except RuntimeError as exc:
            self.get_logger().error(f"[PathAware] {self.goal_topic} rejected: {exc}")
            return
        self.goal_override_w = point + np.array([0.0, 0.0, self.goal_z_offset], dtype=np.float64)
        if not self.path_builder.has_path:
            self.get_logger().warn(
                f"[PathAware] {self.goal_topic} received but no global path is latched; "
                "path-aware tracking needs /global_path"
            )

    def global_path_callback(self, msg: Path) -> None:
        if not msg.poses:
            self.brake()
            self.path_builder.clear()
            self.raw_path_w = None
            self.segment_goal_w = None
            self.set_state(NavState.STOPPED, reason="empty path (task cancelled)")
            return

        if self.state == NavState.ERROR and self.error_msg == "camera_lost" and self.report_failure:
            self.get_logger().error("[PathAware] path rejected: camera is lost")
            return

        try:
            points = self._path_points_in_odom(msg)
        except Exception as exc:  # keep the old path on a bad message
            self.get_logger().error(f"[PathAware] path rejected: {exc}")
            return
        if points is None or len(points) < 2:
            self.get_logger().error("[PathAware] path rejected: need at least 2 distinct points")
            return

        # The endpoint already carries the planner's own lift; take it back before applying the
        # goal height the training distribution expects.
        new_goal = np.array(
            [points[-1, 0], points[-1, 1], points[-1, 2] + self._extra_goal_z], dtype=np.float64
        )
        is_new_segment = (
            not self.path_builder.has_path
            or self.segment_goal_w is None
            or float(np.linalg.norm((new_goal - self.segment_goal_w)[:2])) > 0.5
        )

        pose = (self.robot_pos_w, self.robot_quat_w) if self.odom_ready else None
        try:
            self.path_builder.set_path(points, pose=pose)
        except ValueError as exc:
            self.get_logger().error(f"[PathAware] path rejected: {exc}")
            return

        self.raw_path_w = points
        self.segment_goal_w = new_goal
        self.goal_override_w = None
        if is_new_segment:
            self.segment_id += 1
            self._reset_segment_state()
            self.get_logger().info(
                f"[PathAware] new segment #{self.segment_id}: {len(points)} points, "
                f"{self.path_builder.geometry.length:.1f} m, goal=({new_goal[0]:.2f},{new_goal[1]:.2f})"
            )
        else:
            self._reset_progress_watchdogs()
            self.get_logger().info(
                f"[PathAware] path replanned within the segment ({len(points)} points); hidden state kept"
            )

        if self.state == NavState.STOPPED:
            # STOPPED means an explicit /mission/control pause or a cancelled (empty) path, exactly
            # as in ~/sru-local: keep the retained path and stay stopped until resume / A.
            self.brake()
            self.get_logger().info(
                f"[PathAware] path updated while STOPPED ({len(points)} points); retained in "
                "memory, robot stays stopped until an explicit resume"
            )
        else:
            self.set_state(NavState.RUNNING, reason="global path received")
            if not self.chassis_motion_enabled or self.user_pause_latched:
                # B emergency stop: the mission is still in progress (RUNNING) but the chassis
                # must not be driven. A will resume from the current projection.
                self.brake()
                self.get_logger().info(
                    "[PathAware] path received while the motion gate is closed: state RUNNING, "
                    "robot braked until A"
                )

    def mission_control_callback(self, msg: String) -> None:
        raw = msg.data.strip()
        cmd = raw.lower()
        if raw.startswith("{") and raw.endswith("}"):
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    cmd = str(
                        parsed.get("command") or parsed.get("action") or parsed.get("cmd") or raw
                    ).strip().lower()
            except Exception:
                pass

        if cmd in ("pause", "stop"):
            self.user_pause_latched = True
            self.brake()
            self.set_state(NavState.STOPPED, reason=f"/mission/control '{cmd}'")
        elif cmd in ("resume", "continue"):
            self.user_pause_latched = False
            if self.state == NavState.ERROR:
                self.get_logger().error("[PathAware] cannot resume from error; recover the sensor first")
            elif self.state in (NavState.STOPPED, NavState.IDLE, NavState.FAILED):
                if self.path_builder.has_path:
                    self._realign_tracker()
                    self._reset_progress_watchdogs()
                    self.set_state(NavState.RUNNING, reason=f"/mission/control '{cmd}' (resumed)")
                else:
                    self.set_state(NavState.IDLE, reason="resume with no latched path")
            else:
                self.get_logger().info(
                    f"[PathAware] /mission/control '{cmd}': already {self.state.value}, pause latch cleared"
                )
        else:
            self.get_logger().warn(f"[PathAware] unknown mission command '{msg.data}'")

    def motion_enable_callback(self, msg: Bool) -> None:
        """Chassis motion gate (A/B on the remote), same semantics as ``~/sru-local``.

        * B (``False``) is an **emergency stop of the chassis, not a task abort**: brake, keep the
          path, keep the state (RUNNING while a mission is in progress), and keep the stall window
          fresh so the stop can never be reported as blocked. A new path arriving while the gate is
          closed is retained and the state stays RUNNING (braked until A).
        * A (``True``) clears the pause latch and, if a path is latched, resumes tracking from the
          robot's *current* projection -- including from STOPPED, which is what the old node does.
          The previous implementation only restarted when the state was already RUNNING, so a path
          received while the gate was closed left the node STOPPED forever.
        """
        enabled = bool(msg.data)
        now = time.monotonic()
        duplicate_true = enabled and (now - self._last_motion_enable_true_time) < 0.4
        if enabled:
            self._last_motion_enable_true_time = now
        self.chassis_motion_enabled = enabled
        self.get_logger().info(
            f"[PathAware] {self.motion_enable_topic}={enabled} (state={self.state.value})"
        )

        if not enabled:
            self.user_pause_latched = True
            self.brake()
            self._reset_progress_watchdogs()
            self.get_logger().warn(
                "[PathAware] motion gate closed (B): braked, path retained, state stays "
                f"{self.state.value}; press A to resume"
            )
            return

        if self.state == NavState.STOPPED and duplicate_true:
            self.get_logger().info(
                "[PathAware] duplicate /motion_enabled=True while paused: ignored (only a fresh A resumes)"
            )
            return

        self.user_pause_latched = False
        if self.state == NavState.STOPPED:
            if self.path_builder.has_path:
                self._realign_tracker()
                self.goal_reached_latched = False
                self._reset_progress_watchdogs()
                self.set_state(NavState.RUNNING, reason="motion enabled: resumed retained path")
            else:
                self.set_state(NavState.IDLE, reason="motion enabled with no path")
        elif self.state == NavState.RUNNING and self.path_builder.has_path:
            self._realign_tracker()
            self._reset_progress_watchdogs()
            self.get_logger().info(
                "[PathAware] motion enabled (A): RUNNING, stall watchdog re-armed"
            )
        else:
            self.get_logger().info(
                f"[PathAware] motion enabled (A): pause latch cleared (state stays {self.state.value})"
            )

    def _realign_tracker(self) -> None:
        """Re-project `s_track` onto the latched route (after a pause / gate reopen)."""
        if not self.path_builder.has_path or not self.odom_ready:
            return
        self.path_builder.realign(self.robot_pos_w, self.robot_quat_w)
        self.blocked_ref_progress = self.path_builder.s_track

    def depth_callback(self, msg: Image) -> None:
        self.last_depth_time = time.monotonic()
        self.last_depth_stamp = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
        if self.state == NavState.ERROR and self.error_msg == "camera_lost" and self.path_builder.has_path:
            self.set_state(NavState.RUNNING, reason="camera depth recovered")

        if not self.odom_ready:
            self.get_logger().warn(
                "[PathAware] depth received before odometry; skipping", throttle_duration_sec=2.0
            )
            return

        try:
            self.depth_image = self._prepare_depth(msg)
        except Exception as exc:
            self.get_logger().error(f"[PathAware] depth conversion failed: {exc}")
            return
        now = time.monotonic()
        if now - self.last_control_time < 1.0 / self.control_frequency:
            return
        self.last_control_time = now
        try:
            self.control_step()
        except Exception as exc:  # never leave the last command latched on a policy/obs failure
            self.get_logger().error(f"[PathAware] control step failed: {exc}")
            self.brake()

    # ------------------------------------------------------------------ control loop
    def control_step(self) -> None:
        if self.state != NavState.RUNNING:
            self.brake()
            return
        if not self.chassis_motion_enabled:
            # Motion gate closed (B / not yet enabled): never drive, and keep the stall window
            # fresh -- the chassis cannot move, so "no progress" is not a blockage.
            self.brake()
            self.blocked_ref_time = time.monotonic()
            if self.path_builder.has_path:
                self.blocked_ref_progress = self.path_builder.s_track
            return
        if not self.path_builder.has_path or self.depth_image is None:
            self.brake()
            return

        now = time.monotonic()
        if self.odom_time is None or now - self.odom_time > self.odom_timeout:
            self._fail_or_log("odom_lost", "odometry timeout")
            self.brake()
            return
        if self.last_depth_time is None or now - self.last_depth_time > self.camera_timeout:
            self._fail_or_log("camera_lost", "depth frame timeout")
            self.brake()
            return

        step = self.path_builder.step(self.robot_pos_w, self.robot_quat_w)
        goal_w = self._active_goal()
        speed = float(np.linalg.norm(self.robot_lin_vel[:2]))

        # Arrival: 2D distance to the terminal point alone, exactly sru-local's `check_arrived`.
        dist_goal = float(np.linalg.norm((self.robot_pos_w - goal_w)[:2]))
        if dist_goal <= self.segment_arrive_threshold:
            self._finish_segment(
                f"Terminal goal reached (< {self.segment_arrive_threshold:.2f}m)"
            )
            return

        if not self._check_watchdogs(now, step, speed):
            self.brake()
            return

        depth_embedding = self._depth_embedding(self.depth_image)
        proprio12 = np.concatenate(
            [self.robot_lin_vel, self.robot_ang_vel, projected_gravity(self.robot_quat_w), self.last_action]
        )
        obs = assemble_policy_obs(
            proprio12,
            step.target_path_local,
            depth_embedding,
        )

        actions = self.policy_session.run(
            None,
            {self._obs_name: obs[np.newaxis].astype(np.float32), self._h_name: self._h, self._c_name: self._c},
        )
        raw_action = np.asarray(actions[0], dtype=np.float64).reshape(3)
        h_in = np.asarray(self._h, dtype=np.float32).copy()
        c_in = np.asarray(self._c, dtype=np.float32).copy()
        self._h = np.asarray(actions[1], dtype=np.float32)
        self._c = np.asarray(actions[2], dtype=np.float32)
        self.last_action = raw_action

        cmd = np.tanh(raw_action) * ACTION_SCALE
        # Training action space (2026-12-21): vx is forward-only. Clamp here exactly like the
        # training PerceptiveNavigationSE2Action (nonnegative_vx / min_forward_velocity), then
        # also clamp the low-pass output and state below. The deployment speed cap
        # (`max_forward_speed`, default 0.8 m/s) is applied identically at both ends of the filter.
        cmd[0] = max(cmd[0], self.min_forward_velocity)
        if self.max_forward_speed > 0.0:
            cmd[0] = min(cmd[0], self.max_forward_speed)
        if self.policy_cmd_pub is not None:
            self.policy_cmd_pub.publish(_make_twist(cmd))
        alpha = np.array([self.alpha_vx, self.alpha_vy, self.alpha_wz], dtype=np.float64)
        self.prev_cmd = alpha * self.prev_cmd + (1.0 - alpha) * cmd
        self.prev_cmd[0] = max(self.prev_cmd[0], self.min_forward_velocity)
        if self.max_forward_speed > 0.0:
            self.prev_cmd[0] = min(self.prev_cmd[0], self.max_forward_speed)
        if self.cmd_deadband_radius <= 0.0 or dist_goal <= self.cmd_deadband_radius:
            self.prev_cmd = self._apply_deadband(self.prev_cmd)
        else:
            self._deadband_on[:] = False
        self._publish_cmd(self.prev_cmd)
        if self.trace_pub is not None and self.trace_pub.get_subscription_count() > 0:
            header = np.array(
                [
                    time.time(),
                    float(self.segment_id),
                    float(step.s_track),
                    float(step.distance_to_path),
                    float(dist_goal),
                    float(self.last_depth_stamp if self.last_depth_stamp is not None else 0.0),
                    float(self.trace_step),
                ],
                dtype=np.float64,
            )
            payload = np.concatenate(
                [
                    header,
                    raw_action.astype(np.float64),
                    cmd.astype(np.float64),
                    self.prev_cmd.astype(np.float64),
                    h_in.reshape(-1).astype(np.float64),
                    c_in.reshape(-1).astype(np.float64),
                    obs.astype(np.float32).reshape(-1).astype(np.float64),
                ]
            ).astype(np.float64)
            self.trace_pub.publish(Float64MultiArray(data=payload.tolist()))
            self.trace_step += 1
        if (
            self.depth64_pub is not None
            and self.depth64_pub.get_subscription_count() > 0
            and self.depth_image is not None
        ):
            depth_payload = np.concatenate(
                [
                    np.array(
                        [float(self.last_depth_stamp if self.last_depth_stamp is not None else 0.0)],
                        dtype=np.float64,
                    ),
                    np.asarray(self.depth_image, dtype=np.float32).reshape(-1).astype(np.float64),
                ]
            )
            self.depth64_pub.publish(Float64MultiArray(data=depth_payload.tolist()))
        if self.debug_log:
            self.get_logger().info(
                f"[PathAware] cmd vx={self.prev_cmd[0]:+.2f} vy={self.prev_cmd[1]:+.2f} "
                f"wz={self.prev_cmd[2]:+.2f} | odom_speed={speed:.2f} m/s "
                f"s_track={step.s_track:.2f} d_path={step.distance_to_path:.2f}",
                throttle_duration_sec=1.0,
            )

    def _check_watchdogs(self, now: float, step, speed: float) -> bool:
        """The stall detector from ``~/sru-local`` -- the only motion watchdog this node has.

        ``BlockedDetector.update``: the window is cleared when progress along the path reaches
        ``blocked_min_progress`` **or** the robot is still moving at ``blocked_speed``; only a
        genuine standstill accumulates. With ``report_failure=false`` a verdict is a log, not a
        stop (the old node kept commanding so the policy could still steer out of a slow patch);
        with ``report_failure=true`` it brakes and reports ``failed``.
        """
        if (
            abs(step.s_track - self.blocked_ref_progress) > self.blocked_min_progress
            or speed >= self.blocked_speed
        ):
            self.blocked_ref_progress = step.s_track
            self.blocked_ref_time = now
        elif now - self.blocked_ref_time > self.blocked_timeout:
            if not self._fail_or_log("blocked", "no progress along the path"):
                return False
        return True

    # ------------------------------------------------------------------ segment lifecycle
    def _reset_segment_state(self) -> None:
        """A new segment is a new training episode: zero memory, last action and filter state."""
        self._h = np.zeros_like(self._h)
        self._c = np.zeros_like(self._c)
        self.last_action = np.zeros(3, dtype=np.float64)
        self.prev_cmd = np.zeros(3, dtype=np.float64)
        self._deadband_on[:] = False
        self._reset_progress_watchdogs()

    def _reset_progress_watchdogs(self) -> None:
        self.blocked_ref_time = time.monotonic()
        self.blocked_ref_progress = self.path_builder.s_track if self.path_builder.has_path else 0.0

    def _finish_segment(self, reason: str) -> None:
        """Terminal goal: brake, drop the episode, report goal_reached, then idle.

        Mirrors ``rl_nav_controller._finish_terminal_goal`` in ``~/sru-local`` main: GOAL_REACHED is
        published as its own status event and the node goes idle immediately after it.
        """
        self.brake()
        self._h = np.zeros_like(self._h)
        self._c = np.zeros_like(self._c)
        self.last_action = np.zeros(3, dtype=np.float64)
        self.path_builder.clear()
        self.raw_path_w = None
        self.segment_goal_w = None
        self.goal_override_w = None
        self.set_state(NavState.GOAL_REACHED, reason=reason)
        self.get_logger().info(f"[PathAware] {reason}: braked, state -> goal_reached")
        self.set_state(NavState.IDLE, reason="goal reached reported")

    def _active_goal(self) -> np.ndarray:
        if self.goal_override_w is not None:
            return self.goal_override_w
        return self.segment_goal_w

    # ------------------------------------------------------------------ state and status
    def set_state(self, new_state: NavState, reason: str = "", error_msg: str = "") -> None:
        if self.state == NavState.STOPPED and new_state == NavState.FAILED:
            self.get_logger().warn("[PathAware] refused stopped -> failed; resume explicitly")
            return
        if new_state == NavState.FAILED and not self.chassis_motion_enabled:
            self.get_logger().warn("[PathAware] ignored failed while the motion gate is closed")
            return
        if self.state != new_state or (new_state == NavState.ERROR and error_msg != self.error_msg):
            old = self.state
            self.state = new_state
            self.last_state_change_time = time.monotonic()
            self.error_msg = error_msg if new_state == NavState.ERROR else ""
            self.goal_reached_latched = new_state == NavState.GOAL_REACHED
            self.get_logger().info(
                f"[PathAware] {old.value} -> {new_state.value}" + (f" ({reason})" if reason else "")
            )
            self.publish_status()

    def _fail_or_log(self, error_msg: str, reason: str) -> bool:
        """Report a watchdog verdict. Returns True when the tick may keep driving."""
        if self.report_failure:
            new_state = NavState.ERROR if error_msg in ("camera_lost", "odom_lost") else NavState.FAILED
            self.set_state(new_state, reason=reason, error_msg=error_msg)
            self.get_logger().warn(f"[PathAware] watchdog ({error_msg}): {reason}")
            return False
        self.get_logger().warn(
            f"[PathAware] watchdog ({error_msg}): {reason}; report_failure=false -> continuing",
            throttle_duration_sec=3.0,
        )
        return True

    def format_status_json(self) -> str:
        state_value = self.state.value
        is_error = self.state == NavState.ERROR and bool(self.error_msg)
        if not self.report_failure and self.state in (NavState.ERROR, NavState.FAILED):
            state_value = NavState.RUNNING.value if self.path_builder.has_path else NavState.IDLE.value
            is_error = False
        if self.status_msgs_format in ("string_brackets", "string_array"):
            msgs = json.dumps([self.error_msg]) if is_error else "[]"
        elif self.status_msgs_format in ("empty_string", "string_empty", "empty"):
            msgs = self.error_msg if is_error else ""
        elif self.status_msgs_format == "brackets_all":
            msgs = f"[{self.error_msg}]" if is_error else "[]"
        else:
            msgs = [self.error_msg] if is_error else []
        return json.dumps({"state": state_value, "msgs": msgs}, separators=(",", ":"))

    def publish_status(self) -> None:
        self.status_pub.publish(String(data=self.format_status_json()))

    # ------------------------------------------------------------------ timers and helpers
    def health_timer(self) -> None:
        now = time.monotonic()
        if self.state == NavState.RUNNING:
            # A stale camera/odom stops the 5 Hz loop, which would otherwise leave the last
            # command latched. Brake here regardless of `report_failure`.
            depth_stale = self.last_depth_time is None or now - self.last_depth_time > self.camera_timeout
            odom_stale = self.odom_time is None or now - self.odom_time > self.odom_timeout
            if depth_stale or odom_stale:
                self.brake()
            if depth_stale:
                elapsed = (now - self.last_depth_time) if self.last_depth_time is not None else -1.0
                self.get_logger().warning(
                    f"[PathAware] no depth frames on '{self.depth_topic}' "
                    f"(last frame {elapsed:.1f}s ago); check depth_topic and the camera driver",
                    throttle_duration_sec=2.0,
                )
            if odom_stale:
                elapsed = (now - self.odom_time) if self.odom_time is not None else -1.0
                self.get_logger().warning(
                    f"[PathAware] no odometry on '{self.odom_topic}' "
                    f"(last message {elapsed:.1f}s ago)",
                    throttle_duration_sec=2.0,
                )
            if not self.chassis_motion_enabled:
                # Gate closed: the chassis cannot move, so keep the stall window fresh (B is an
                # emergency stop, not a blockage) and make sure no command is latched.
                self.brake()
                self.blocked_ref_time = now
                if self.path_builder.has_path:
                    self.blocked_ref_progress = self.path_builder.s_track

        if self.state != NavState.RUNNING and self.path_builder.has_path:
            # Keep the robot still while paused / failed / errored, and refresh the stall window
            # so an operator pause can never turn into a blocked verdict.
            self.brake()
            self.blocked_ref_time = now
            self.blocked_ref_progress = self.path_builder.s_track

        if now - self._last_status_time >= 1.0:
            self._last_status_time = now
            if self.state != NavState.GOAL_REACHED:
                self.publish_status()

    def _path_points_in_odom(self, msg: Path) -> np.ndarray:
        raw = np.array(
            [[p.pose.position.x, p.pose.position.y, p.pose.position.z] for p in msg.poses],
            dtype=np.float64,
        )
        return self._transform_points_to_odom(raw, msg.header.frame_id.strip())

    def _transform_points_to_odom(self, points: np.ndarray, source_frame: str) -> np.ndarray:
        """Express world points in the odom frame the robot pose lives in.

        The global planner plans in `map`; `/odom` is in `world` (Super-LIO). Treating the two
        as interchangeable makes `distance_to_path` wrong by the map<->world offset (it showed
        up as a ~3 m off-path verdict right after latching a path).
        """
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if not source_frame or source_frame == self.odom_frame:
            return pts
        if not HAS_TF2 or self._tf_buffer is None:
            raise RuntimeError(
                f"cannot transform '{source_frame}' -> '{self.odom_frame}': tf2 unavailable"
            )

        deadline = time.monotonic() + 0.5
        last_error = None
        transform = None
        while time.monotonic() < deadline:
            try:
                transform = self._tf_buffer.lookup_transform(
                    self.odom_frame, source_frame, Time()
                )
                break
            except Exception as exc:  # tf2 raises several exception types
                last_error = exc
                time.sleep(0.02)
        if transform is None:
            raise RuntimeError(
                f"TF '{self.odom_frame}' <- '{source_frame}' unavailable: {last_error}"
            )

        translation = transform.transform.translation
        rotation = transform.transform.rotation
        shift = np.array([translation.x, translation.y, translation.z], dtype=np.float64)
        quat = np.array([rotation.w, rotation.x, rotation.y, rotation.z], dtype=np.float64)
        self.get_logger().info(f"[PathAware] '{source_frame}' -> '{self.odom_frame}' via TF")
        return _rotate(pts, quat) + shift

    def _prepare_depth(self, msg: Image) -> np.ndarray:
        """Depth image -> metres, clipped like the simulation -> 1x1x40x64 float32."""
        array = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
        encoding = getattr(msg, "encoding", "")
        if encoding in ("16UC1", "mono16"):
            array = array.astype(np.float32) / 1000.0
        else:
            array = array.astype(np.float32)

        finite = np.isfinite(array)
        far = ~finite | (array > self.max_depth)
        near = finite & (array < self.min_depth)
        array[far] = self.invalid_depth_value
        array[near] = self.invalid_depth_value
        resized = cv2.resize(array, (64, 40), interpolation=cv2.INTER_LINEAR)
        return resized[np.newaxis, np.newaxis, :, :].astype(np.float32)

    def _depth_embedding(self, depth: np.ndarray) -> np.ndarray:
        features = self.depth_session.run(None, {self._depth_input: depth})[0]
        return np.asarray(features, dtype=np.float64).reshape(-1)

    def _apply_deadband(self, cmd: np.ndarray) -> np.ndarray:
        """Zero any axis whose command is inside the deadband, with hysteresis.

        ``cmd_deadband_exit`` (>=1) is how far above the threshold an axis has to go before it is
        allowed through again, so a command hovering on the boundary cannot chatter. The caller
        stores the result in ``prev_cmd``, which also resets the low-pass state for a held axis.
        """
        limits = np.array(
            [self.cmd_deadband_v, self.cmd_deadband_v, self.cmd_deadband_w], dtype=np.float64
        )
        out = np.asarray(cmd, dtype=np.float64).copy()
        for i in range(3):
            limit = limits[i]
            if limit <= 0.0:
                self._deadband_on[i] = False
                continue
            if self._deadband_on[i]:
                if abs(out[i]) > limit * self.cmd_deadband_exit:
                    self._deadband_on[i] = False
            elif abs(out[i]) < limit:
                self._deadband_on[i] = True
            if self._deadband_on[i]:
                out[i] = 0.0
        return out

    def _publish_cmd(self, cmd: np.ndarray) -> None:
        self.cmd_vel_pub.publish(_make_twist(cmd))

    def brake(self) -> None:
        self.prev_cmd = np.zeros(3, dtype=np.float64)
        self._publish_cmd(self.prev_cmd)

    def destroy_node(self) -> bool:
        self.brake()
        if self.auto_unlock_bridge:
            self.start_navi_pub.publish(Bool(data=False))
        return super().destroy_node()


def _quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def _make_twist(cmd: np.ndarray) -> Twist:
    twist = Twist()
    twist.linear.x = float(cmd[0])
    twist.linear.y = float(cmd[1])
    twist.angular.z = float(cmd[2])
    return twist


def _rotate(points: np.ndarray, quat: np.ndarray) -> np.ndarray:
    w, x, y, z = quat
    qvec = np.array([x, y, z], dtype=np.float64)
    uv = np.cross(qvec, points)
    uuv = np.cross(qvec, uv)
    return points + 2.0 * (w * uv + uuv)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = PathAwareController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        try:
            rclpy.try_shutdown()
        except AttributeError:  # very old rclpy
            rclpy.shutdown()


if __name__ == "__main__":
    main()
