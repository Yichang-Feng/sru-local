#!/usr/bin/env python3
"""Navigation diagnostics recorder -- parameters only, raw depth bytes, no image processing.

Same job as ``~/sru-robot-deployment/go2w_nav_ros2_ws/door_diagnostic_logger.py`` (same session
layout, same kind of per-tick columns, same topics), with one deliberate difference: the robot
does **no** image work. Depth frames are written to disk as the ROS message payload
(``msg.data``, i.e. 16-bit millimetres for RealSense) with their width/height/encoding/step in a
side index, and nothing is decoded, resized, colormapped or percentile'd here. That keeps CPU
near zero; all preprocessing (64x40, min/max clipping, depth stats) is done offline with the
exact deployment parameters recorded in ``session_meta.json``.

Output (under ``--dir``, default ``~/nav_logs``)::

    session_YYYYmmdd_HHMMSS_<tag>/
        trajectory.csv      one row per tick at --rate (default 5 Hz)
        paths/path_XXX.json raw /global_path points + world<-frame TF at receipt
        depth_raw/depth_XXXXXX.raw   raw Image.data (no processing)
        depth_raw/index.csv stamp/size/encoding/step of every saved frame
        trace/trace.bin     per-policy-tick Float64MultiArray payloads from /path_aware/trace
        trace/trace_layout.json field layout of trace.bin (for replay_pathaware.py)
        trace/depth64.bin   轻量逐拍 64x40 处理后深度（Float64MultiArray [depth_stamp, 2560]）
        camera_info.json    first CameraInfo of the depth stream
        controller_params.yaml  ros2 param dump of the controller (best effort)
        session_meta.json   args, topics, policy_meta, TF snapshot, counts, start/end
        ../latest -> this session

Depth is throttled (``--depth-hz``, default 1.0) and capped (``--depth-budget-gb``, default 2.0);
a 848x480 16UC1 frame is ~814 KB, so 1 Hz is ~0.8 MB/s and 2 GB is about 40 minutes.

``raw_cmd_*`` in trajectory.csv is the pre-low-pass policy command from
``/path_aware/policy_cmd`` (published by the path-aware node); pass ``--raw-cmd-topic ""`` to
skip it. ``tools/analyze_cmd.py`` uses it to pick ``cmd_deadband_v`` / ``cmd_deadband_w``.

Usage on the robot (after sourcing ROS)::

    python3 record_session.py stairs_down
    python3 record_session.py stop_test --scene S3_door --note "run2" --duration 300
    python3 record_session.py --no-depth                    # parameters only
    python3 record_session.py --depth-hz 2 --depth-budget-gb 4
"""

from __future__ import annotations

import argparse
import csv
import datetime
import getpass
import json
import math
import os
import subprocess
import time

import numpy as np
import rclpy
import tf2_ros
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry, Path
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, Imu
from std_msgs.msg import Bool, Float64MultiArray, String

SCHEMA_VERSION = "3.2"

# Per-tick policy trace published by rl_nav_controller_pathaware on `/path_aware/trace`
# (Float64MultiArray, fixed layout; see rl_nav_controller_pathaware.py and sru_ws/replay_pathaware.py):
#   7 header + raw_action 3 + cmd_pre_lowpass 3 + published_cmd 3 + h_in 512 + c_in 512 + obs 2596
TRACE_HEADER_FIELDS = [
    "wall_sec", "segment_id", "s_track", "distance_to_path", "dist_goal",
    "depth_stamp", "trace_step",
]
TRACE_FIELDS = [
    ("header", 7),
    ("raw_action", 3),
    ("cmd_pre_lowpass", 3),
    ("published_cmd", 3),
    ("h_in", 512),
    ("c_in", 512),
    ("obs", 2596),
]
TRACE_TOTAL_FLOATS = sum(n for _, n in TRACE_FIELDS)

CAMERA_DEFAULTS = {
    "realsense": {
        "depth_topic": "/camera/camera/depth/image_rect_raw",
        "info_topic": "/camera/camera/depth/camera_info",
    },
    "zed": {
        "depth_topic": "/zed/zed_node/depth/depth_registered",
        "info_topic": "/zed/zed_node/depth/camera_info",
    },
}

TRAJECTORY_COLUMNS = [
    "frame_idx", "timestamp_iso", "epoch_sec",
    # robot pose / attitude
    "robot_x", "robot_y", "robot_z", "robot_yaw_deg", "robot_roll_deg", "robot_pitch_deg",
    # odometry twist (as published; Super-LIO: odom/world frame)
    "odom_vx", "odom_vy", "odom_vz", "odom_wx", "odom_wy", "odom_wz", "speed_mps",
    # commands
    "cmd_vx", "cmd_vy", "cmd_wz",
    "raw_cmd_vx", "raw_cmd_vy", "raw_cmd_wz",
    # navigation state / gates
    "nav_state", "nav_state_msgs", "motion_enabled", "start_navi",
    # goal
    "goal_x", "goal_y", "goal_z", "goal_yaw_deg", "goal_dist", "goal_age_ms", "goal_source",
    # latched path
    "path_index", "path_points_count", "path_length", "path_dist_to_end",
    # imu (latest sample)
    "imu_ax", "imu_ay", "imu_az", "imu_gx", "imu_gy", "imu_gz", "imu_valid",
    # raw depth pointer (no processing: size/encoding/step tell the offline reader how to parse)
    "depth_file", "depth_stamp", "depth_age_ms",
    "depth_width", "depth_height", "depth_encoding", "depth_step",
]

DEPTH_INDEX_COLUMNS = [
    "index", "timestamp_iso", "epoch_sec", "stamp",
    "file", "width", "height", "encoding", "step", "bytes",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tag", nargs="?", default="", help="session tag, e.g. stairs_down_run1")
    parser.add_argument("--rate", "-r", type=float, default=5.0, help="trajectory rows per second (default 5)")
    parser.add_argument("--dir", "-d", default="~/nav_logs", help="storage root (default ~/nav_logs)")
    parser.add_argument("--scene", default="", help="scene id, e.g. S3_door")
    parser.add_argument("--note", default="", help="free-form note")
    parser.add_argument("--operator", default="", help="operator name (default: login user)")
    parser.add_argument("--duration", type=float, default=0.0, help="stop after N seconds (0 = forever)")
    parser.add_argument("--camera", choices=["auto", "realsense", "zed"], default="realsense")
    parser.add_argument("--depth-topic", default="", help="override the depth topic")
    parser.add_argument("--camera-info-topic", default="", help="override the CameraInfo topic")
    parser.add_argument("--path-topic", default="/global_path")
    parser.add_argument("--status-topic", default="/local_planner/status")
    parser.add_argument("--goal-topic", default="/goal_3d", help="goal used by the global planner")
    parser.add_argument("--goal-topic-alt", default="/goal_pose", help="optional second goal topic (tagged in goal_source)")
    parser.add_argument("--cmd-topic", default="/cmd_vel")
    parser.add_argument("--raw-cmd-topic", default="/path_aware/policy_cmd",
                        help="pre-low-pass policy command (published by rl_nav_controller_pathaware); "
                             "empty string disables")
    parser.add_argument("--trace-topic", default="/path_aware/trace",
                        help="per-tick Float64MultiArray policy trace (path-aware controller); "
                             "empty string disables")
    parser.add_argument("--depth64-topic", default="/path_aware/depth64",
                        help="per-tick 64x40 processed depth Float64MultiArray (lightweight depth); "
                             "empty string disables")
    parser.add_argument("--imu-topic", default="/livox/imu")
    parser.add_argument("--no-imu", action="store_true")
    parser.add_argument("--no-depth", action="store_true", help="parameters only, no raw depth")
    parser.add_argument("--depth-hz", type=float, default=1.0, help="raw depth frames per second (default 1)")
    parser.add_argument("--depth-budget-gb", type=float, default=2.0, help="stop writing depth past this size (0 = no cap)")
    parser.add_argument("--param-node", default="rl_nav_controller", help="node to dump parameters from")
    parser.add_argument("--no-param-dump", action="store_true")
    parser.add_argument("--min-depth", type=float, default=0.25, help="recorded only: deployment min_depth")
    parser.add_argument("--max-depth", type=float, default=10.0, help="recorded only: deployment max_depth")
    return parser.parse_args()


def quat_to_rpy(w: float, x: float, y: float, z: float) -> tuple[float, float, float]:
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm < 1e-9:
        return 0.0, 0.0, 0.0
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return math.degrees(roll), math.degrees(pitch), math.degrees(yaw)


def quat_to_matrix(w: float, x: float, y: float, z: float) -> list[list[float]]:
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm < 1e-9:
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]


def fmt(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if not math.isfinite(value):
            return ""
        return f"{value:.9f}"
    return str(value)


def transform_to_world(transform, point):
    """Map one point with a stored ``{xyz, xyzw}`` world<-frame transform (xyzw order)."""
    if transform is None:
        return tuple(point)
    x, y, z, w = transform["xyzw"]
    r = quat_to_matrix(w, x, y, z)
    tx, ty, tz = transform["xyz"]
    return (
        r[0][0] * point[0] + r[0][1] * point[1] + r[0][2] * point[2] + tx,
        r[1][0] * point[0] + r[1][1] * point[1] + r[1][2] * point[2] + ty,
        r[2][0] * point[0] + r[2][1] * point[1] + r[2][2] * point[2] + tz,
    )


class SessionRecorder(Node):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("path_aware_session_recorder")
        self.args = args
        camera = CAMERA_DEFAULTS.get(args.camera, CAMERA_DEFAULTS["realsense"])
        self.depth_topic = args.depth_topic or camera["depth_topic"]
        self.info_topic = args.camera_info_topic or camera["info_topic"]
        self.depth_enabled = not args.no_depth and args.depth_hz > 0.0

        # ---------------------------------------------------------------- session directory
        base_dir = os.path.abspath(os.path.expanduser(args.dir))
        stamp = datetime.datetime.now().strftime("session_%Y%m%d_%H%M%S")
        tag_parts = [p for p in (args.scene, args.tag) if p]
        safe_tag = "".join(c for c in "_".join(tag_parts) if c.isalnum() or c in ("_", "-"))
        self.session_name = f"{stamp}_{safe_tag}" if safe_tag else stamp
        self.session_dir = os.path.join(base_dir, self.session_name)
        self.path_dir = os.path.join(self.session_dir, "paths")
        self.depth_dir = os.path.join(self.session_dir, "depth_raw")
        self.trace_dir = os.path.join(self.session_dir, "trace")
        for directory in (self.session_dir, self.path_dir):
            os.makedirs(directory, exist_ok=True)
        if self.depth_enabled:
            os.makedirs(self.depth_dir, exist_ok=True)
        self.trace_enabled = bool(args.trace_topic)
        self.depth64_enabled = bool(args.depth64_topic)
        self.trace_file = None
        self.depth64_file = None
        self.trace_index = 0
        self.trace_bad_len = 0
        self.depth64_index = 0
        self.depth64_bad_len = 0
        os.makedirs(self.trace_dir, exist_ok=True)
        if self.trace_enabled:
            self.trace_file = open(os.path.join(self.trace_dir, "trace.bin"), "wb")
            offsets = {}
            offset = 0
            for name, count in TRACE_FIELDS:
                offsets[name] = {"offset": offset, "count": count}
                offset += count
            layout = {
                "version": 1,
                "dtype": "float64",
                "endian": "little",
                "total_floats": TRACE_TOTAL_FLOATS,
                "header_fields": TRACE_HEADER_FIELDS,
                "fields": offsets,
                "obs_layout": {
                    "proprio": [0, 12],
                    "target_path_local": [12, 36],
                    "depth_image": [36, 2596],
                },
                "header_layout": {
                    "wall_sec": 0, "segment_id": 1, "s_track": 2,
                    "distance_to_path": 3, "dist_goal": 4,
                    "depth_stamp": 5, "trace_step": 6,
                },
                "notes": [
                    "one row per policy inference tick (5 Hz, Float64MultiArray data order)",
                    "raw_action is pre-tanh policy output",
                    "cmd_pre_lowpass is tanh(raw)*[1.5,1,1] after min/max vx clamps",
                    "published_cmd is after low-pass and goal-radius deadband",
                    "h_in/c_in are the hidden states fed to that inference step",
                ],
            }
            with open(os.path.join(self.trace_dir, "trace_layout.json"), "w", encoding="utf-8") as handle:
                json.dump(layout, handle, indent=2)
        if self.depth64_enabled:
            self.depth64_file = open(os.path.join(self.trace_dir, "depth64.bin"), "wb")
            with open(os.path.join(self.trace_dir, "depth64_layout.json"), "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "version": 1,
                        "dtype": "float64",
                        "endian": "little",
                        "total_floats": 2561,
                        "fields": {"depth_stamp": [0, 1], "depth_64x40": [1, 2560]},
                        "notes": [
                            "one row per published /path_aware/depth64 message",
                            "depth bytes are the controller's 64x40 processed depth (post min/max clamp and resize)",
                        ],
                    },
                    handle,
                    indent=2,
                )
        self._update_latest_link(base_dir)

        self.trajectory_file = open(os.path.join(self.session_dir, "trajectory.csv"), "w", newline="", encoding="utf-8")
        self.trajectory_writer = csv.writer(self.trajectory_file)
        self.trajectory_writer.writerow(TRAJECTORY_COLUMNS)
        self.depth_index_file = None
        self.depth_index_writer = None
        if self.depth_enabled:
            self.depth_index_file = open(os.path.join(self.depth_dir, "index.csv"), "w", newline="", encoding="utf-8")
            self.depth_index_writer = csv.writer(self.depth_index_file)
            self.depth_index_writer.writerow(DEPTH_INDEX_COLUMNS)

        # ---------------------------------------------------------------- state
        self.start_mono = time.monotonic()
        self.start_wall = time.time()
        self.frame_idx = 0
        self.depth_index = 0
        self.depth_bytes = 0
        self.depth_budget = args.depth_budget_gb * (1024**3) if args.depth_budget_gb > 0 else 0.0
        self.depth_budget_hit = False
        self.last_depth_write = 0.0

        self.odom = None
        self.cmd = (None, None, None)
        self.raw_cmd = (None, None, None)
        self.nav_state = ""
        self.nav_state_msgs = ""
        self.motion_enabled = None
        self.start_navi = None
        self.goal = None
        self.goal_rx_mono = None
        self.goal_source = ""
        self.imu = None
        self.camera_info = None
        self.latest_depth = None  # dict(file, stamp, width, height, encoding, step, rx_mono)
        self.path_index = -1
        self.path_points = None
        self.path_end_w = None
        self._goal_tf_warned = False

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # ---------------------------------------------------------------- subscribers
        self.create_subscription(Odometry, "/lio/robo/odom", self.on_odom, 50)
        self.create_subscription(Twist, args.cmd_topic, self.on_cmd, 50)
        if args.raw_cmd_topic:
            self.create_subscription(Twist, args.raw_cmd_topic, self.on_raw_cmd, 50)
        if self.trace_enabled:
            self.create_subscription(
                Float64MultiArray, args.trace_topic, self.on_trace, 50
            )
        if self.depth64_enabled:
            self.create_subscription(
                Float64MultiArray, args.depth64_topic, self.on_depth64, 50
            )
        self.create_subscription(Path, args.path_topic, self.on_path, 10)
        self.create_subscription(String, args.status_topic, self.on_status, 10)
        self.create_subscription(
            Bool,
            "/motion_enabled",
            self.on_motion,
            QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE),
        )
        self.create_subscription(Bool, "/startNavi", self.on_start_navi, 10)
        self.create_subscription(PoseStamped, args.goal_topic, self.on_goal_a, 10)
        if args.goal_topic_alt and args.goal_topic_alt != args.goal_topic:
            self.create_subscription(PoseStamped, args.goal_topic_alt, self.on_goal_b, 10)
        if not args.no_imu and args.imu_topic:
            self.create_subscription(Imu, args.imu_topic, self.on_imu, 50)
        if self.depth_enabled:
            self.create_subscription(Image, self.depth_topic, self.on_depth, qos_profile_sensor_data)
            self.create_subscription(CameraInfo, self.info_topic, self.on_camera_info, 10)

        self.create_timer(1.0 / max(args.rate, 1e-3), self.on_tick)
        self.create_timer(1.0, self.check_duration)

        self.dump_controller_params()
        self.tf_snapshot = self.lookup_extrinsic()

        self.get_logger().info(f"[recorder] session: {self.session_dir}")
        self.get_logger().info(
            f"[recorder] rate={args.rate:.1f} Hz  "
            + (
                f"depth={self.depth_topic} @ {args.depth_hz:.2f} Hz (raw bytes, no processing)"
                if self.depth_enabled
                else "depth=off"
            )
        )

    # ------------------------------------------------------------------ setup helpers
    def _update_latest_link(self, base_dir: str) -> None:
        link = os.path.join(base_dir, "latest")
        try:
            if os.path.islink(link) or os.path.exists(link):
                os.unlink(link)
            os.symlink(self.session_name, link)
        except OSError:
            pass

    def dump_controller_params(self) -> None:
        if self.args.no_param_dump or not self.args.param_node:
            return
        try:
            result = subprocess.run(
                ["ros2", "param", "dump", self.args.param_node],
                capture_output=True, text=True, timeout=8.0,
            )
            if result.returncode == 0 and result.stdout.strip():
                with open(os.path.join(self.session_dir, "controller_params.yaml"), "w", encoding="utf-8") as handle:
                    handle.write(result.stdout)
        except Exception:  # noqa: BLE001 - optional traceability
            pass

    def lookup_extrinsic(self) -> dict:
        snapshot = {}
        for target in ("camera_link", "zed_camera_link"):
            if target == "camera_link" and self.args.camera == "zed":
                continue
            if target == "zed_camera_link" and self.args.camera != "zed":
                continue
            try:
                transform = self.tf_buffer.lookup_transform("base_link", target, Time())
                t = transform.transform.translation
                q = transform.transform.rotation
                snapshot[target] = {"xyz": [t.x, t.y, t.z], "xyzw": [q.x, q.y, q.z, q.w]}
            except Exception:  # noqa: BLE001
                continue
        return snapshot

    # ------------------------------------------------------------------ callbacks
    def on_odom(self, msg: Odometry) -> None:
        pose = msg.pose.pose
        twist = msg.twist.twist
        self.odom = {
            "stamp": float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9,
            "frame": msg.header.frame_id,
            "p": (pose.position.x, pose.position.y, pose.position.z),
            "q": (pose.orientation.w, pose.orientation.x, pose.orientation.y, pose.orientation.z),
            "v": (twist.linear.x, twist.linear.y, twist.linear.z),
            "w": (twist.angular.x, twist.angular.y, twist.angular.z),
        }

    def on_cmd(self, msg: Twist) -> None:
        self.cmd = (msg.linear.x, msg.linear.y, msg.angular.z)

    def on_raw_cmd(self, msg: Twist) -> None:
        self.raw_cmd = (msg.linear.x, msg.linear.y, msg.angular.z)

    def on_trace(self, msg: Float64MultiArray) -> None:
        if self.trace_file is None:
            return
        data = np.asarray(msg.data, dtype=np.float64)
        if data.size != TRACE_TOTAL_FLOATS:
            self.trace_bad_len += 1
            if self.trace_bad_len <= 3:
                self.get_logger().warn(
                    f"[recorder] trace payload has {data.size} floats, expected {TRACE_TOTAL_FLOATS}; skipped"
                )
            return
        self.trace_file.write(data.astype("<f8", copy=False).tobytes())
        self.trace_index += 1
        if self.trace_index % 10 == 0:
            self.trace_file.flush()

    def on_depth64(self, msg: Float64MultiArray) -> None:
        if self.depth64_file is None:
            return
        data = np.asarray(msg.data, dtype=np.float64)
        if data.size != 2561:
            self.depth64_bad_len += 1
            if self.depth64_bad_len <= 3:
                self.get_logger().warn(
                    f"[recorder] depth64 payload has {data.size} floats, expected 2561; skipped"
                )
            return
        self.depth64_file.write(data.astype("<f8", copy=False).tobytes())
        self.depth64_index += 1
        if self.depth64_index % 10 == 0:
            self.depth64_file.flush()

    def on_status(self, msg: String) -> None:
        self.nav_state = msg.data
        try:
            parsed = json.loads(msg.data)
            self.nav_state = str(parsed.get("state", ""))
            msgs = parsed.get("msgs", "")
            self.nav_state_msgs = "|".join(msgs) if isinstance(msgs, list) else str(msgs)
        except Exception:  # noqa: BLE001 - keep the raw string
            self.nav_state_msgs = ""

    def on_motion(self, msg: Bool) -> None:
        self.motion_enabled = bool(msg.data)

    def on_start_navi(self, msg: Bool) -> None:
        self.start_navi = bool(msg.data)

    def on_goal_a(self, msg: PoseStamped) -> None:
        self._store_goal(msg, self.args.goal_topic)

    def on_goal_b(self, msg: PoseStamped) -> None:
        self._store_goal(msg, self.args.goal_topic_alt)

    def _store_goal(self, msg: PoseStamped, source: str) -> None:
        pose = msg.pose
        frame = (msg.header.frame_id or "").strip()
        point = (pose.position.x, pose.position.y, pose.position.z)
        # `/goal_3d` usually arrives in `map` while odometry is in `world`; without this the
        # goal_dist column is off by the map->world offset (was ~6 m in the 2026-12-03 sessions).
        transform = None
        p_w = point
        if frame and frame not in ("world", "odom"):
            try:
                tf = self.tf_buffer.lookup_transform("world", frame, Time())
                t, q = tf.transform.translation, tf.transform.rotation
                transform = {"xyz": [t.x, t.y, t.z], "xyzw": [q.x, q.y, q.z, q.w]}
                p_w = transform_to_world(transform, point)
            except Exception:  # noqa: BLE001
                p_w = None
                if not self._goal_tf_warned:
                    self._goal_tf_warned = True
                    self.get_logger().warn(
                        f"[recorder] no TF world<-'{frame}' for the goal; goal_dist will be empty"
                    )
        self.goal = {
            "p": point,
            "p_w": p_w,
            "q": (pose.orientation.w, pose.orientation.x, pose.orientation.y, pose.orientation.z),
            "frame": frame,
        }
        self.goal_rx_mono = time.monotonic()
        self.goal_source = source

    def on_imu(self, msg: Imu) -> None:
        a = msg.linear_acceleration
        g = msg.angular_velocity
        self.imu = (a.x, a.y, a.z, g.x, g.y, g.z)

    def on_camera_info(self, msg: CameraInfo) -> None:
        if self.camera_info is not None:
            return
        self.camera_info = {
            "width": msg.width, "height": msg.height, "frame_id": msg.header.frame_id,
            "distortion_model": msg.distortion_model,
            "k": list(msg.k), "d": list(msg.d),
        }
        with open(os.path.join(self.session_dir, "camera_info.json"), "w", encoding="utf-8") as handle:
            json.dump(self.camera_info, handle, indent=2)

    def on_path(self, msg: Path) -> None:
        points = [[p.pose.position.x, p.pose.position.y, p.pose.position.z] for p in msg.poses]
        frame = (msg.header.frame_id or "map").strip()
        transform = None
        if frame != "world":
            try:
                tf = self.tf_buffer.lookup_transform("world", frame, Time())
                t, q = tf.transform.translation, tf.transform.rotation
                transform = {
                    "xyz": [t.x, t.y, t.z],
                    "xyzw": [q.x, q.y, q.z, q.w],
                }
            except Exception:  # noqa: BLE001
                transform = None
        index = self.path_index + 1
        payload = {
            "index": index,
            "received_iso": datetime.datetime.now().isoformat(),
            "received_mono": time.monotonic(),
            "stamp": float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9,
            "frame": frame,
            "points": points,
            "world_from_frame": transform,
            "tf_ok": transform is not None,
        }
        with open(os.path.join(self.path_dir, f"path_{index:03d}.json"), "w", encoding="utf-8") as handle:
            json.dump(payload, handle)
        self.path_index = index
        self.path_points = points
        # End point in the odom/world frame, so `path_dist_to_end` can be compared with the
        # odometry pose (the raw points are in whatever frame the planner published).
        if points and (frame in ("world", "odom") or transform is not None):
            self.path_end_w = transform_to_world(transform, points[-1])
        else:
            self.path_end_w = None
        self.get_logger().info(f"[recorder] path_{index:03d}: {len(points)} points, frame='{frame}'")

    def on_depth(self, msg: Image) -> None:
        """Write the ROS payload to disk untouched: no decode, no resize, no statistics."""
        if not self.depth_enabled or self.depth_budget_hit:
            return
        now = time.monotonic()
        if now - self.last_depth_write < 1.0 / max(self.args.depth_hz, 1e-6):
            return
        self.last_depth_write = now
        name = f"depth_{self.depth_index:06d}.raw"
        path = os.path.join(self.depth_dir, name)
        try:
            with open(path, "wb") as handle:
                handle.write(bytes(msg.data))
        except OSError as exc:
            self.get_logger().error(f"[recorder] depth write failed: {exc}")
            return
        size = os.path.getsize(path)
        self.depth_bytes += size
        stamp = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
        self.depth_index_writer.writerow(
            [self.depth_index, datetime.datetime.now().isoformat(), f"{time.time():.6f}", f"{stamp:.9f}",
             name, msg.width, msg.height, msg.encoding, msg.step, size]
        )
        self.depth_index_file.flush()
        self.latest_depth = {
            "file": name, "stamp": stamp, "width": msg.width, "height": msg.height,
            "encoding": msg.encoding, "step": msg.step, "rx_mono": now,
        }
        self.depth_index += 1
        if self.depth_budget and self.depth_bytes >= self.depth_budget:
            self.depth_budget_hit = True
            self.get_logger().warn(
                f"[recorder] depth budget {self.args.depth_budget_gb:.1f} GB reached; raw depth stopped "
                "(parameters keep recording)"
            )

    # ------------------------------------------------------------------ per-tick row
    def on_tick(self) -> None:
        self.frame_idx += 1
        now_mono = time.monotonic()
        odom = self.odom or {}
        p = odom.get("p", (None, None, None))
        q = odom.get("q", (None, None, None, None))
        v = odom.get("v", (None, None, None))
        w = odom.get("w", (None, None, None))
        roll = pitch = yaw = None
        if q[0] is not None:
            roll, pitch, yaw = quat_to_rpy(*q)
        speed = None
        if v[0] is not None:
            speed = math.hypot(v[0], v[1])

        goal = self.goal or {}
        gp = goal.get("p", (None, None, None))
        gp_w = goal.get("p_w", (None, None, None))
        goal_yaw = None
        if goal.get("q") is not None:
            goal_yaw = quat_to_rpy(*goal["q"])[2]
        goal_dist = None
        if gp_w[0] is not None and p[0] is not None:
            goal_dist = math.hypot(gp_w[0] - p[0], gp_w[1] - p[1])
        goal_age = None
        if self.goal_rx_mono is not None:
            goal_age = (now_mono - self.goal_rx_mono) * 1000.0

        path_length = None
        path_dist_to_end = None
        path_count = None
        if self.path_points:
            path_count = len(self.path_points)
            path_length = 0.0
            for a, b in zip(self.path_points[:-1], self.path_points[1:]):
                path_length += math.dist(a, b)
            if p[0] is not None and self.path_end_w is not None:
                path_dist_to_end = math.dist(self.path_end_w, [p[0], p[1], p[2]])

        imu = self.imu or (None,) * 6
        depth = self.latest_depth or {}
        depth_age = (now_mono - depth["rx_mono"]) * 1000.0 if depth else None

        row = [
            self.frame_idx,
            datetime.datetime.now().isoformat(timespec="milliseconds"),
            f"{time.time():.6f}",
            fmt(p[0]), fmt(p[1]), fmt(p[2]), fmt(yaw), fmt(roll), fmt(pitch),
            fmt(v[0]), fmt(v[1]), fmt(v[2]), fmt(w[0]), fmt(w[1]), fmt(w[2]), fmt(speed),
            fmt(self.cmd[0]), fmt(self.cmd[1]), fmt(self.cmd[2]),
            fmt(self.raw_cmd[0]), fmt(self.raw_cmd[1]), fmt(self.raw_cmd[2]),
            self.nav_state, self.nav_state_msgs,
            "" if self.motion_enabled is None else int(self.motion_enabled),
            "" if self.start_navi is None else int(self.start_navi),
            fmt(gp[0]), fmt(gp[1]), fmt(gp[2]), fmt(goal_yaw), fmt(goal_dist), fmt(goal_age), self.goal_source,
            self.path_index, path_count, fmt(path_length), fmt(path_dist_to_end),
            fmt(imu[0]), fmt(imu[1]), fmt(imu[2]), fmt(imu[3]), fmt(imu[4]), fmt(imu[5]),
            "" if self.imu is None else 1,
            depth.get("file", ""), fmt(depth.get("stamp")), fmt(depth_age),
            depth.get("width", ""), depth.get("height", ""), depth.get("encoding", ""), depth.get("step", ""),
        ]
        self.trajectory_writer.writerow(row)
        self.trajectory_file.flush()

    def check_duration(self) -> None:
        if self.args.duration > 0.0 and time.monotonic() - self.start_mono >= self.args.duration:
            self.get_logger().info("[recorder] duration reached, stopping")
            rclpy.shutdown()

    def finish(self) -> None:
        try:
            self.trajectory_file.close()
        except Exception:  # noqa: BLE001
            pass
        if self.depth_index_file is not None:
            try:
                self.depth_index_file.close()
            except Exception:  # noqa: BLE001
                pass
        if self.trace_file is not None:
            try:
                self.trace_file.flush()
                self.trace_file.close()
            except Exception:  # noqa: BLE001
                pass
        if self.depth64_file is not None:
            try:
                self.depth64_file.flush()
                self.depth64_file.close()
            except Exception:  # noqa: BLE001
                pass
        meta = {
            "schema_version": SCHEMA_VERSION,
            "session": self.session_name,
            "tag": self.args.tag,
            "scene": self.args.scene,
            "note": self.args.note,
            "operator": self.args.operator or getpass.getuser(),
            "started": datetime.datetime.fromtimestamp(self.start_wall).isoformat(),
            "finished": datetime.datetime.now().isoformat(),
            "duration_s": time.monotonic() - self.start_mono,
            "frames": self.frame_idx,
            "paths": self.path_index + 1,
            "depth_frames": self.depth_index,
            "depth_bytes": self.depth_bytes,
            "depth_budget_hit": self.depth_budget_hit,
            "trace_frames": self.trace_index,
            "trace_bad_length": self.trace_bad_len,
            "depth64_frames": self.depth64_index,
            "depth64_bad_length": self.depth64_bad_len,
            "args": vars(self.args),
            "topics": {
                "odom": "/lio/robo/odom",
                "cmd": self.args.cmd_topic,
                "raw_cmd": self.args.raw_cmd_topic,
                "trace": self.args.trace_topic if self.trace_enabled else "",
                "depth64": self.args.depth64_topic if self.depth64_enabled else "",
                "path": self.args.path_topic,
                "status": self.args.status_topic,
                "goal": self.args.goal_topic,
                "goal_alt": self.args.goal_topic_alt,
                "depth": self.depth_topic if self.depth_enabled else "",
                "camera_info": self.info_topic if self.depth_enabled else "",
                "imu": "" if self.args.no_imu else self.args.imu_topic,
            },
            "deployment_depth_bounds": {"min_depth": self.args.min_depth, "max_depth": self.args.max_depth},
            "camera_info": self.camera_info,
            "tf_base_to_camera": self.tf_snapshot,
            "policy_meta": self.read_policy_meta(),
            "notes": [
                "trajectory.csv: odom twist is as published (Super-LIO: odom/world frame)",
                "goal_dist / path_dist_to_end are 2D/3D distances in the odom (world) frame",
                "raw_cmd is the pre-low-pass policy command from /path_aware/policy_cmd",
                "trace/trace.bin is per-tick Float64MultiArray from /path_aware/trace; see trace_layout.json",
                "trace/depth64.bin is per-tick Float64MultiArray [depth_stamp, 2560] from /path_aware/depth64",
                "depth_raw/*.raw is Image.data verbatim; index.csv gives width/height/encoding/step",
                "no image processing was done on the robot",
            ],
        }
        with open(os.path.join(self.session_dir, "session_meta.json"), "w", encoding="utf-8") as handle:
            json.dump(meta, handle, indent=2)
        self.get_logger().info(
            f"[recorder] done: {self.frame_idx} rows, {self.path_index + 1} paths, "
            f"{self.depth_index} raw-depth frames ({self.depth_bytes / 1024**2:.0f} MB), "
            f"{self.trace_index} trace / {self.depth64_index} depth64 steps -> {self.session_dir}"
        )

    def read_policy_meta(self):
        try:
            from ament_index_python.packages import get_package_share_directory

            path = os.path.join(
                get_package_share_directory("rl_nav_controller"), "deployment_policies", "policy_meta.json"
            )
            with open(path, encoding="utf-8") as handle:
                return json.load(handle)
        except Exception:  # noqa: BLE001
            return None


def main() -> int:
    args = parse_args()
    rclpy.init()
    node = SessionRecorder(args)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.finish()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
