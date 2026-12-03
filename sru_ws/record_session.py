#!/usr/bin/env python3
"""Record everything needed to explain a path-aware deployment run offline.

The policy's inputs are all recordable from the outside: odometry, the global path, the depth
image and the motion gate. This script snapshots them at the node's own control cadence (a depth
frame every ``1/control_frequency`` seconds), so the run can be replayed later against
``path_obs.py`` + ``policy.onnx`` -- the reproduced action can be compared with the recorded
``/cmd_vel`` to separate "the policy decided this" from "the chassis did not follow".

Nothing is uploaded anywhere. The folder is written under ``--out`` (default ``~/nav_logs``,
outside every git checkout) and can be copied home with ``scp -r``.

Layout::

    <out>/nav_YYYYmmdd_HHMMSS/
        meta.json              args, topics, policy_meta snapshot, counts, start/end
        ticks.csv              one row per control tick (depth-gated at control_frequency)
        odom.csv               every /odom message, full rate
        paths/path_000.npz     the raw /global_path message + world<-map TF at receipt
        depth/depth_000000.npy 64x40 processed depth, float16 metres (the policy's input)
        depth_full/full_000000.png   full-resolution 16-bit depth, throttled (--full-depth-hz)

Tick columns::

    t_mono,t_wall,depth_stamp,depth_file,odom_stamp,px,py,pz,qw,qx,qy,qz,vx,vy,vz,wx,wy,wz,
    cmd_vx,cmd_vy,cmd_wz,state,motion_enabled,path_index

The twist columns are the /odom values as published (Super-LIO publishes them in the odom/world
frame); the node itself rotates them into the base frame for the observation, and the replay
does the same. ``path_index`` is the index of the latest /global_path *received* before that
tick (see ``paths/path_XXX.npz``).

Usage on the robot (after sourcing ROS)::

    python3 record_session.py                     # ~/nav_logs/nav_...
    python3 record_session.py --label stairs_down --duration 300
    python3 record_session.py --depth-topic /camera/camera/depth/image_rect_raw --full-depth-hz 1
    python3 record_session.py --control-frequency 5 --full-depth-hz 0   # processed depth only

Copy the folder home:

    scp -r agile@<robot-ip>:~/nav_logs/nav_20261203_101500 ~/Downloads/
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from datetime import datetime

import cv2
import numpy as np
import rclpy
import tf2_ros
from rclpy.executors import ExternalShutdownException
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, String

TICK_COLUMNS = [
    "t_mono", "t_wall", "depth_stamp", "depth_file", "odom_stamp",
    "px", "py", "pz", "qw", "qx", "qy", "qz",
    "vx", "vy", "vz", "wx", "wy", "wz",
    "cmd_vx", "cmd_vy", "cmd_wz", "state", "motion_enabled", "path_index",
]
ODOM_COLUMNS = [
    "t_mono", "t_wall", "stamp", "frame",
    "px", "py", "pz", "qw", "qx", "qy", "qz",
    "vx", "vy", "vz", "wx", "wy", "wz",
]


def parse_args() -> argparse.Namespace:
    root = os.path.expanduser("~/nav_logs")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=root, help="parent directory (default: ~/nav_logs)")
    parser.add_argument("--label", default="", help="free-form tag stored in meta.json")
    parser.add_argument("--duration", type=float, default=0.0, help="stop after N seconds (0 = forever)")
    parser.add_argument("--depth-topic", default="/camera/camera/depth/image_rect_raw")
    parser.add_argument("--odom-topic", default="/lio/robo/odom")
    parser.add_argument("--cmd-topic", default="/cmd_vel")
    parser.add_argument("--path-topic", default="/global_path")
    parser.add_argument("--status-topic", default="/local_planner/status")
    parser.add_argument("--motion-topic", default="/motion_enabled")
    parser.add_argument("--odom-frame", default="world", help="frame the robot pose is in")
    parser.add_argument("--map-frame", default="map", help="frame /global_path uses (fallback)")
    parser.add_argument("--control-frequency", type=float, default=5.0, help="tick rate (the node's 5 Hz)")
    parser.add_argument("--min-depth", type=float, default=0.25)
    parser.add_argument("--max-depth", type=float, default=10.0)
    parser.add_argument("--full-depth-hz", type=float, default=1.0, help="full-resolution PNG rate (0 = off)")
    return parser.parse_args()


def stamp_seconds(msg) -> float:
    return float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9


def quat_to_matrix(w: float, x: float, y: float, z: float) -> np.ndarray:
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-9:
        return np.eye(3)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


class SessionRecorder(Node):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("path_aware_session_recorder")
        self.args = args

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_dir = os.path.join(os.path.abspath(os.path.expanduser(args.out)), f"nav_{stamp}")
        self.paths_dir = os.path.join(self.session_dir, "paths")
        self.depth_dir = os.path.join(self.session_dir, "depth")
        self.full_dir = os.path.join(self.session_dir, "depth_full")
        for directory in (self.session_dir, self.paths_dir, self.depth_dir, self.full_dir):
            os.makedirs(directory, exist_ok=True)

        self.tick_file = open(os.path.join(self.session_dir, "ticks.csv"), "w", newline="")
        self.tick_writer = csv.writer(self.tick_file)
        self.tick_writer.writerow(TICK_COLUMNS)
        self.odom_file = open(os.path.join(self.session_dir, "odom.csv"), "w", newline="")
        self.odom_writer = csv.writer(self.odom_file)
        self.odom_writer.writerow(ODOM_COLUMNS)

        self.started_mono = time.monotonic()
        self.started_wall = time.time()
        self.last_tick_mono = 0.0
        self.last_full_mono = 0.0
        self.tick_count = 0
        self.full_count = 0

        self.odom = None  # dict with pose/twist/stamp/frame
        self.cmd = (float("nan"),) * 3
        self.status = ""
        self.motion_enabled = None
        self.path_index = -1

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.create_subscription(Image, args.depth_topic, self.on_depth, qos_profile_sensor_data)
        self.create_subscription(Odometry, args.odom_topic, self.on_odom, 50)
        self.create_subscription(Twist, args.cmd_topic, self.on_cmd, 50)
        self.create_subscription(Path, args.path_topic, self.on_path, 10)
        self.create_subscription(String, args.status_topic, self.on_status, 10)
        self.create_subscription(
            Bool,
            args.motion_topic,
            self.on_motion,
            QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE),
        )
        self.create_timer(1.0, self.check_duration)

        self.get_logger().info(f"[recorder] recording to {self.session_dir}")
        self.get_logger().info(
            f"[recorder] depth={args.depth_topic} odom={args.odom_topic} path={args.path_topic} "
            f"tick={args.control_frequency:.1f} Hz full_depth={args.full_depth_hz:.2f} Hz"
        )

    # ------------------------------------------------------------------ callbacks
    def on_odom(self, msg: Odometry) -> None:
        pose = msg.pose.pose
        twist = msg.twist.twist
        self.odom = {
            "stamp": stamp_seconds(msg),
            "frame": msg.header.frame_id,
            "p": (pose.position.x, pose.position.y, pose.position.z),
            "q": (pose.orientation.w, pose.orientation.x, pose.orientation.y, pose.orientation.z),
            "v": (twist.linear.x, twist.linear.y, twist.linear.z),
            "w": (twist.angular.x, twist.angular.y, twist.angular.z),
        }
        self.odom_writer.writerow(
            [f"{time.monotonic():.6f}", f"{time.time():.6f}", f"{self.odom['stamp']:.9f}", msg.header.frame_id]
            + [f"{x:.9f}" for x in (*self.odom["p"], *self.odom["q"], *self.odom["v"], *self.odom["w"])]
        )
        self.odom_file.flush()

    def on_cmd(self, msg: Twist) -> None:
        self.cmd = (msg.linear.x, msg.linear.y, msg.angular.z)

    def on_status(self, msg: String) -> None:
        self.status = msg.data

    def on_motion(self, msg: Bool) -> None:
        self.motion_enabled = bool(msg.data)

    def on_path(self, msg: Path) -> None:
        points = np.array(
            [[p.pose.position.x, p.pose.position.y, p.pose.position.z] for p in msg.poses],
            dtype=np.float64,
        ).reshape(-1, 3)
        frame = (msg.header.frame_id or self.args.map_frame).strip()
        world_from_source = self.lookup_transform(frame)
        index = self.path_index + 1
        np.savez(
            os.path.join(self.paths_dir, f"path_{index:03d}.npz"),
            points=points,
            frame=np.array(frame),
            stamp=np.array(stamp_seconds(msg)),
            t_mono=np.array(time.monotonic()),
            world_from_frame=world_from_source if world_from_source is not None else np.zeros((4, 4)),
            tf_ok=np.array(world_from_source is not None),
        )
        self.path_index = index
        self.get_logger().info(f"[recorder] path_{index:03d}: {len(points)} points, frame='{frame}'")

    def on_depth(self, msg: Image) -> None:
        now = time.monotonic()
        if now - self.last_tick_mono < 1.0 / max(self.args.control_frequency, 1e-3):
            return
        self.last_tick_mono = now

        try:
            depth_m = self.depth_to_metres(msg)
        except Exception as exc:  # noqa: BLE001 - never kill the recorder on one bad frame
            self.get_logger().error(f"[recorder] depth conversion failed: {exc}")
            return

        processed = self.process(depth_m)
        depth_name = f"depth_{self.tick_count:06d}.npy"
        np.save(os.path.join(self.depth_dir, depth_name), processed.astype(np.float16))

        if self.args.full_depth_hz > 0.0 and now - self.last_full_mono >= 1.0 / self.args.full_depth_hz:
            self.last_full_mono = now
            full_name = f"full_{self.full_count:06d}.png"
            millimetres = np.clip(depth_m * 1000.0, 0.0, 65535.0).astype(np.uint16)
            cv2.imwrite(os.path.join(self.full_dir, full_name), millimetres)
            self.full_count += 1

        odom = self.odom or {}
        p = odom.get("p", (float("nan"),) * 3)
        q = odom.get("q", (float("nan"),) * 4)
        v = odom.get("v", (float("nan"),) * 3)
        w = odom.get("w", (float("nan"),) * 3)
        self.tick_writer.writerow(
            [
                f"{now:.6f}",
                f"{time.time():.6f}",
                f"{stamp_seconds(msg):.9f}",
                depth_name,
                f"{odom.get('stamp', float('nan')):.9f}",
                *[f"{x:.9f}" for x in (*p, *q, *v, *w)],
                *[f"{x:.6f}" for x in self.cmd],
                self.status,
                "" if self.motion_enabled is None else int(self.motion_enabled),
                self.path_index,
            ]
        )
        self.tick_file.flush()
        self.tick_count += 1

    # ------------------------------------------------------------------ helpers
    def depth_to_metres(self, msg: Image) -> np.ndarray:
        encoding = (msg.encoding or "").lower()
        if encoding in ("16uc1", "mono16"):
            array = np.frombuffer(msg.data, dtype=np.uint16).reshape(msg.height, msg.width).astype(np.float32)
            return array / 1000.0
        if encoding == "32fc1":
            return np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.width).copy()
        raise ValueError(f"unsupported depth encoding '{msg.encoding}'")

    def process(self, depth_m: np.ndarray) -> np.ndarray:
        """Same preprocessing as the node: metres, clipped to [min, max], invalid -> 0, 64x40."""
        array = depth_m.astype(np.float32, copy=True)
        finite = np.isfinite(array)
        array[~finite | (array > self.args.max_depth) | (array < self.args.min_depth)] = 0.0
        return cv2.resize(array, (64, 40), interpolation=cv2.INTER_LINEAR).astype(np.float32)

    def lookup_transform(self, source: str):
        if not source or source == self.args.odom_frame:
            return np.eye(4)
        try:
            transform = self.tf_buffer.lookup_transform(self.args.odom_frame, source, Time())
        except Exception:  # noqa: BLE001 - TF may not be up yet
            return None
        translation = transform.transform.translation
        rotation = transform.transform.rotation
        matrix = np.eye(4)
        matrix[:3, :3] = quat_to_matrix(rotation.w, rotation.x, rotation.y, rotation.z)
        matrix[:3, 3] = [translation.x, translation.y, translation.z]
        return matrix

    def check_duration(self) -> None:
        if self.args.duration > 0.0 and time.monotonic() - self.started_mono >= self.args.duration:
            self.get_logger().info("[recorder] duration reached, stopping")
            rclpy.shutdown()

    def finish(self) -> None:
        self.tick_file.close()
        self.odom_file.close()
        meta = {
            "label": self.args.label,
            "started": datetime.fromtimestamp(self.started_wall).isoformat(),
            "finished": datetime.now().isoformat(),
            "duration_s": time.monotonic() - self.started_mono,
            "ticks": self.tick_count,
            "full_depth_frames": self.full_count,
            "paths": self.path_index + 1,
            "args": vars(self.args),
            "tick_columns": TICK_COLUMNS,
            "odom_columns": ODOM_COLUMNS,
            "notes": [
                "twist columns are as published by /odom (Super-LIO: odom/world frame)",
                "depth_*.npy is the node's 64x40 float16 input (metres, invalid=0)",
                "paths/path_*.npz holds the raw points plus world<-frame at receipt",
            ],
            "policy_meta": self.read_policy_meta(),
        }
        with open(os.path.join(self.session_dir, "meta.json"), "w") as handle:
            json.dump(meta, handle, indent=2)
        self.get_logger().info(
            f"[recorder] done: {self.tick_count} ticks, {self.path_index + 1} paths, "
            f"{self.full_count} full frames -> {self.session_dir}"
        )

    def read_policy_meta(self):
        try:
            from ament_index_python.packages import get_package_share_directory

            path = os.path.join(
                get_package_share_directory("rl_nav_controller"), "deployment_policies", "policy_meta.json"
            )
            with open(path) as handle:
                return json.load(handle)
        except Exception:  # noqa: BLE001 - optional, the session is still useful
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
