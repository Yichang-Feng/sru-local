#!/usr/bin/env python3
"""One-shot inspection of the depth input the path-aware policy sees.

The v1p4 policy was trained on a 64x40 depth image from a camera
``base_link + (0.387, 0, 0.28)``, **pitched 20 deg down**, FOV ~106 deg x 79 deg
(fx = fy = 72.7 at 192x120, downsampled x3).  The policy is much more sensitive to
this image than to anything else in the observation: on a straight 6.9 m path it
commands ~1.35 m/s for a training-shaped image and ~0.2 m/s when the image is
empty or tilted far from 20 deg.

This script captures one frame, prints what the camera actually delivers, fits
the floor plane from the depth itself (so the *physical* mounting is measured,
not the static TF), and writes two false-colour PNGs for eyeballing.

Usage (on the robot, after sourcing ROS):

    python3 check_depth.py
    python3 check_depth.py --topic /camera/camera/depth/image_rect_raw --out /tmp
    python3 check_depth.py --no-info        # no CameraInfo on the topic tree

The camera pitch estimate assumes the robot is standing level on flat ground.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

# Training camera reference (docs/specs/architecture.md).
TRAIN_PITCH_DEG = 20.0
TRAIN_HEIGHT_M = 0.78  # base_link 0.5 m + camera 0.28 m
TRAIN_MIN_DEPTH = 0.25
TRAIN_MAX_DEPTH = 10.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--topic", default="/camera/camera/depth/image_rect_raw", help="depth image topic")
    parser.add_argument("--info", default="", help="CameraInfo topic (default: <depth dir>/camera_info)")
    parser.add_argument("--no-info", action="store_true", help="do not wait for CameraInfo")
    parser.add_argument("--timeout", type=float, default=10.0, help="seconds to wait for a frame")
    parser.add_argument("--out", default="/tmp", help="directory for the PNG dumps")
    return parser.parse_args()


class DepthInspector(Node):
    def __init__(self, depth_topic: str, info_topic: str):
        super().__init__("check_depth")
        self.bridge = CvBridge()
        self.image = None
        self.info = None
        self.create_subscription(Image, depth_topic, self._on_image, qos_profile_sensor_data)
        if info_topic:
            self.create_subscription(CameraInfo, info_topic, self._on_info, 10)

    def _on_image(self, msg: Image) -> None:
        self.image = msg

    def _on_info(self, msg: CameraInfo) -> None:
        self.info = msg


def to_metres(msg: Image, bridge: CvBridge) -> np.ndarray:
    array = bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
    encoding = getattr(msg, "encoding", "")
    if encoding in ("16UC1", "mono16"):
        return array.astype(np.float32) / 1000.0
    return array.astype(np.float32)


def row_profile(valid: np.ndarray, bins: int = 8) -> str:
    rows = valid.shape[0]
    fractions = []
    for i in range(bins):
        lo = rows * i // bins
        hi = max(rows * (i + 1) // bins, lo + 1)
        fractions.append(float(np.mean(valid[lo:hi])))
    return " ".join(f"{f:.2f}" for f in fractions)


def fit_plane(points: np.ndarray, trim_m: float = 0.10, iterations: int = 3):
    """Least-squares plane through `points`, re-fitted without outliers.

    Returns (normal, offset, inlier_mask) where `normal @ p + offset ~= 0`.
    """
    n, d = np.array([0.0, -1.0, 0.0]), 0.0
    mask = np.ones(len(points), dtype=bool)
    for _ in range(iterations):
        subset = points[mask]
        if len(subset) < 100:
            return None
        centroid = subset.mean(axis=0)
        _, _, vh = np.linalg.svd(subset - centroid, full_matrices=False)
        n = vh[-1]
        n = n / np.linalg.norm(n)
        if n[1] > 0.0:  # orient the normal "up" in the optical frame (y points down)
            n = -n
        d = -float(n @ centroid)
        residual = np.abs(points @ n + d)
        new_mask = residual < trim_m
        if np.array_equal(new_mask, mask):
            break
        mask = new_mask
    return n, d, mask


def main() -> int:
    args = parse_args()
    info_topic = "" if args.no_info else (args.info or os.path.join(os.path.dirname(args.topic), "camera_info"))

    rclpy.init()
    node = DepthInspector(args.topic, info_topic)
    deadline = time.monotonic() + args.timeout
    while time.monotonic() < deadline and (node.image is None or (info_topic and node.info is None)):
        rclpy.spin_once(node, timeout_sec=0.2)
    if node.image is None:
        print(f"error: no depth frame on {args.topic} within {args.timeout:.0f} s", file=sys.stderr)
        node.destroy_node()
        rclpy.shutdown()
        return 1

    image = node.image
    depth = to_metres(image, node.bridge)
    height, width = depth.shape[:2]
    print(f"depth: {width}x{height} encoding={image.encoding} frame={image.header.frame_id!r}")

    finite = np.isfinite(depth)
    zero = float(np.mean(depth == 0.0))
    near = float(np.mean(finite & (depth < TRAIN_MIN_DEPTH)))
    far = float(np.mean(finite & (depth > TRAIN_MAX_DEPTH)))
    valid = finite & (depth >= TRAIN_MIN_DEPTH) & (depth <= TRAIN_MAX_DEPTH)
    values = depth[valid]
    median = float(np.median(values)) if values.size else float("nan")
    print(
        f"depth stats: valid={float(np.mean(valid)):.1%} zero={zero:.1%} "
        f"near(<{TRAIN_MIN_DEPTH})={near:.1%} far(>{TRAIN_MAX_DEPTH})={far:.1%} "
        f"median={median:.2f} m"
    )
    print(f"valid fraction by row (top->bottom, 8 bins): {row_profile(valid)}")

    if info_topic and node.info is not None:
        fx, fy = node.info.k[0], node.info.k[4]
        cx, cy = node.info.k[2], node.info.k[5]
        print(f"camera info: {node.info.width}x{node.info.height} fx={fx:.2f} fy={fy:.2f} cx={cx:.2f} cy={cy:.2f}")
    else:
        # D435-class default at 848x480.
        fx = fy = 421.0
        cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
        print(f"camera info: none; assuming fx=fy={fx:.1f} cx={cx:.1f} cy={cy:.1f}")

    # Back-project to the optical frame (x right, y down, z forward).
    u, v = np.meshgrid(np.arange(width), np.arange(height))
    z = depth
    x = (u + 0.5 - cx) / fx * z
    y = (v + 0.5 - cy) / fy * z
    points = np.stack([x, y, z], axis=-1)[valid]
    if points.shape[0] > 60000:
        points = points[np.random.default_rng(0).choice(points.shape[0], 60000, replace=False)]

    fitted = fit_plane(points)
    if fitted is None:
        print("floor fit: not enough valid depth to fit a plane")
    else:
        normal, offset, mask = fitted
        inlier = float(np.mean(mask))
        # Pitch: a level camera has the floor normal at (0,-1,0); pitching down by
        # theta maps it to (0,-cos t,-sin t).
        pitch = float(np.degrees(np.arctan2(-normal[2], -normal[1])))
        height_m = abs(float(offset))
        print(
            f"floor fit: inliers={inlier:.0%} of {len(points)} points  "
            f"normal=({normal[0]:+.2f},{normal[1]:+.2f},{normal[2]:+.2f})"
        )
        print(f"  => camera pitch below horizontal = {pitch:+.1f} deg,  height above floor = {height_m:.2f} m")
        if abs(pitch - TRAIN_PITCH_DEG) <= 5.0:
            print(f"  verdict: matches the training camera ({TRAIN_PITCH_DEG:.0f} deg down)")
        elif abs(pitch) <= 5.0:
            print(
                f"  verdict: camera is LEVEL, but training used {TRAIN_PITCH_DEG:.0f} deg down "
                "-- the policy sees a different image"
            )
        else:
            print(f"  verdict: {pitch:+.1f} deg vs training {TRAIN_PITCH_DEG:.0f} deg -- out of distribution")
        if inlier < 0.5:
            print("  warning: the fit covers less than half the points; the scene may not be flat floor")

        # Upside-down mount check: the floor should be in the lower rows.
        rows = valid.shape[0]
        top_half = np.zeros_like(valid)
        top_half[: rows // 2] = valid[: rows // 2]
        bottom_half = np.zeros_like(valid)
        bottom_half[rows // 2 :] = valid[rows // 2 :]
        if float(np.mean(top_half)) > float(np.mean(bottom_half)) * 1.5:
            print("  warning: more valid depth in the TOP half than the bottom -- image may be flipped")

    os.makedirs(args.out, exist_ok=True)
    vis = np.clip(depth / TRAIN_MAX_DEPTH, 0.0, 1.0)
    vis = cv2.applyColorMap((vis * 255).astype(np.uint8), cv2.COLORMAP_JET)
    full_path = os.path.join(args.out, "depth_full.png")
    small_path = os.path.join(args.out, "depth_64x40.png")
    cv2.imwrite(full_path, vis)
    cv2.imwrite(small_path, cv2.resize(vis, (64, 40), interpolation=cv2.INTER_AREA))
    print(f"saved: {full_path}  {small_path}")

    node.destroy_node()
    rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
