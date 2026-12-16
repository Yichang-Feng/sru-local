#!/usr/bin/env python3
"""SRU 单点模式数据记录器（策略 vs 定位归因实验）。

记录内容（每类数据一个文件，按时间戳离线对齐）：

    odom_world.csv      /lio/robo/odom 的位置、四元数、yaw、原始 twist（base 系）
    odom_map.csv        /loc/robo/odom 的地图定位位姿与 twist
    imu.csv             IMU 角速度/加速度（用于独立校验 odom 姿态抖动）
    cmd.csv             /cmd_vel 指令
    target_marker.csv   /vis/goal_vector_marker（策略看到的目标向量，base 系）
    goals.jsonl         每一条 /goal_pose 原始消息（含 frame_id / 相对点 / 时间戳）
    policy_steps.jsonl  控制器每个策略步的精确输入与输出（需开 debug_policy_trace）
    status.csv          /local_planner/status 与 /motion_enabled 变化
    loc_status.jsonl    /localization/status 与（若可用）/loc/status 的结构化定位状态
    depth_index.csv     深度帧索引；depth/*.npy 为策略实际输入的 40x64 float32
    depth_raw/          可选：原始深度 PNG（--raw-depth-hz > 0）
    meta.json / summary.json

用法（先 source 环境）：

    source sru_ws/setup_sru.bash
    python3 sru_ws/tools/sru_record.py --note straight_3m --enable-debug

    # 静止定位抖动基线（不开控制器也可以跑）：
    python3 sru_ws/tools/sru_record.py --note static_jitter --duration 60 --no-depth --no-cmd

    # 控制器和记录器在同一脚本里一起起：
    ./sru_ws/start_local_sru.sh --record --record-note straight_3m

记录完成后：

    python3 sru_ws/tools/analyze_sru_run.py <session_dir>
    python3 sru_ws/tools/analyze_sru_run.py <session_dir> --replay   # 需要 onnxruntime
"""

import argparse
import csv
import datetime
import json
import math
import os
import queue
import socket
import subprocess
import sys
import threading
import time

import numpy as np

try:
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, qos_profile_sensor_data
    from nav_msgs.msg import Odometry
    from geometry_msgs.msg import Twist, PoseStamped
    from sensor_msgs.msg import Image, Imu, CameraInfo
    from std_msgs.msg import String, Bool
    from visualization_msgs.msg import Marker
    from cv_bridge import CvBridge
    import cv2
except ImportError as exc:  # pragma: no cover - the robot has ROS sourced
    print(f'缺少 ROS/视觉依赖: {exc}\n请先 source /opt/ros/humble/setup.bash 与 sru_ws/setup_sru.bash',
          file=sys.stderr)
    raise

CONTROLLER_NODE = '/navigation_policy_node'

ODOM_HEADER = [
    'host_t', 'stamp', 'frame_id', 'child_frame',
    'x', 'y', 'z', 'qw', 'qx', 'qy', 'qz',
    'roll_deg', 'pitch_deg', 'yaw_deg',
    'tw_lin_x', 'tw_lin_y', 'tw_lin_z',
    'tw_ang_x', 'tw_ang_y', 'tw_ang_z',
]
IMU_HEADER = [
    'host_t', 'stamp', 'frame_id',
    'ax', 'ay', 'az', 'gx', 'gy', 'gz',
    'qw', 'qx', 'qy', 'qz',
]
CMD_HEADER = ['host_t', 'vx', 'vy', 'wz']
MARKER_HEADER = ['host_t', 'stamp', 'frame_id', 'x', 'y', 'z', 'dist_xy']
DEPTH_HEADER = [
    'host_t', 'stamp', 'file', 'width', 'height', 'encoding',
    'valid_ratio', 'zero_ratio', 'near_ratio', 'min', 'median', 'mean',
]
STATUS_HEADER = ['host_t', 'topic', 'data']


try:
    from super_lio.msg import LocStatus  # 可选：结构化定位状态
    HAS_LOC_STATUS = True
except Exception:
    HAS_LOC_STATUS = False


def stamp_of(msg):
    try:
        return float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
    except Exception:
        return 0.0


def yaw_from_quat(qx, qy, qz, qw):
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def roll_pitch_yaw(qx, qy, qz, qw):
    sinr_cosp = 2.0 * (qw * qx + qy * qz)
    cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    sinp = 2.0 * (qw * qy - qz * qx)
    sinp = max(-1.0, min(1.0, sinp))
    pitch = math.asin(sinp)
    yaw = yaw_from_quat(qx, qy, qz, qw)
    return math.degrees(roll), math.degrees(pitch), math.degrees(yaw)


def preprocess_depth(depth_raw, encoding, min_depth, max_depth):
    """与控制器 depth_callback 完全一致的裁剪 + 40x64 重采样。"""
    if encoding in ('16UC1', 'mono16') or depth_raw.dtype == np.uint16:
        depth = depth_raw.astype(np.float32) / 1000.0
    else:
        depth = depth_raw.astype(np.float32)
    is_nan = np.isnan(depth)
    is_posinf = np.isposinf(depth)
    is_neginf = np.isneginf(depth)
    far_mask = is_posinf | (depth > max_depth)
    close_mask = is_neginf | ((depth < min_depth) & ~is_nan & ~far_mask)
    depth[far_mask] = 0.0
    depth[close_mask] = min_depth
    depth[is_nan] = min_depth
    # 控制器：_resize_bilinear(img, (40, 64)) -> cv2.resize(img, (64, 40))
    resized = cv2.resize(depth, (64, 40), interpolation=cv2.INTER_LINEAR)
    return depth, resized.astype(np.float32)


class SessionWriter:
    """后台写盘线程；回调里只入队，不碰磁盘。"""

    def __init__(self, out_dir):
        self.out_dir = out_dir
        self.queue = queue.Queue(maxsize=40000)
        self.files = {}
        self.lock = threading.Lock()
        self.stopped = threading.Event()
        self.dropped = 0
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _path(self, name):
        return os.path.join(self.out_dir, name)

    @staticmethod
    def _write_csv_header(path, header):
        with open(path, 'w', newline='', encoding='utf-8') as f:
            csv.writer(f).writerow(header)

    def _file(self, name):
        f = self.files.get(name)
        if f is None:
            f = open(self._path(name), 'a', newline='', encoding='utf-8')
            self.files[name] = f
        return f

    def _run(self):
        last_flush = time.time()
        while True:
            try:
                item = self.queue.get(timeout=0.2)
            except queue.Empty:
                if time.time() - last_flush > 1.0:
                    self._flush()
                    last_flush = time.time()
                if self.stopped.is_set() and self.queue.empty():
                    break
                continue
            try:
                kind = item[0]
                if kind == 'row':
                    _, name, row = item
                    csv.writer(self._file(name)).writerow(row)
                elif kind == 'json':
                    _, name, obj = item
                    self._file(name).write(json.dumps(obj, ensure_ascii=False) + '\n')
                elif kind == 'npy':
                    _, relpath, arr = item
                    path = self._path(relpath)
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    np.save(path, arr)
                elif kind == 'png':
                    _, relpath, arr = item
                    path = self._path(relpath)
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    cv2.imwrite(path, arr)
                elif kind == 'stop':
                    break
            except Exception as exc:  # 写盘失败不能拖死回调
                print(f'[writer] 写盘失败: {exc}', file=sys.stderr)
            if time.time() - last_flush > 1.0:
                self._flush()
                last_flush = time.time()
        self._flush()
        for f in self.files.values():
            try:
                f.close()
            except Exception:
                pass

    def _flush(self):
        for f in self.files.values():
            try:
                f.flush()
            except Exception:
                pass

    def put(self, *item):
        try:
            self.queue.put_nowait(item)
        except queue.Full:
            self.dropped += 1

    def close(self, timeout=10.0):
        self.put('stop')
        self.stopped.set()
        self.thread.join(timeout=timeout)
        self._flush()


class SinglePointRecorder(Node):
    def __init__(self, args, writer, session_dir):
        super().__init__('sru_single_point_recorder')
        self.args = args
        self.writer = writer
        self.session_dir = session_dir
        self.bridge = CvBridge()

        self.counts = {
            'odom_world': 0, 'odom_map': 0, 'imu': 0, 'cmd': 0,
            'goals': 0, 'marker': 0, 'policy_steps': 0,
            'depth': 0, 'depth_raw': 0, 'status': 0,
        }
        self.last_depth_save = 0.0
        self.last_raw_save = 0.0
        self.depth_interval = 1.0 / max(args.depth_hz, 0.1) if not args.no_depth else 1e9
        self.raw_interval = 1.0 / args.raw_depth_hz if args.raw_depth_hz > 0 else 1e9

        self.create_subscription(Odometry, args.odom_topic, self.odom_world_cb, 20)
        if not args.no_map_odom:
            self.create_subscription(Odometry, args.map_odom_topic, self.odom_map_cb, 20)
        self.create_subscription(Imu, args.imu_topic, self.imu_cb, qos_profile_sensor_data)
        if not args.no_cmd:
            self.create_subscription(Twist, args.cmd_topic, self.cmd_cb, 20)
        self.create_subscription(PoseStamped, args.goal_topic, self.goal_cb, 20)
        self.create_subscription(Marker, args.marker_topic, self.marker_cb, 20)
        self.create_subscription(String, args.policy_debug_topic, self.policy_step_cb, 20)
        status_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, args.status_topic, self.status_cb, status_qos)
        self.create_subscription(String, args.localization_status_topic,
                                 self.localization_status_cb, status_qos)
        if HAS_LOC_STATUS:
            self.create_subscription(LocStatus, args.loc_status_topic,
                                     self.loc_status_cb, status_qos)
        self.create_subscription(CameraInfo, args.camera_info_topic, self.camera_info_cb,
                                 qos_profile_sensor_data)
        self.create_subscription(Bool, args.motion_topic, self.motion_cb, 10)
        if not args.no_depth:
            self.create_subscription(Image, args.depth_topic, self.depth_cb, 10)

        self.get_logger().info(
            f'记录会话: {session_dir}\n'
            f'  odom={args.odom_topic} map_odom={args.map_odom_topic} imu={args.imu_topic}\n'
            f'  goal={args.goal_topic} marker={args.marker_topic} cmd={args.cmd_topic}\n'
            f'  depth={args.depth_topic} ({"关闭" if args.no_depth else f"{args.depth_hz:g} Hz 40x64"}) '
            f'policy_trace={args.policy_debug_topic}'
        )

    # ---------------- callbacks ----------------
    def odom_world_cb(self, msg):
        self._odom_row('odom_world.csv', msg)
        self.counts['odom_world'] += 1

    def odom_map_cb(self, msg):
        self._odom_row('odom_map.csv', msg)
        self.counts['odom_map'] += 1

    def _odom_row(self, name, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        roll, pitch, yaw = roll_pitch_yaw(q.x, q.y, q.z, q.w)
        tl = msg.twist.twist.linear
        ta = msg.twist.twist.angular
        self.writer.put('row', name, [
            f'{time.time():.6f}', f'{stamp_of(msg):.9f}',
            msg.header.frame_id, msg.child_frame_id,
            f'{p.x:.6f}', f'{p.y:.6f}', f'{p.z:.6f}',
            f'{q.w:.8f}', f'{q.x:.8f}', f'{q.y:.8f}', f'{q.z:.8f}',
            f'{roll:.3f}', f'{pitch:.3f}', f'{yaw:.3f}',
            f'{tl.x:.6f}', f'{tl.y:.6f}', f'{tl.z:.6f}',
            f'{ta.x:.6f}', f'{ta.y:.6f}', f'{ta.z:.6f}',
        ])

    def imu_cb(self, msg):
        a = msg.linear_acceleration
        g = msg.angular_velocity
        q = msg.orientation
        self.writer.put('row', 'imu.csv', [
            f'{time.time():.6f}', f'{stamp_of(msg):.9f}', msg.header.frame_id,
            f'{a.x:.6f}', f'{a.y:.6f}', f'{a.z:.6f}',
            f'{g.x:.6f}', f'{g.y:.6f}', f'{g.z:.6f}',
            f'{q.w:.6f}', f'{q.x:.6f}', f'{q.y:.6f}', f'{q.z:.6f}',
        ])
        self.counts['imu'] += 1

    def cmd_cb(self, msg):
        self.writer.put('row', 'cmd.csv', [
            f'{time.time():.6f}',
            f'{msg.linear.x:.6f}', f'{msg.linear.y:.6f}', f'{msg.angular.z:.6f}',
        ])
        self.counts['cmd'] += 1

    def goal_cb(self, msg):
        p = msg.pose.position
        q = msg.pose.orientation
        norm_sq = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w
        has_orientation = norm_sq > 0.5
        self.writer.put('json', 'goals.jsonl', {
            'host_t': time.time(),
            'stamp': stamp_of(msg),
            'frame_id': msg.header.frame_id,
            'x': p.x, 'y': p.y, 'z': p.z,
            'qw': q.w, 'qx': q.x, 'qy': q.y, 'qz': q.z,
            'yaw_deg': math.degrees(yaw_from_quat(q.x, q.y, q.z, q.w)) if has_orientation else None,
            'has_orientation': bool(has_orientation),
        })
        self.counts['goals'] += 1

    def marker_cb(self, msg):
        p = msg.pose.position
        self.writer.put('row', 'target_marker.csv', [
            f'{time.time():.6f}', f'{stamp_of(msg):.9f}', msg.header.frame_id,
            f'{p.x:.6f}', f'{p.y:.6f}', f'{p.z:.6f}',
            f'{math.hypot(p.x, p.y):.6f}',
        ])
        self.counts['marker'] += 1

    def policy_step_cb(self, msg):
        try:
            obj = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        obj['host_t'] = time.time()
        self.writer.put('json', 'policy_steps.jsonl', obj)
        self.counts['policy_steps'] += 1

    def status_cb(self, msg):
        self.writer.put('row', 'status.csv', [
            f'{time.time():.6f}', self.args.status_topic, msg.data.replace('\n', ' '),
        ])
        self.counts['status'] += 1

    def camera_info_cb(self, msg):
        if getattr(self, '_camera_info_saved', False):
            return
        self._camera_info_saved = True
        info = {
            'width': int(msg.width), 'height': int(msg.height),
            'frame_id': msg.header.frame_id,
            'distortion_model': msg.distortion_model,
            'k': [float(v) for v in msg.k],
            'd': [float(v) for v in msg.d],
        }
        self.writer.put('json', 'camera_info.json', info)
        self.counts['camera_info'] = self.counts.get('camera_info', 0) + 1

    def motion_cb(self, msg):
        self.writer.put('row', 'status.csv', [
            f'{time.time():.6f}', self.args.motion_topic, 'true' if msg.data else 'false',
        ])
        self.counts['status'] += 1

    def localization_status_cb(self, msg):
        self.writer.put('json', 'loc_status.jsonl', {
            'host_t': time.time(), 'topic': self.args.localization_status_topic,
            'data': msg.data,
        })
        self.counts['status'] += 1

    def loc_status_cb(self, msg):
        record = {'host_t': time.time(), 'topic': self.args.loc_status_topic}
        try:
            for name in msg.get_fields_and_field_types():
                value = getattr(msg, name, None)
                if isinstance(value, (int, float, bool, str)):
                    record[name] = value
                elif hasattr(value, 'x') and hasattr(value, 'y') and hasattr(value, 'z'):
                    record[name] = [float(value.x), float(value.y), float(value.z)]
                else:
                    record[name] = str(value)
        except Exception as exc:
            record['error'] = str(exc)
        self.writer.put('json', 'loc_status.jsonl', record)
        self.counts['status'] += 1

    def depth_cb(self, msg):
        now = time.time()
        want_40 = (now - self.last_depth_save) >= self.depth_interval
        want_raw = (now - self.last_raw_save) >= self.raw_interval
        if not want_40 and not want_raw:
            return
        try:
            raw = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
        except Exception as exc:
            self.get_logger().warn(f'深度图转换失败: {exc}', throttle_duration_sec=2.0)
            return
        encoding = getattr(msg, 'encoding', '') or ''
        depth_m, depth_40 = preprocess_depth(raw, encoding, self.args.min_depth, self.args.max_depth)
        stamp = stamp_of(msg)
        key = f'{int(round((stamp if stamp > 0 else now) * 1e6))}'

        if want_40:
            self.last_depth_save = now
            rel = f'depth/{key}.npy'
            self.writer.put('npy', rel, depth_40)
            valid = depth_40 > 0.0
            near = (depth_40 > 0.0) & (depth_40 <= self.args.min_depth + 0.10)
            self.writer.put('row', 'depth_index.csv', [
                f'{now:.6f}', f'{stamp:.9f}', rel,
                f'{depth_40.shape[1]}', f'{depth_40.shape[0]}', encoding,
                f'{float(valid.mean()):.4f}', f'{float((depth_40 == 0.0).mean()):.4f}',
                f'{float(near.mean()):.4f}',
                f'{float(depth_40.min()):.3f}', f'{float(np.median(depth_40)):.3f}',
                f'{float(depth_40.mean()):.3f}',
            ])
            self.counts['depth'] += 1

        if want_raw:
            self.last_raw_save = now
            if encoding in ('16UC1', 'mono16') or raw.dtype == np.uint16:
                png = raw
            else:
                png = np.nan_to_num(depth_m, nan=0.0, posinf=0.0, neginf=0.0)
                png = np.clip(png * 1000.0, 0, 65535).astype(np.uint16)
            self.writer.put('png', f'depth_raw/{key}.png', png)
            self.counts['depth_raw'] += 1


def enable_debug_trace(node_name, timeout=30.0):
    """让控制器开始发布 /sru/debug/policy_step（失败不阻塞记录）。"""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            res = subprocess.run(
                ['ros2', 'param', 'set', node_name, 'debug_policy_trace', 'true'],
                capture_output=True, text=True, timeout=5.0)
            if res.returncode == 0 and 'Successful' in res.stdout:
                print(f'[record] 已打开 {node_name} 的 debug_policy_trace')
                return True
        except Exception:
            pass
        time.sleep(2.0)
    print(f'[record] 警告: 未能打开 {node_name} 的 debug_policy_trace；将只能记录 marker/cmd/odom。')
    return False


def write_meta(session_dir, args):
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    try:
        git_head = subprocess.run(
            ['git', '-C', repo_root, 'rev-parse', 'HEAD'],
            capture_output=True, text=True, timeout=3.0).stdout.strip()
        git_dirty = bool(subprocess.run(
            ['git', '-C', repo_root, 'status', '--porcelain'],
            capture_output=True, text=True, timeout=3.0).stdout.strip())
    except Exception:
        git_head, git_dirty = '', None
    meta = {
        'schema': 'sru_single_point_record/1',
        'session': os.path.basename(session_dir),
        'start_time': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'hostname': socket.gethostname(),
        'argv': sys.argv,
        'note': args.note,
        'topics': {
            'odom_world': args.odom_topic,
            'odom_map': None if args.no_map_odom else args.map_odom_topic,
            'imu': args.imu_topic,
            'goal': args.goal_topic,
            'marker': args.marker_topic,
            'cmd': None if args.no_cmd else args.cmd_topic,
            'status': args.status_topic,
            'localization_status': args.localization_status_topic,
            'loc_status': args.loc_status_topic if HAS_LOC_STATUS else None,
            'motion': args.motion_topic,
            'depth': None if args.no_depth else args.depth_topic,
            'camera_info': args.camera_info_topic,
            'policy_trace': args.policy_debug_topic,
        },
        'depth_preprocess': {
            'min_depth': args.min_depth,
            'max_depth': args.max_depth,
            'resize': 'cv2.resize(depth, (64, 40), INTER_LINEAR)',
            'far_value': 0.0,
            'near_nan_value': args.min_depth,
        },
        'depth_hz': args.depth_hz,
        'raw_depth_hz': args.raw_depth_hz,
        'repo_git_head': git_head,
        'repo_git_dirty': git_dirty,
    }
    with open(os.path.join(session_dir, 'meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', default='sru_diagnostics', help='会话根目录（默认 ./sru_diagnostics）')
    parser.add_argument('--note', default='', help='会话备注，写进目录名与 meta.json')
    parser.add_argument('--duration', type=float, default=0.0, help='记录时长 (s)，0 = 直到 Ctrl+C')
    parser.add_argument('--enable-debug', action='store_true',
                        help='启动后自动 ros2 param set 打开控制器的 debug_policy_trace')
    parser.add_argument('--controller-node', default=CONTROLLER_NODE, help='控制器节点名')
    parser.add_argument('--odom-topic', default='/lio/robo/odom')
    parser.add_argument('--map-odom-topic', default='/loc/robo/odom')
    parser.add_argument('--no-map-odom', action='store_true')
    parser.add_argument('--imu-topic', default='/livox/imu')
    parser.add_argument('--cmd-topic', default='/cmd_vel')
    parser.add_argument('--no-cmd', action='store_true')
    parser.add_argument('--goal-topic', default='/goal_pose')
    parser.add_argument('--marker-topic', default='/vis/goal_vector_marker')
    parser.add_argument('--policy-debug-topic', default='/sru/debug/policy_step')
    parser.add_argument('--status-topic', default='/local_planner/status')
    parser.add_argument('--localization-status-topic', default='/localization/status')
    parser.add_argument('--loc-status-topic', default='/loc/status')
    parser.add_argument('--motion-topic', default='/motion_enabled')
    parser.add_argument('--depth-topic', default='/camera/depth/image_rect_raw')
    parser.add_argument('--camera-info-topic', default='/camera/camera/depth/camera_info')
    parser.add_argument('--no-depth', action='store_true')
    parser.add_argument('--depth-hz', type=float, default=30.0,
                        help='保存策略输入 40x64 的频率上限（默认 30 = 相机每帧都存，约 10 KB/帧）')
    parser.add_argument('--raw-depth-hz', type=float, default=0.0,
                        help='保存原始深度 PNG 的频率（0 = 不存；>0 时每秒约 640x480x2 字节）')
    parser.add_argument('--min-depth', type=float, default=0.15)
    parser.add_argument('--max-depth', type=float, default=10.0)
    args = parser.parse_args()

    tag = f'_{args.note}' if args.note else ''
    safe_tag = ''.join(c if (c.isalnum() or c in '-_') else '_' for c in tag)
    session_dir = os.path.join(
        os.path.abspath(args.out),
        'run_' + datetime.datetime.now().strftime('%Y%m%d_%H%M%S') + safe_tag)
    os.makedirs(session_dir, exist_ok=True)

    for name, header in (('odom_world.csv', ODOM_HEADER), ('odom_map.csv', ODOM_HEADER),
                         ('imu.csv', IMU_HEADER), ('cmd.csv', CMD_HEADER),
                         ('target_marker.csv', MARKER_HEADER),
                         ('depth_index.csv', DEPTH_HEADER),
                         ('status.csv', STATUS_HEADER)):
        SessionWriter._write_csv_header(os.path.join(session_dir, name), header)
    for name in ('goals.jsonl', 'policy_steps.jsonl', 'loc_status.jsonl'):
        open(os.path.join(session_dir, name), 'w', encoding='utf-8').close()
    os.makedirs(os.path.join(session_dir, 'depth'), exist_ok=True)

    meta = write_meta(session_dir, args)
    print(f'[record] 会话目录: {session_dir}')
    print(f'[record] 仓库: {meta["repo_git_head"][:10]}{" (dirty)" if meta["repo_git_dirty"] else ""}')

    rclpy.init()
    writer = SessionWriter(session_dir)
    node = SinglePointRecorder(args, writer, session_dir)

    if args.enable_debug:
        threading.Thread(target=enable_debug_trace, args=(args.controller_node,), daemon=True).start()

    t0 = time.time()
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.2)
            if args.duration > 0 and (time.time() - t0) >= args.duration:
                break
    except KeyboardInterrupt:
        pass
    finally:
        counts = dict(node.counts)
        duration = time.time() - t0
        node.destroy_node()
        writer.close()
        rclpy.shutdown()
        summary = {
            'end_time': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'duration_s': round(duration, 2),
            'counts': counts,
            'writer_dropped': writer.dropped,
        }
        with open(os.path.join(session_dir, 'summary.json'), 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f'[record] 完成: {duration:.1f}s  {counts}')
        if writer.dropped:
            print(f'[record] 警告: 写盘队列溢出丢弃 {writer.dropped} 项')
        print(f'[record] 分析: python3 sru_ws/tools/analyze_sru_run.py {session_dir}')


if __name__ == '__main__':
    main()
