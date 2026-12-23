#!/usr/bin/env python3
"""Evaluate the point-cloud door detector offline on a recorded SRU bag (db3).

Reads directly from the sqlite bag (no rosbag2_py / rec.pkl needed):
  /lio/cloud_world, /loc/robo/odom, /tf (map -> world), /global_path

For every cloud frame it runs ``PointCloudDoorDetector.update`` along the
active global path and prints a summary of the detected door states/kinds
plus a per-time table.

Example (with ROS env sourced):
  PYTHONPATH="$PYTHONPATH:$HOME/.local/lib/sru-local-python" \
  /usr/bin/python3 scripts/eval_cloud_door_on_bag.py \
      /tmp/sru_rec_20261223/2026-12-23_095524_sru录制/seg-000/seg-000_0.db3
"""

import argparse
import bisect
import csv
import math
import os
import sqlite3
import sys

import numpy as np

PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PACKAGE_ROOT not in sys.path:
    sys.path.insert(0, PACKAGE_ROOT)

from rl_nav_controller.pointcloud_door_detector import (  # noqa: E402
    DoorDetectorParams,
    PointCloudDoorDetector,
    nearest_progress_on_path,
    transform_points,
)


def quat_to_matrix(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def yaw_from_quat(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def load_bag(db3):
    from rclpy.serialization import deserialize_message
    from nav_msgs.msg import Odometry, Path
    from sensor_msgs.msg import PointCloud2
    from tf2_msgs.msg import TFMessage

    con = sqlite3.connect(db3)
    cur = con.cursor()
    topics = {name: (tid, ttype) for tid, name, ttype in
              cur.execute('select id, name, type from topics').fetchall()}

    def fetch(name, msg_type):
        if name not in topics:
            return []
        tid = topics[name][0]
        rows = cur.execute(
            'select timestamp, data from messages where topic_id=? '
            'order by timestamp', (tid,)).fetchall()
        return [(ts, deserialize_message(data, msg_type)) for ts, data in rows]

    # cloud frames are large: keep timestamps and fetch data lazily per frame
    cloud_times, cloud_data = [], {}
    if '/lio/cloud_world' in topics:
        cid = topics['/lio/cloud_world'][0]
        cloud_times = [r[0] for r in cur.execute(
            'select timestamp from messages where topic_id=? order by timestamp',
            (cid,)).fetchall()]
        cloud_data = {'cur': cur, 'tid': cid}
    odom = fetch('/loc/robo/odom', Odometry)
    tf = fetch('/tf', TFMessage)
    paths = fetch('/global_path', Path)
    return (cloud_times, cloud_data), odom, tf, paths


def prepare(cloud, odom, tf, paths):
    # robot poses
    odom_ts = [t for t, _ in odom]
    odom_pose = []
    for _, m in odom:
        p = m.pose.pose.position
        q = m.pose.pose.orientation
        odom_pose.append((p.x, p.y, p.z, yaw_from_quat((q.w, q.x, q.y, q.z))))

    # map -> world transforms
    tf_ts, tf_mats = [], []
    for ts, m in tf:
        for tr in m.transforms:
            if tr.header.frame_id == 'map' and tr.child_frame_id == 'world':
                R = quat_to_matrix((tr.transform.rotation.w,
                                    tr.transform.rotation.x,
                                    tr.transform.rotation.y,
                                    tr.transform.rotation.z))
                t = np.array([tr.transform.translation.x,
                              tr.transform.translation.y,
                              tr.transform.translation.z])
                tf_ts.append(ts)
                tf_mats.append((R, t))

    # paths (xy arrays + times)
    path_events = []
    for ts, m in paths:
        pts = [(p.pose.position.x, p.pose.position.y) for p in m.poses]
        if pts:
            path_events.append((ts, np.asarray(pts, dtype=np.float64)))
    return odom_ts, odom_pose, tf_ts, tf_mats, path_events


def evaluate(db3, stride=2, verbose=True):
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import PointCloud2
    (cloud_times, cloud_handle), odom, tf, paths = load_bag(db3)
    if not cloud_times:
        raise SystemExit(f'no /lio/cloud_world messages in {db3}')
    odom_ts, odom_pose, tf_ts, tf_mats, path_events = prepare(
        [(t, None) for t in cloud_times], odom, tf, paths)
    if not path_events:
        raise SystemExit(f'no /global_path messages in {db3}')
    cur = cloud_handle['cur']
    ctid = cloud_handle['tid']
    path_ts = [p[0] for p in path_events]

    params = DoorDetectorParams()
    det = PointCloudDoorDetector(params)
    rows = []
    current_path_idx = -1
    current_progress = 0.0
    for ts in cloud_times[::stride]:
        row = cur.execute('select data from messages where topic_id=? and timestamp=?',
                          (ctid, ts)).fetchone()
        if row is None:
            continue
        m = deserialize_message(row[0], PointCloud2)
        # active path
        pi = bisect.bisect_right(path_ts, ts) - 1
        if pi < 0:
            continue
        path_xy = path_events[pi][1]
        if pi != current_path_idx:
            current_path_idx = pi
            det.reset()
            current_progress = 0.0
        # robot pose
        oi = bisect.bisect_right(odom_ts, ts) - 1
        if oi < 0:
            continue
        rx, ry, rz, ryaw = odom_pose[oi]
        current_progress = nearest_progress_on_path(
            path_xy, _cum(path_xy), (rx, ry), current_progress)
        # map <- world transform
        ti = bisect.bisect_right(tf_ts, ts) - 1
        if ti < 0:
            continue
        R, t = tf_mats[ti]
        pts_world = np.frombuffer(m.data, dtype=np.float32)
        step = m.point_step // 4
        pts_world = pts_world.reshape(-1, step)[:, :3].astype(np.float64)
        pts_map = transform_points(pts_world, R, t)
        d = det.update(pts_map, path_xy, current_progress, rz)
        rows.append({
            't': (ts - cloud_times[0]) / 1e9,
            'progress': current_progress,
            'robot_x': rx, 'robot_y': ry, 'yaw_deg': math.degrees(ryaw),
            'state': d.state, 'kind': d.kind,
            'width_m': d.width_m, 'distance_m': d.distance_m,
            'throat_s': d.throat_s, 'center_offset_m': d.center_offset_m,
            'hits': d.hits, 'raw_kind': d.raw_kind, 'raw_width_m': d.raw_width_m,
            'n_points': len(pts_map),
        })
    return rows


def _cum(path_xy):
    from rl_nav_controller.pointcloud_door_detector import cumulative_lengths
    return cumulative_lengths(path_xy)


def summarize(rows, label=''):
    n = len(rows)
    if n == 0:
        print(f'{label}: no frames evaluated')
        return
    from collections import Counter
    states = Counter(r['state'] for r in rows)
    kinds = Counter(r['kind'] for r in rows)
    raw_kinds = Counter(r['raw_kind'] for r in rows)
    print(f'== {label}: frames={n} duration={rows[-1]["t"]:.1f}s')
    print('   filtered state:', dict(states))
    print('   filtered kind :', dict(kinds))
    print('   raw kind      :', dict(raw_kinds))
    # group contiguous filtered detections
    segs = []
    cur = None
    for r in rows:
        key = (r['state'], r['kind'])
        if cur is None or cur['key'] != key:
            cur = {'key': key, 't0': r['t'], 't1': r['t'], 'widths': [],
                   'dists': [], 'throats': [], 'n': 0}
            segs.append(cur)
        cur['t1'] = r['t']
        cur['n'] += 1
        if r['state'] != 'none':
            cur['widths'].append(r['width_m'])
            cur['dists'].append(r['distance_m'])
            cur['throats'].append(r['throat_s'])
    print('   timeline:')
    for s in segs:
        st, kd = s['key']
        if st == 'none':
            print(f'     t={s["t0"]:6.1f}-{s["t1"]:6.1f}s  none ({s["n"]})')
        else:
            w = np.median(s['widths'])
            dist = np.median(s['dists'])
            th = np.median(s['throats'])
            print(f'     t={s["t0"]:6.1f}-{s["t1"]:6.1f}s  {st:7s} {kd:6s} '
                  f'width={w:.2f}m distance={dist:.2f}m throat_s={th:.2f} ({s["n"]})')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('db3', nargs='+')
    ap.add_argument('--stride', type=int, default=2)
    ap.add_argument('--csv', default=None)
    args = ap.parse_args()
    for db3 in args.db3:
        rows = evaluate(db3, stride=args.stride)
        summarize(rows, os.path.basename(os.path.dirname(os.path.dirname(db3))))
        if args.csv:
            out = args.csv + '_' + os.path.basename(os.path.dirname(os.path.dirname(db3))) + '.csv'
            keys = list(rows[0].keys())
            with open(out, 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                w.writerows(rows)
            print('   wrote', out)


if __name__ == '__main__':
    main()
