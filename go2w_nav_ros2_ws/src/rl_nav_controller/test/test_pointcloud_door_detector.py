"""Unit tests for the point-cloud door detector (no ROS or model required)."""

import math
import os
import sys

import numpy as np

PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PACKAGE_ROOT not in sys.path:
    sys.path.insert(0, PACKAGE_ROOT)

from rl_nav_controller.pointcloud_door_detector import (  # noqa: E402
    DoorDetectorParams,
    PointCloudDoorDetector,
    classify_profile,
    cumulative_lengths,
    extract_clearance_profile,
    nearest_progress_on_path,
    sample_path,
)


def straight_path(length=12.0, step=0.25):
    xs = np.arange(0.0, length + 1e-9, step)
    return np.stack([xs, np.zeros_like(xs)], axis=1)


def wall(x0, x1, y, z=0.8, step=0.04):
    xs = np.arange(x0, x1 + 1e-9, step)
    return np.stack([xs, np.full_like(xs, y), np.full_like(xs, z)], axis=1)


def jamb(x, half_width, z=0.8):
    """Two short wall segments forming a door frame at longitudinal x."""
    return np.vstack([wall(x - 0.05, x + 0.05, half_width, z),
                      wall(x - 0.05, x + 0.05, -half_width, z)])


def run_classify(cloud, progress=0.0, path=None):
    params = DoorDetectorParams()
    path = straight_path() if path is None else path
    cum = cumulative_lengths(path)
    profile = extract_clearance_profile(cloud, path, cum, progress, 0.0,
                                        params)
    return classify_profile(profile, progress, params), profile


def test_no_points_means_no_door():
    res, prof = run_classify(np.zeros((0, 3)))
    assert res['kind'] == 'none'
    assert np.allclose(prof['width'], 2.0 * DoorDetectorParams().lat_max)


def test_open_space_no_door():
    cloud = wall(0.0, 12.0, 4.0)  # obstacle outside lat_max
    res, _ = run_classify(cloud)
    assert res['kind'] == 'none'


def test_narrow_corridor_is_not_a_door():
    # Continuous 1.6 m wide corridor: width stays ~1.6 m for the whole
    # look-ahead, so it must NOT be classified as a door throat.
    cloud = np.vstack([wall(0.0, 12.0, 0.8), wall(0.0, 12.0, -0.8)])
    res, prof = run_classify(cloud)
    assert res['kind'] == 'none'
    assert np.nanmedian(prof['width'][1:8]) < 2.0


def test_narrow_door_detected():
    cloud = jamb(2.0, 0.65)
    res, _ = run_classify(cloud)
    assert res['kind'] == 'narrow'
    assert abs(res['width_m'] - 1.3) < 0.15
    assert abs(res['distance_m'] - 1.8) < 0.25
    assert abs(res['center_offset_m']) < 0.1


def test_wide_door_detected():
    cloud = jamb(2.0, 0.8)
    res, _ = run_classify(cloud)
    assert res['kind'] == 'wide'
    assert abs(res['width_m'] - 1.6) < 0.15


def test_off_center_opening_rejected():
    # Opening 2.1 m left / 0.2 m right: center offset 0.95 m > tolerance.
    cloud = np.vstack([wall(1.95, 2.05, 2.1), wall(1.95, 2.05, -0.2)])
    res, _ = run_classify(cloud)
    assert res['kind'] == 'none'


def test_blocked_path_rejected():
    # Obstacle spanning the path centerline at x=2.0.
    ys = np.arange(-0.3, 0.3 + 1e-9, 0.03)
    xs = np.full_like(ys, 2.0)
    cloud = np.stack([xs, ys, np.full_like(ys, 0.8)], axis=1)
    res, prof = run_classify(cloud)
    assert prof['blocked'].any()
    assert res['kind'] == 'none'


def test_path_sampling_and_projection():
    path = np.array([[0.0, 0.0], [5.0, 0.0], [5.0, 5.0]])
    cum = cumulative_lengths(path)
    assert abs(cum[-1] - 10.0) < 1e-9
    pos, tan = sample_path(path, cum, 7.0)
    assert np.allclose(pos, [5.0, 2.0])
    assert np.allclose(tan, [0.0, 1.0])
    prog = nearest_progress_on_path(path, cum, [5.2, 2.0], prev_progress=6.8)
    assert abs(prog - 7.0) < 0.15


def test_temporal_latch_and_release():
    path = straight_path()
    params = DoorDetectorParams()
    det = PointCloudDoorDetector(params)
    cloud = jamb(2.0, 0.65)
    throat = None
    # First frames: door appears ahead after min_hits.
    states = []
    for _ in range(params.history_window):
        d = det.update(cloud, path, progress_s=0.0, robot_z=0.0)
        states.append(d)
    last = states[-1]
    assert last.state == 'ahead'
    assert last.kind == 'narrow'
    assert abs(last.width_m - 1.3) < 0.15
    throat = last.throat_s
    assert abs(throat - 1.9) < 0.3

    # Drive up to the throat: stays 'ahead' then switches to 'passing'.
    d = det.update(cloud, path, progress_s=throat - 0.05, robot_z=0.0)
    assert d.state in ('ahead', 'passing')

    # Keep going past the jamb cloud: latch releases after latch_past_distance.
    det.update(np.zeros((0, 3)), path, progress_s=throat + 0.2, robot_z=0.0)
    assert det._latched_kind == 'narrow'
    d = det.update(np.zeros((0, 3)), path,
                   progress_s=throat + params.latch_past_distance + 0.1,
                   robot_z=0.0)
    assert d.state == 'none' and d.kind == 'none'


def test_controller_lookahead_override_behind_feature_flag():
    """_apply_cloud_door_lookahead replaces the carrot only when a door is latched."""
    import time
    import types
    import pytest

    pytest.importorskip('rclpy')
    try:
        from rl_nav_controller.rl_nav_controller_adaptive import NavigationPolicyNode
    except Exception:
        pytest.skip('controller dependencies (rclpy/cv_bridge/tf2) unavailable')

    path_pts = [np.array([0.0, 0.0, 0.0]), np.array([12.0, 0.0, 0.0])]

    def make_stub():
        stub = types.SimpleNamespace()
        stub.path_tracker = types.SimpleNamespace(
            points=path_pts, current_progress=0.0, frame_id='map',
            get_lookahead_point=lambda lookahead_dist: (
                np.array([float(lookahead_dist), 0.0, 0.0]), 0.0))
        stub.lookahead_min = 0.4
        stub.cloud_door_lookahead = 0.5
        stub.robot_pos_w = [0.0, 0.0, 0.0]
        stub.target_pos_w = None
        stub.target_yaw_w = None
        stub.cloud_door_detector = PointCloudDoorDetector(DoorDetectorParams())
        stub._cloud_door_points_map = jamb(2.0, 0.65)
        stub._cloud_door_rx_time = time.time()
        return stub

    stub = make_stub()
    info = {}
    # Not enough evidence yet: no override.
    NavigationPolicyNode._apply_cloud_door_lookahead(stub, info, None)
    assert info['cloud_door_override'] is False
    assert stub.target_pos_w is None
    for _ in range(DoorDetectorParams().min_hits + 1):
        info = {}
        NavigationPolicyNode._apply_cloud_door_lookahead(stub, info, None)
    assert info['cloud_door_state'] == 'ahead'
    assert info['cloud_door_kind'] == 'narrow'
    assert info['cloud_door_override'] is True
    assert abs(info['lookahead'] - 0.5) < 1e-9
    assert np.allclose(stub.target_pos_w, [0.5, 0.0, 0.0])

    # Stale cloud must not override.
    stub2 = make_stub()
    stub2._cloud_door_rx_time = time.time() - 5.0
    info2 = {}
    NavigationPolicyNode._apply_cloud_door_lookahead(stub2, info2, None)
    assert 'cloud_door_override' not in info2
    assert stub2.target_pos_w is None


def test_stairs_node_applies_cloud_door_override_before_publish():
    """The stairs node duplicates the adaptive lookahead loop; it must also apply
    the cloud door override (and log its state) like the adaptive node does."""
    import ast

    path = os.path.join(PACKAGE_ROOT, 'rl_nav_controller',
                        'rl_nav_controller_stairs.py')
    with open(path, encoding='utf-8') as f:
        src = f.read()
    tree = ast.parse(src)
    stairs_cls = next(n for n in tree.body
                      if isinstance(n, ast.ClassDef)
                      and n.name == 'StairsNavigationPolicyNode')
    fn = next(n for n in stairs_cls.body
              if isinstance(n, ast.FunctionDef) and n.name == 'generate_cmd_vel')
    body_src = ast.get_source_segment(src, fn)
    apply_idx = body_src.index('_apply_cloud_door_lookahead(')
    pub_idx = body_src.index('_publish_adaptive_debug(debug_info)')
    assert apply_idx < pub_idx
    assert 'cloud_door_state' in body_src
    assert 'override=' in body_src
