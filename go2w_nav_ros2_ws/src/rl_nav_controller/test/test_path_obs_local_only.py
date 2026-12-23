"""Contract tests for the actor-local-only (obs 2596) path observation encoder.

The trained Go2W v1.6 path-aware policy (2026-12-18+ / PPO klstab run) consumes

    obs 2596 = [proprio 12][target_path_local 24][depth 2560]

with six local path points at 0.4/0.8/1.2/2.0/3.0/4.5 m (raw log distance) and no
target_position / global path / distance_to_path. These tests pin that contract and the
corner-preserving path resampling / horizontal projection used by training since 2026-12-18.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PACKAGE_ROOT not in sys.path:
    sys.path.insert(0, PACKAGE_ROOT)

from rl_nav_controller import path_obs  # noqa: E402


def straight_path(length: float = 20.0, n: int = 64) -> np.ndarray:
    p = np.zeros((n, 3))
    p[:, 0] = np.linspace(0.0, length, n)
    return p


def test_actor_local_only_dimensions():
    assert path_obs.PROPRIO_DIM == 12
    assert path_obs.NUM_LOCAL_POINTS == 6
    assert path_obs.LOCAL_PATH_DIM == 24
    assert path_obs.PATH_DIM == 24
    assert path_obs.OBS_DIM == 2596
    assert tuple(path_obs.LOCAL_DISTANCES_M) == (0.4, 0.8, 1.2, 2.0, 3.0, 4.5)


def test_assemble_policy_obs_layout_and_validation():
    proprio = np.arange(12, dtype=np.float64)
    local = np.arange(24, dtype=np.float64) + 100.0
    depth = np.arange(2560, dtype=np.float64) + 200.0
    obs = path_obs.assemble_policy_obs(proprio, local, depth)
    assert obs.shape == (2596,) and obs.dtype == np.float32
    np.testing.assert_allclose(obs[:12], proprio)
    np.testing.assert_allclose(obs[12:36], local)
    np.testing.assert_allclose(obs[36:], depth)
    with pytest.raises(ValueError):
        path_obs.assemble_policy_obs(np.zeros(16), local, depth)
    with pytest.raises(ValueError):
        path_obs.assemble_policy_obs(proprio, np.zeros(20), depth)
    with pytest.raises(ValueError):
        path_obs.assemble_policy_obs(proprio, local, np.zeros(2560 - 1))


def test_encode_local_uses_six_nonuniform_points_and_raw_log_distance():
    dense = straight_path(20.0, n=64)
    cum = path_obs.cumulative_length(dense)
    out = path_obs.encode_local(dense, cum, s_track=1.0).reshape(6, 4)
    np.testing.assert_allclose(out[:, :3], np.tile([1.0, 0.0, 0.0], (6, 1)))
    expected = 1.0 + np.asarray(path_obs.LOCAL_DISTANCES_M)
    np.testing.assert_allclose(out[:, 3], np.log(expected + 1.0), atol=1e-9)


def test_build_path_preserves_corners_and_horizontal_projection():
    raw = np.array(
        [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [4.0, 4.0, 0.0], [5.0, 4.0, 0.4]],
        dtype=np.float64,
    )
    geom = path_obs.build_path(raw, z_offset=0.0)
    # The corner [4, 0, 0] must remain an exact coarse vertex (no corner cutting).
    assert np.min(np.linalg.norm(geom.points_w[:, :2] - [4.0, 0.0], axis=1)) == pytest.approx(0.0)
    # The vertical step at the end is preserved in the dense path.
    assert geom.dense_w[-1, 2] == pytest.approx(0.4)

    # Projection/distance uses horizontal body-frame xy (training since 2026-12-18): a base
    # 0.5 m above a flat path has distance 0, not 0.5.
    lifted = np.array([[0.0, 0.0, 0.5], [10.0, 0.0, 0.5]])
    proj = path_obs.project_to_path(lifted, path_obs.cumulative_length(lifted))
    assert proj.distance == pytest.approx(0.0)
    assert proj.s_glob == pytest.approx(0.0)


def test_builder_emits_24_dim_local_block():
    builder = path_obs.PathObsBuilder(z_offset=0.0)
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    builder.set_path(straight_path(10.0, n=8), pose=(np.zeros(3), identity))
    step = builder.step(np.array([0.5, 0.0, 0.0]), identity)
    assert step.target_path_local.shape == (24,)
    assert step.target_path.shape == (60,)
