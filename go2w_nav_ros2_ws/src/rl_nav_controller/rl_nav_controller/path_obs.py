"""Path observation encoder for the Go2W path-aware v1.6 local-only navigation policy.

Pure NumPy: no ROS, no torch, no Isaac Sim. Copy this file next to a ROS 2 node and it works.
It reproduces, element for element, the path-derived observation terms the policy was trained
on (2026-12-18 contract, actor-local-only layout, `GO2W_ACTOR_LOCAL_ONLY=1`):

    policy obs = [proprio 12 | target_path_local 24 | depth 2560]   (total 2596)
    proprio 12 = [base_lin_vel 3 | base_ang_vel 3 | projected_gravity 3 | last_action 3]
    target_path_local 24 = 6 local points at 0.4/0.8/1.2/2.0/3.0/4.5 m from `s_track`
                           (base frame, unit xyz + raw log(d + 1))

The actor has **no target_position** and **no global 15-point path** (both were removed from the
actor observation on 2026-12-18); the critic keeps them during training only. `distance_to_path`
is likewise not an observation; `PathStep.distance_to_path` is still computed as a diagnostic.

The authority for every number here is the simulation code (do not change one side alone):

    sru-navigation-sim/isaaclab_nav_task/navigation/mdp/navigation/path_generator.py
        `MultiPath._v2_path_metrics`  -- horizontal-xy projection, `s_glob`, the `s_track` ratchet
        `MultiPath.get_path_local`    -- the local window and its encoding
        `GlobalPath.resample_path_preserving_vertices` -- corner-preserving 15/64 resampling
        `GlobalPath.build_dense_path` -- the 64-point dense path
    sru-navigation-sim/isaaclab_nav_task/navigation/config/path_aware.py
        `ACTOR_LOCAL_DISTANCES_M`     -- (0.4, 0.8, 1.2, 2.0, 3.0, 4.5)
    docs/specs/architecture.md sections 4.6 and 5.4

Conventions that are easy to get wrong:

* Frames: everything path-related is expressed in the **base_link** frame -- not `base_footprint`.
  The transform uses the full 3D orientation (roll and pitch included), not yaw only.
* Height: in training the path lies ``z = terrain surface + 0.5 m``. Feed the planner path in
  world metres with the same offset (``build_path`` adds ``Z_OFFSET_M``; the node passes the
  remaining delta after the planner's own lift).
* Normalisation: the local block keeps the raw ``log(d + 1)`` (the points double as the image
  attention's near/far query tokens, which share the raw goal-command distance slot layout).
* The dense path is built by resampling the **15-point coarse path** with the corner-preserving
  vertex resampler (same as training since 2026-12-18), not by arc-length resampling the raw
  planner polyline and not by cutting corners. The deployment planner has no PRM, so when more
  than 15 vertices arrive the least-deviating ones are dropped without a passability check.
* ``s_track`` is a metre-based tracker that follows the projection at no more than
  ``SYNC_RATE`` m per control step (5 Hz). Projection and `distance_to_path` are computed on
  horizontal body-frame xy while arc length stays 3D (training since 2026-12-18). The step order
  matters: update ``s_track`` first, then encode the local window from the updated value (same as
  `ManagerBasedRLEnv.step`).
* The simulation's "jump over an infeasible segment" exception in the ratchet exists for the
  training categories whose path is deliberately blocked. The deployment contract is "every
  planned segment is optimal and passable", so it is intentionally not reproduced here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

__all__ = [
    "NUM_COARSE_POINTS",
    "NUM_DENSE_POINTS",
    "NUM_LOCAL_POINTS",
    "LOCAL_DISTANCES_M",
    "LOCAL_HORIZON_M",
    "LOCAL_INCLUDE_START",
    "LOCAL_RAW_LOG_DISTANCE",
    "Z_OFFSET_M",
    "SYNC_RATE",
    "PROPRIO_DIM",
    "DEPTH_FEATURES",
    "GLOBAL_PATH_DIM",
    "LOCAL_PATH_DIM",
    "PATH_DIM",
    "OBS_DIM",
    "PathGeometry",
    "Projection",
    "PathStep",
    "PathObsBuilder",
    "world_to_base",
    "resample_polyline",
    "resample_preserving_vertices",
    "cumulative_length",
    "build_path",
    "project_to_path",
    "advance_s_track",
    "encode_points",
    "encode_global",
    "encode_local",
    "goal_vector",
    "assemble_policy_obs",
]

# --- dimensions (must match navigation_env_cfg.py / rsl_rl_cfg.py) -----------------------------
NUM_COARSE_POINTS = 15  # dense-path geometry denominator (actor does not observe it)
NUM_DENSE_POINTS = 64
LOCAL_DISTANCES_M = (0.4, 0.8, 1.2, 2.0, 3.0, 4.5)  # ACTOR_LOCAL_DISTANCES_M
LOCAL_HORIZON_M = max(LOCAL_DISTANCES_M)  # 4.5 m
NUM_LOCAL_POINTS = len(LOCAL_DISTANCES_M)  # 6
LOCAL_INCLUDE_START = False
LOCAL_RAW_LOG_DISTANCE = True
"""The local block keeps raw ``log(1 + d)`` instead of normalising by the row's max."""
Z_OFFSET_M = 0.5

# --- progress tracker ---------------------------------------------------------------------------
SYNC_RATE = 1.0
"""Max distance (m) `s_track` may follow the projection in one control step (5 Hz)."""

PATH_FEATURES_PER_POINT = 4
GLOBAL_PATH_DIM = NUM_COARSE_POINTS * PATH_FEATURES_PER_POINT  # 60 (diagnostic only; critic/legacy)
LOCAL_PATH_DIM = NUM_LOCAL_POINTS * PATH_FEATURES_PER_POINT  # 24
PATH_DIM = LOCAL_PATH_DIM  # 24 -- the actor observation no longer carries the global path
PROPRIO_DIM = 12  # 3 lin vel + 3 ang vel + 3 gravity + 3 last action (no target_position)
DEPTH_FEATURES = 64 * 5 * 8  # 2560 = VAE encoder output, flattened
OBS_DIM = PROPRIO_DIM + PATH_DIM + DEPTH_FEATURES  # 2596

_EPS = 1e-9


# ==============================================================================================
# Rigid transforms
# ==============================================================================================


def _quat_rotate(points: np.ndarray, quat: np.ndarray) -> np.ndarray:
    """Rotate `(N, 3)` points by the unit quaternion `quat` (w, x, y, z).

    Same algebra as ``isaaclab.utils.math.quat_rotate`` (and the stub in
    ``sru-navigation-sim/tests/test_path_generator.py``).
    """
    w, x, y, z = quat
    qvec = np.array([x, y, z], dtype=np.float64)
    uv = np.cross(qvec, points)
    uuv = np.cross(qvec, uv)
    return points + 2.0 * (w * uv + uuv)


def world_to_base(points: np.ndarray, position: np.ndarray, orientation: np.ndarray) -> np.ndarray:
    """Express world-frame points in the robot's base_link frame.

    Equivalent to ``transform_points(points, *subtract_frame_transforms(position, orientation))``
    in IsaacLab: rotate by the inverse quaternion, then translate by the inverse position.

    Args:
        points: ``(N, 3)`` or ``(3,)`` world-frame points (metres).
        position: ``(3,)`` robot base position in world.
        orientation: ``(4,)`` robot base orientation, quaternion ``(w, x, y, z)``.

    Returns:
        ``(N, 3)`` points in the base frame.
    """
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    t = np.asarray(position, dtype=np.float64).reshape(3)
    q = np.asarray(orientation, dtype=np.float64).reshape(4)
    q_norm = np.linalg.norm(q)
    if q_norm < _EPS:
        raise ValueError("orientation must be a non-zero quaternion")
    q = q / q_norm
    q_inv = np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)
    return _quat_rotate(p - t, q_inv)


# ==============================================================================================
# Path geometry
# ==============================================================================================


def cumulative_length(points: np.ndarray) -> np.ndarray:
    """Cumulative arc length (metres) along a polyline, starting at 0."""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(p) < 2:
        return np.zeros(len(p), dtype=np.float64)
    seg = np.linalg.norm(np.diff(p, axis=0), axis=-1)
    return np.concatenate([[0.0], np.cumsum(seg)])


def resample_polyline(points: np.ndarray, num_points: int) -> np.ndarray:
    """Resample a polyline to `num_points`, evenly spaced by arc length.

    Verbatim port of ``GlobalPath.resample_path`` (including its endpoint handling): the
    result always starts at ``points[0]`` and ends at ``points[-1]``.
    """
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if num_points < 2:
        raise ValueError("num_points must be >= 2")
    if len(p) == 1:
        return np.repeat(p, num_points, axis=0)

    dist = cumulative_length(p)
    total = float(dist[-1])
    if total <= _EPS:
        return np.repeat(p[:1], num_points, axis=0)

    sample = np.linspace(0.0, total, num_points)
    idx = np.searchsorted(dist, sample)  # left, like torch.searchsorted's default
    idx0 = np.clip(idx - 1, 0, len(p) - 1)
    idx1 = np.clip(idx, 0, len(p) - 1)
    denom = dist[idx1] - dist[idx0]
    t = np.where(denom > _EPS, (sample - dist[idx0]) / np.maximum(denom, _EPS), 0.0)
    t = np.clip(t, 0.0, 1.0)[:, None]
    return (1.0 - t) * p[idx0] + t * p[idx1]


def resample_preserving_vertices(points: np.ndarray, num_points: int) -> np.ndarray:
    """Resample a polyline to `num_points` while keeping its corner vertices.

    Port of ``GlobalPath.resample_path_preserving_vertices`` (2026-12-18): consecutive duplicate
    xy points are dropped, excess vertices are removed smallest-deviation first, and the remaining
    segments are subdivided proportionally to their horizontal length. The deployment side has no
    PRM free-space map, so it cannot check whether a vertex shortcut stays passable; it always
    removes the smallest-deviation vertex when there are more than `num_points` vertices.
    """
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if int(num_points) < 2:
        raise ValueError("num_points must be >= 2")
    pts_list = [p[0]]
    for point in p[1:]:
        if np.linalg.norm(point[:2] - pts_list[-1][:2]) > _EPS:
            pts_list.append(point)
    pts = np.asarray(pts_list, dtype=np.float64)
    if len(pts) == 1:
        return np.repeat(pts, int(num_points), axis=0)
    while len(pts) > int(num_points):
        best_i = None
        best_dev = None
        for i in range(1, len(pts) - 1):
            ab = pts[i + 1, :2] - pts[i - 1, :2]
            l2 = float(ab @ ab)
            if l2 < 1e-12:
                dev = float(np.linalg.norm(pts[i, :2] - pts[i - 1, :2]))
            else:
                t = float(np.clip((pts[i, :2] - pts[i - 1, :2]) @ ab / l2, 0.0, 1.0))
                dev = float(np.linalg.norm(pts[i, :2] - (pts[i - 1, :2] + t * ab)))
            if best_dev is None or dev < best_dev:
                best_dev = dev
                best_i = i
        if best_i is None:
            return resample_polyline(pts, int(num_points))
        pts = np.delete(pts, best_i, axis=0)
    n_extra = int(num_points) - len(pts)
    seg_len = np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=-1)
    counts = np.ones(len(seg_len), dtype=np.int64)
    if n_extra > 0 and len(seg_len) > 0 and seg_len.sum() > 0:
        add = n_extra * seg_len / seg_len.sum()
        base = np.floor(add).astype(np.int64)
        rem = int(n_extra - base.sum())
        if rem > 0:
            order = np.argsort(-(add - base))
            base[order[:rem]] += 1
        counts += base
    out = [pts[0]]
    for seg_i, n_sub in enumerate(counts.tolist()):
        a = pts[seg_i]
        b = pts[seg_i + 1]
        for k in range(1, n_sub + 1):
            t = k / float(n_sub)
            out.append((1.0 - t) * a + t * b)
    out = np.asarray(out, dtype=np.float64)
    if out.shape[0] != int(num_points):
        return resample_polyline(pts, int(num_points))
    return out


def _sanitize_path(points: np.ndarray) -> np.ndarray:
    """Validate a planner path and drop duplicate consecutive points."""
    p = np.asarray(points, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError(f"path must have shape (N, 3), got {p.shape}")
    if len(p) < 2:
        raise ValueError("path needs at least two points")
    if not np.isfinite(p).all():
        raise ValueError("path contains non-finite values")
    keep = np.concatenate([[True], np.linalg.norm(np.diff(p, axis=0), axis=-1) > _EPS])
    p = p[keep]
    if len(p) < 2:
        raise ValueError("path degenerates to a single point after removing duplicates")
    return p


@dataclass(frozen=True)
class PathGeometry:
    """A latched route: the 15 coarse points, the 64 dense points, and their arc lengths."""

    points_w: np.ndarray
    """``(15, 3)`` coarse path in world metres (z offset already applied)."""

    dense_w: np.ndarray
    """``(64, 3)`` dense path in world metres -- the coarse path resampled again."""

    cum_coarse: np.ndarray
    """``(15,)`` cumulative arc length of the coarse path."""

    cum_dense: np.ndarray
    """``(64,)`` cumulative arc length of the dense path."""

    @property
    def length(self) -> float:
        """Total route length in metres."""
        return float(self.cum_coarse[-1])

    def to_base(self, position_w: np.ndarray, orientation_w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Both paths in the current base frame: ``(coarse (15,3), dense (64,3))``."""
        return (
            world_to_base(self.points_w, position_w, orientation_w),
            world_to_base(self.dense_w, position_w, orientation_w),
        )


def build_path(
    points_w: np.ndarray,
    z_offset: float = Z_OFFSET_M,
    num_coarse: int = NUM_COARSE_POINTS,
    num_dense: int = NUM_DENSE_POINTS,
) -> PathGeometry:
    """Turn a planner path into the geometry the policy observes.

    Steps (mirroring the simulation):
      1. validate the path and drop repeated points;
      2. add ``z_offset`` to every z (training paths sit 0.5 m above the terrain surface);
      3. resample to 15 coarse points with corner vertices preserved;
      4. resample **the 15 coarse points** to 64 dense points with vertices preserved.

    Args:
        points_w: ``(N, 3)`` planner path in world metres, ordered from the task start to the
            goal. The planner's z is expected at the terrain surface.
        z_offset: Height added to every point; keep the training value (0.5 m) unless the
            planner already emits a raised path (then pass 0.0).
        num_coarse: Number of coarse points (15).
        num_dense: Number of dense points (64).

    Returns:
        A `PathGeometry`.
    """
    raw = _sanitize_path(points_w)
    lifted = raw + np.array([0.0, 0.0, float(z_offset)], dtype=np.float64)
    coarse = resample_preserving_vertices(lifted, num_coarse)
    dense = resample_preserving_vertices(coarse, num_dense)
    return PathGeometry(
        points_w=coarse,
        dense_w=dense,
        cum_coarse=cumulative_length(coarse),
        cum_dense=cumulative_length(dense),
    )


# ==============================================================================================
# Projection and the s_track ratchet
# ==============================================================================================


@dataclass(frozen=True)
class Projection:
    """Result of projecting the base origin onto the coarse path."""

    s_glob: float
    """Arc length (m) of the closest point on the coarse polyline."""

    distance: float
    """Horizontal (xy) distance (m) from the base origin to that closest point - diagnostic only."""

    closest_point: np.ndarray
    """``(3,)`` closest point, in the base frame."""


def project_to_path(coarse_base: np.ndarray, cum_coarse: np.ndarray) -> Projection:
    """Project the base origin onto the coarse polyline (``MultiPath._v2_path_metrics`` math).

    Matching training since 2026-12-18, the projection parameter and distance use horizontal
    body-frame xy, while ``s_glob`` advances along the 3D arc length (``cum_coarse``).
    Segment lengths get the same ``+1e-9`` as the simulation, and ``t`` is clamped to the
    segment, so a robot past either end measures to the endpoint.
    """
    p = np.asarray(coarse_base, dtype=np.float64).reshape(-1, 3)
    if len(p) < 2:
        raise ValueError("coarse path needs at least two points")
    cum = np.asarray(cum_coarse, dtype=np.float64).reshape(-1)
    if cum.shape[0] != p.shape[0]:
        raise ValueError("cum_coarse must have one entry per point")

    a = p[:-1]
    seg = p[1:] - a
    seg_len = np.linalg.norm(seg, axis=-1) + _EPS
    a_xy = a[:, :2]
    seg_xy = seg[:, :2]
    seg_xy_sq = np.sum(seg_xy * seg_xy, axis=-1) + _EPS
    t = -(np.sum(a_xy * seg_xy, axis=-1)) / seg_xy_sq
    t = np.clip(t, 0.0, 1.0)
    proj_xy = a_xy + t[:, None] * seg_xy
    dist = np.linalg.norm(proj_xy, axis=-1)

    best = int(np.argmin(dist))
    s_glob = float(cum[best] + t[best] * seg_len[best])
    return Projection(
        s_glob=s_glob, distance=float(dist[best]), closest_point=(a[best] + t[best] * seg[best]).copy()
    )


def advance_s_track(s_track: float, s_glob: float, rate: float = SYNC_RATE) -> float:
    """Move `s_track` toward the projection by at most `rate` metres.

    The simulation's exception for jumps over infeasible segments is not reproduced: a deployed
    planner path is passable, so the rate limit always applies.
    """
    return float(s_track + np.clip(s_glob - s_track, -rate, rate))


# ==============================================================================================
# Encoding
# ==============================================================================================


def encode_points(points_base: np.ndarray) -> np.ndarray:
    """Encode ``(N, 3)`` base-frame points as ``(N, 4)``: unit xyz + row-normalised log distance.

    ``d = |p| + 1e-9``; ``xyz = p / d``; ``l = log(d + 1) / max_j log(d_j + 1)``.
    """
    p = np.asarray(points_base, dtype=np.float64).reshape(-1, 3)
    d = np.linalg.norm(p, axis=-1, keepdims=True) + _EPS
    directions = p / d
    log_distance = np.log(d + 1.0)
    max_log = np.maximum(np.max(log_distance, axis=0, keepdims=True), _EPS)
    return np.concatenate([directions, log_distance / max_log], axis=-1)


def encode_global(coarse_base: np.ndarray) -> np.ndarray:
    """Flatten the 15 coarse points to the 60-dim `target_path` observation."""
    return encode_points(coarse_base).reshape(-1)


def encode_local(
    dense_base: np.ndarray,
    cum_dense: np.ndarray,
    s_track: float,
    horizon_m: float = LOCAL_HORIZON_M,
    num_points: int = NUM_LOCAL_POINTS,
    include_start: bool = LOCAL_INCLUDE_START,
    raw_log_distance: bool = LOCAL_RAW_LOG_DISTANCE,
    distances_m: Optional[Sequence[float]] = LOCAL_DISTANCES_M,
) -> np.ndarray:
    """Flatten the local path window from `s_track` to the local observation block.

    Actor-local-only contract (``MultiPath.get_path_local`` with explicit offsets):

    * when `distances_m` is given (default ``(0.4, 0.8, 1.2, 2.0, 3.0, 4.5)``), targets are
      ``s_track + distances_m[i]``; otherwise uniform ``s_track + (i+1) * horizon_m / num_points``.
      The point on the robot is deliberately excluded: its direction is degenerate (straight up
      on a flat path) and it is the image attention's near/far query;
    * the distance slot is the **raw** ``log(1 + d)``, not normalised by the row's largest value --
      the query token shares the raw distance slot layout of the training goal vector;
    * past the end the samples collapse onto the last dense point, as in the simulation.
    """
    dense = np.asarray(dense_base, dtype=np.float64).reshape(-1, 3)
    cum = np.asarray(cum_dense, dtype=np.float64).reshape(-1)
    if cum.shape[0] != dense.shape[0]:
        raise ValueError("cum_dense must have one entry per dense point")
    if len(dense) < 2:
        raise ValueError("dense path needs at least two points")
    if distances_m is not None and len(distances_m) > 0:
        offsets = np.asarray(list(distances_m), dtype=np.float64)
        if np.any(offsets <= 0.0):
            raise ValueError("local path distances must be positive")
        targets = float(s_track) + offsets
    else:
        if int(num_points) < 1:
            raise ValueError("num_points must be >= 1")
        if include_start:
            fraction = np.linspace(0.0, 1.0, int(num_points))
        else:
            fraction = np.arange(1, int(num_points) + 1, dtype=np.float64) / float(num_points)
        targets = float(s_track) + fraction * float(horizon_m)

    idx = np.searchsorted(cum, targets)
    idx = np.clip(idx, 1, len(dense) - 1)
    i0 = idx - 1
    i1 = idx
    c0 = cum[i0]
    c1 = cum[i1]
    w = np.clip((targets - c0) / np.maximum(c1 - c0, _EPS), 0.0, 1.0)[:, None]
    sampled = dense[i0] + w * (dense[i1] - dense[i0])

    distance = np.linalg.norm(sampled, axis=-1, keepdims=True) + _EPS
    directions = sampled / distance
    log_distance = np.log(distance + 1.0)
    if raw_log_distance:
        distance_feature = log_distance
    else:
        max_log = np.maximum(np.max(log_distance, axis=0, keepdims=True), _EPS)
        distance_feature = log_distance / max_log
    return np.concatenate([directions, distance_feature], axis=-1).reshape(-1)


def goal_vector(goal_w: np.ndarray, position_w: np.ndarray, orientation_w: np.ndarray) -> np.ndarray:
    """The 4-dim `target_position`: body-frame unit direction + ``log(d + 1)``.

    Kept for diagnostics/legacy code only: the current actor observation has no `target_position`
    (removed 2026-12-18); only the training-time critic still consumes it.
    """
    goal = np.asarray(goal_w, dtype=np.float64).reshape(1, 3)
    body = world_to_base(goal, position_w, orientation_w)[0]
    distance = float(np.linalg.norm(body))
    direction = body / max(distance, 1e-6)
    return np.concatenate([direction, [np.log(distance + 1.0)]])


def assemble_policy_obs(
    proprio: np.ndarray,
    target_path_local: np.ndarray,
    depth_image: np.ndarray,
) -> np.ndarray:
    """Concatenate the actor observation exactly as `ActorCriticSRU` slices it.

    Layout (actor-local-only, 2026-12-18)::

        [proprio 12][target_path_local 24][depth 2560]   = 2596

    The 12 proprio values are ``[lin_vel 3][ang_vel 3][projected_gravity 3][last_action 3]``;
    there is no `target_position` and no global `target_path`, and `distance_to_path` is not part
    of the observation. `target_path_local` is the 6-point 0.4-4.5 m block (24 values).
    """
    proprio = np.asarray(proprio, dtype=np.float64).reshape(-1)
    target_path_local = np.asarray(target_path_local, dtype=np.float64).reshape(-1)
    depth_image = np.asarray(depth_image, dtype=np.float64).reshape(-1)

    checks = [
        ("proprio", proprio, PROPRIO_DIM),
        ("target_path_local", target_path_local, LOCAL_PATH_DIM),
        ("depth_image", depth_image, DEPTH_FEATURES),
    ]
    for name, value, expected in checks:
        if value.size != expected:
            raise ValueError(f"{name} must have {expected} values, got {value.size}")

    obs = np.concatenate([proprio, target_path_local, depth_image])
    assert obs.size == OBS_DIM, f"observation must have {OBS_DIM} values, got {obs.size}"
    return obs.astype(np.float32)


# ==============================================================================================
# Convenience state holder for the ROS node
# ==============================================================================================


@dataclass(frozen=True)
class PathStep:
    """Everything a control tick derives from the latched path."""

    s_track: float
    """Tracker position after this step's ratchet (m along the route)."""

    distance_to_path: float
    """Horizontal (xy) distance (m) from the base to the closest point on the path -
    **diagnostic only**, not part of the policy observation."""

    target_path: np.ndarray
    """``(60,)`` global path observation (diagnostic only; not fed to the actor)."""

    target_path_local: np.ndarray
    """``(24,)`` local path observation: 6 points at 0.4-4.5 m, raw log distance."""


class PathObsBuilder:
    """Latch one route per task segment and produce its per-tick path observations.

    Usage::

        builder = PathObsBuilder()
        builder.set_path(planner_path_world, pose=(pos_w, quat_w))   # on a new segment
        while running:
            step = builder.step(pos_w, quat_w)                       # exactly once per 5 Hz tick
            obs = assemble_policy_obs(proprio12, step.target_path_local, depth2560)

    `step` mutates the tracker, so call it **once** per control step (the simulation's
    `get_all_path_metrics` has the same non-idempotent contract).
    """

    def __init__(
        self,
        z_offset: float = Z_OFFSET_M,
        horizon_m: float = LOCAL_HORIZON_M,
        num_coarse: int = NUM_COARSE_POINTS,
        num_local: int = NUM_LOCAL_POINTS,
        num_dense: int = NUM_DENSE_POINTS,
        sync_rate: float = SYNC_RATE,
        include_start: bool = LOCAL_INCLUDE_START,
        raw_log_distance: bool = LOCAL_RAW_LOG_DISTANCE,
        distances_m: Optional[Sequence[float]] = LOCAL_DISTANCES_M,
    ) -> None:
        self.z_offset = float(z_offset)
        self.horizon_m = float(horizon_m)
        self.num_coarse = int(num_coarse)
        self.num_local = int(num_local)
        self.num_dense = int(num_dense)
        self.sync_rate = float(sync_rate)
        self.include_start = bool(include_start)
        self.raw_log_distance = bool(raw_log_distance)
        self.distances_m = None if distances_m is None else tuple(float(d) for d in distances_m)
        self.geometry: Optional[PathGeometry] = None
        self.s_track = 0.0

    @property
    def has_path(self) -> bool:
        return self.geometry is not None

    def set_path(
        self,
        points_w: np.ndarray,
        pose: Optional[tuple[np.ndarray, np.ndarray]] = None,
    ) -> PathGeometry:
        """Latch a new route.

        The simulation always starts an episode with ``s_track = 0`` because the robot spawns on
        the first path point. A deployed planner may emit a path that starts behind the robot
        (the mission's A point), so pass the current ``(position_w, orientation_w)`` and the
        tracker is initialised from the first projection instead -- otherwise the local window
        would show the road behind the robot for several seconds.
        """
        geom = build_path(
            points_w, z_offset=self.z_offset, num_coarse=self.num_coarse, num_dense=self.num_dense
        )
        self.geometry = geom
        if pose is None:
            self.s_track = 0.0
        else:
            self.s_track = self.realign(pose[0], pose[1])
        return geom

    def reset(self) -> None:
        """Forget the tracker position but keep the latched route (e.g. after a pause)."""
        self.s_track = 0.0

    def realign(self, position_w: np.ndarray, orientation_w: np.ndarray) -> float:
        """Re-initialise `s_track` from the current projection onto the latched route.

        Used when control resumes (A button / explicit resume): the robot may have been pushed,
        carried or driven manually while the tracker was frozen, and the old value would then point
        the local window at the road behind it. The simulation has no equivalent because it never
        pauses an episode; this mirrors `PathTracker.realign_to_robot` in ``~/sru-local``.
        """
        if self.geometry is None:
            raise RuntimeError("no path latched; call set_path() first")
        coarse_b, _ = self.geometry.to_base(position_w, orientation_w)
        self.s_track = project_to_path(coarse_b, self.geometry.cum_coarse).s_glob
        return self.s_track

    def clear(self) -> None:
        """Forget the route as well (end of a task segment)."""
        self.geometry = None
        self.s_track = 0.0

    def step(self, position_w: np.ndarray, orientation_w: np.ndarray) -> PathStep:
        """One control tick: project, ratchet `s_track`, then encode both path blocks."""
        if self.geometry is None:
            raise RuntimeError("no path latched; call set_path() first")
        geom = self.geometry
        coarse_b, dense_b = geom.to_base(position_w, orientation_w)
        projection = project_to_path(coarse_b, geom.cum_coarse)
        self.s_track = advance_s_track(self.s_track, projection.s_glob, self.sync_rate)
        return PathStep(
            s_track=self.s_track,
            distance_to_path=projection.distance,
            target_path=encode_global(coarse_b),
            target_path_local=encode_local(
                dense_b,
                geom.cum_dense,
                self.s_track,
                horizon_m=self.horizon_m,
                num_points=self.num_local,
                include_start=self.include_start,
                raw_log_distance=self.raw_log_distance,
                distances_m=self.distances_m,
            ),
        )
