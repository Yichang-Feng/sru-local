"""Point-cloud based door / narrow-passage detection along the global path.

Pure NumPy (no ROS imports) so the detector can be unit-tested and evaluated
offline on recorded SRU bags.

Frames / conventions
--------------------
* ``points_xyz`` passed to the detector must be in the ``map`` frame (the same
  frame as ``/global_path`` waypoints).  The onboard cloud topic
  ``/lio/cloud_world`` is published in the ``world`` frame; convert it with the
  ``map -> world`` TF before calling (see ``transform_points`` below).
* ``path_xy`` is the global path in ``map`` frame (Nx2).
* ``progress_s`` is the current path arc-length at the robot (same quantity as
  ``PathSegmentTracker.current_progress``).
* Point heights are compared relative to the robot base z: on Go2W the floor
  sits ~0.46 m below base_link, so obstacle points are those with
  ``z - robot_z`` inside ``[z_min, z_max] = [-0.30, 1.30]`` m, i.e. roughly
  0.16-1.76 m above the floor.  Floor and ceiling points are ignored.

Detection principle
-------------------
For a series of look-ahead arc positions ``progress_s + delta`` along the path
the cloud points in a thin slab around that position are projected onto the
lateral axis (positive = left of path travel direction).  Points are grouped
into obstacle clusters (small gaps merged, single noisy points dropped) and the
nearest obstacle on each side bounds the free opening around the path
centerline.  The opening width profile ``W(delta) = L(delta) + R(delta)`` is
then inspected for a *door / throat* signature:

* a local dip ``W <= wide_door_max_width`` inside the look-ahead zone where
  obstacles exist on *both* sides of the path,
* the opening stays roughly on the path (``|L - R| / 2 <= center_tolerance``),
* and the opening re-widens after the throat (a corridor keeps the same narrow
  width for the whole look-ahead; a door frames a short throat and then opens).

The raw per-frame result is filtered over several frames (majority vote with a
consistent throat arc-length) and latched while the robot passes the throat.
"""

from collections import deque
from dataclasses import dataclass, field
import math
import numpy as np


@dataclass
class DoorDetectorParams:
    """Tunable parameters for the point-cloud door detector."""

    # Look-ahead sampling along the path (metres ahead of current progress).
    delta_start: float = 0.4
    delta_end: float = 3.4
    delta_step: float = 0.2

    # Lateral search half-width around the path centerline (metres).
    lat_max: float = 2.2
    # Longitudinal half-thickness of the slab used for one delta sample (m).
    # 0.35 m bridges isolated scan gaps on sparse cloud returns (e.g. a door
    # jamb seen only in a few lidar rings) so the measured throat width stays
    # stable instead of flickering between 1.5 m and 2.2 m.
    along_half: float = 0.35

    # Height band relative to robot base z (metres).
    z_min: float = -0.30
    z_max: float = 1.30

    # Cluster points that are closer than this into one obstacle (metres);
    # clusters with fewer than ``cluster_min_pts`` points are treated as noise.
    cluster_gap: float = 0.12
    cluster_min_pts: int = 2

    # Median smoothing window (samples) applied to the width profile.
    smooth_window: int = 3

    # Throat search range along the path (metres ahead).
    throat_search_min: float = 0.6
    throat_search_max: float = 2.8

    # Door width classification boundaries (metres).  Openings narrower than
    # ``min_door_width`` are treated as blocked / not a passable door.
    min_door_width: float = 0.5
    narrow_door_max_width: float = 1.3
    wide_door_max_width: float = 1.9

    # Re-open test: after the throat the width must grow by at least this margin
    # within ``reopen_lookahead`` metres (or one side must become free).
    reopen_margin: float = 0.5
    reopen_lookahead: float = 1.4

    # The opening center may deviate from the path centerline by at most this
    # much (metres) to count as a door on the path.
    center_tolerance: float = 0.9

    # Temporal filtering / latching.
    history_window: int = 6
    min_hits: int = 3
    throat_consistency: float = 0.6
    latch_past_distance: float = 1.0

    def deltas(self):
        span = max(0.0, self.delta_end - self.delta_start)
        n = int(math.floor(span / self.delta_step + 1e-9)) + 1
        return self.delta_start + self.delta_step * np.arange(n, dtype=np.float64)


@dataclass
class DoorDetection:
    """Result of one ``PointCloudDoorDetector.update`` call."""

    state: str = 'none'       # 'none' | 'ahead' | 'passing'
    kind: str = 'none'        # 'none' | 'narrow' | 'wide'
    width_m: float = 0.0      # estimated opening width at the throat
    distance_m: float = 0.0   # metres from current progress to the throat
    throat_s: float = 0.0     # absolute path arc-length of the throat
    center_offset_m: float = 0.0  # opening center relative to path (+ left)
    left_m: float = 0.0
    right_m: float = 0.0
    hits: int = 0
    raw_kind: str = 'none'    # per-frame classification before temporal filter
    raw_width_m: float = 0.0

    def to_dict(self):
        return {
            'state': self.state,
            'kind': self.kind,
            'width_m': float(self.width_m),
            'distance_m': float(self.distance_m),
            'throat_s': float(self.throat_s),
            'center_offset_m': float(self.center_offset_m),
            'left_m': float(self.left_m),
            'right_m': float(self.right_m),
            'hits': int(self.hits),
            'raw_kind': self.raw_kind,
            'raw_width_m': float(self.raw_width_m),
        }


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def cumulative_lengths(path_xy):
    """Return cumulative 2D arc-length array for an Nx2 path."""
    pts = np.asarray(path_xy, dtype=np.float64)
    if len(pts) == 0:
        return np.zeros(0, dtype=np.float64)
    if len(pts) == 1:
        return np.zeros(1, dtype=np.float64)
    seg = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    return np.concatenate(([0.0], np.cumsum(seg)))


def sample_path(path_xy, cum, s):
    """Return (position, unit tangent) on the path at arc-length ``s``."""
    pts = np.asarray(path_xy, dtype=np.float64)
    cum = np.asarray(cum, dtype=np.float64)
    if len(pts) == 0:
        return np.zeros(2), np.array([1.0, 0.0])
    total = float(cum[-1])
    s = float(min(max(s, 0.0), total))
    j = int(np.searchsorted(cum, s, side='right') - 1)
    if j >= len(pts) - 1:
        j = max(len(pts) - 2, 0)
        if len(pts) == 1:
            return pts[0], np.array([1.0, 0.0])
        d = pts[-1] - pts[-2]
    else:
        d = pts[j + 1] - pts[j]
    seg = float(cum[j + 1] - cum[j]) if len(pts) > 1 else 0.0
    f = (s - cum[j]) / seg if seg > 1e-9 else 0.0
    pos = pts[j] if len(pts) == 1 else pts[j] + f * (pts[j + 1] - pts[j])
    n = float(np.hypot(d[0], d[1]))
    tangent = d / n if n > 1e-9 else np.array([1.0, 0.0])
    return pos, tangent


def nearest_progress_on_path(path_xy, cum, robot_xy, prev_progress,
                             back=1.0, forward=1.5):
    """Project the robot position onto the path near ``prev_progress``.

    Searches the path arc-length window ``[prev_progress - back,
    prev_progress + forward]`` (dense 0.05 m sampling) and returns the
    arc-length of the nearest point.  Falls back to a global nearest search if
    the robot left the window (e.g. after relocalisation).
    """
    total = float(cum[-1]) if len(cum) else 0.0
    if total <= 0.0:
        return 0.0
    s_lo = max(0.0, prev_progress - back)
    s_hi = min(total, prev_progress + forward)
    ss = np.arange(s_lo, s_hi + 1e-9, 0.05)
    if len(ss) == 0:
        ss = np.array([min(max(prev_progress, 0.0), total)])
    pts = np.asarray(path_xy, dtype=np.float64)

    def dist2(s_arr):
        xs = np.interp(s_arr, cum, pts[:, 0])
        ys = np.interp(s_arr, cum, pts[:, 1])
        return (xs - robot_xy[0]) ** 2 + (ys - robot_xy[1]) ** 2

    d2 = dist2(ss)
    k = int(np.argmin(d2))
    if d2[k] > 1.0 ** 2:
        ss_all = np.arange(0.0, total + 1e-9, 0.1)
        d2_all = dist2(ss_all)
        k_all = int(np.argmin(d2_all))
        return float(ss_all[k_all])
    return float(ss[k])


def transform_points(points_xyz, rotation, translation):
    """Map frame points -> ``R @ p + t``; rotation is a 3x3 array-like."""
    pts = np.asarray(points_xyz, dtype=np.float64)
    if len(pts) == 0:
        return pts.reshape(0, 3)
    R = np.asarray(rotation, dtype=np.float64)
    t = np.asarray(translation, dtype=np.float64)
    return pts @ R.T + t


# ---------------------------------------------------------------------------
# Profile extraction
# ---------------------------------------------------------------------------

def _clusters_on_axis(values, gap, min_pts):
    """Split sorted lateral coordinates into clusters separated by > ``gap``."""
    vals = np.sort(np.asarray(values, dtype=np.float64))
    out = []
    if len(vals) == 0:
        return out
    start = 0
    for i in range(1, len(vals) + 1):
        if i == len(vals) or vals[i] - vals[i - 1] > gap:
            if i - start >= min_pts:
                out.append(vals[start:i])
            start = i
    return out


def extract_clearance_profile(points_map, path_xy, cum, progress_s, robot_z,
                              params=None):
    """Measure left/right obstacle clearance along the path look-ahead.

    Returns a dict with ``deltas`` (M,), ``left`` (M,), ``right`` (M,),
    ``width`` (M,) and ``blocked`` (M,).  ``left``/``right`` are NaN when no
    obstacle cluster exists within ``params.lat_max`` on that side.  ``width``
    caps a missing side at ``params.lat_max`` each (so both sides free gives
    ``2 * lat_max``).  ``blocked`` marks a delta where an obstacle cluster
    straddles the path centerline.
    """
    params = params or DoorDetectorParams()
    deltas = params.deltas()
    m = len(deltas)
    left = np.full(m, np.nan)
    right = np.full(m, np.nan)
    blocked = np.zeros(m, dtype=bool)
    pts = np.asarray(points_map, dtype=np.float64)
    if len(pts) == 0 or len(path_xy) == 0:
        width = np.full(m, 2.0 * params.lat_max)
        return {'deltas': deltas, 'left': left, 'right': right,
                'width': width, 'blocked': blocked}

    z_rel = pts[:, 2] - float(robot_z)
    band = pts[(z_rel > params.z_min) & (z_rel < params.z_max), :2]
    if len(band) == 0:
        width = np.full(m, 2.0 * params.lat_max)
        return {'deltas': deltas, 'left': left, 'right': right,
                'width': width, 'blocked': blocked}

    for i, d0 in enumerate(deltas):
        s = progress_s + d0
        pos, tangent = sample_path(path_xy, cum, s)
        left_vec = np.array([-tangent[1], tangent[0]])
        rel = band - pos
        along = rel @ tangent
        lat = rel @ left_vec
        sel = (np.abs(along) < params.along_half) & (np.abs(lat) < params.lat_max)
        if not np.any(sel):
            continue
        clusters = _clusters_on_axis(lat[sel], params.cluster_gap,
                                     params.cluster_min_pts)
        if not clusters:
            continue
        left_edges = []
        right_edges = []
        for c in clusters:
            mean = float(np.mean(c))
            if c.min() <= 0.0 <= c.max():
                blocked[i] = True
            if mean > 0.0:
                left_edges.append(float(c.min()))
            elif mean < 0.0:
                right_edges.append(float(-c.max()))
        if left_edges:
            left[i] = min(left_edges)
        if right_edges:
            right[i] = min(right_edges)

    width = (np.where(np.isfinite(left), left, params.lat_max) +
             np.where(np.isfinite(right), right, params.lat_max))
    return {'deltas': deltas, 'left': left, 'right': right,
            'width': width, 'blocked': blocked}


def _median_filter(values, window):
    n = len(values)
    if window <= 1 or n == 0:
        return np.asarray(values, dtype=np.float64)
    half = window // 2
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        a = max(0, i - half)
        b = min(n, i + half + 1)
        out[i] = float(np.median(values[a:b]))
    return out


def classify_profile(profile, progress_s, params=None):
    """Classify a single clearance profile as a door throat or not.

    Returns a dict with keys ``kind`` ('none'|'narrow'|'wide'),
    ``width_m``, ``distance_m``, ``throat_s``, ``center_offset_m``, ``left_m``,
    ``right_m``.
    """
    params = params or DoorDetectorParams()
    none = {'kind': 'none', 'width_m': 0.0, 'distance_m': 0.0,
            'throat_s': progress_s, 'center_offset_m': 0.0,
            'left_m': 0.0, 'right_m': 0.0}
    deltas = profile['deltas']
    left = profile['left']
    right = profile['right']
    blocked = profile['blocked']
    if len(deltas) < 3:
        return none
    width = _median_filter(profile['width'], params.smooth_window)

    best = None
    best_w = None
    for i, d0 in enumerate(deltas):
        if d0 < params.throat_search_min or d0 > params.throat_search_max:
            continue
        if blocked[i]:
            continue
        if not (np.isfinite(left[i]) and np.isfinite(right[i])):
            continue  # doors have obstacles on both sides
        w = float(width[i])
        if w < params.min_door_width or w > params.wide_door_max_width:
            continue
        # Local minimum of the smoothed width profile (allow flat plateaus).
        w_prev = width[i - 1] if i > 0 else w
        w_next = width[i + 1] if i + 1 < len(width) else w
        if w > w_prev + 1e-9 or w > w_next + 1e-9:
            continue
        offset = 0.5 * (left[i] - right[i])
        if abs(offset) > params.center_tolerance:
            continue
        # Re-open test: look at the bins after the throat.
        reopen = False
        for j in range(i + 1, len(deltas)):
            if deltas[j] < d0 + 0.4:
                continue
            if deltas[j] > d0 + params.reopen_lookahead:
                break
            after_open = (not np.isfinite(left[j])) or (not np.isfinite(right[j]))
            if after_open or float(width[j]) >= w + params.reopen_margin:
                reopen = True
                break
        if not reopen:
            continue
        # Pick the narrowest valid throat in the search window (the doorway
        # frame); ties go to the nearest one.
        if best is None or w < best_w - 1e-9 or (
                abs(w - best_w) <= 1e-9 and d0 < deltas[best]):
            best = i
            best_w = w

    if best is None:
        return none
    w = float(width[best])
    d0 = float(deltas[best])
    offset = 0.5 * (float(left[best]) - float(right[best]))
    if w <= params.narrow_door_max_width:
        kind = 'narrow'
    else:
        kind = 'wide'
    return {'kind': kind, 'width_m': w, 'distance_m': d0,
            'throat_s': progress_s + d0, 'center_offset_m': offset,
            'left_m': float(left[best]), 'right_m': float(right[best])}


# ---------------------------------------------------------------------------
# Temporal filter / detector
# ---------------------------------------------------------------------------

class PointCloudDoorDetector:
    """Frame-to-frame door detector with temporal voting and passage latch.

    Call :meth:`update` once per cloud frame (~10 Hz).  The returned
    :class:`DoorDetection` describes the filtered state:

    * ``state='ahead'``   - a door throat is confirmed ahead on the path
    * ``state='passing'`` - the robot has entered / is passing the latched throat
    * ``state='none'``    - no door (or not enough evidence yet)
    """

    def __init__(self, params=None):
        self.params = params or DoorDetectorParams()
        self._history = deque(maxlen=self.params.history_window)
        self._latched_kind = 'none'
        self._latched_width = 0.0
        self._latched_throat_s = 0.0
        self._latched_hits = 0

    def reset(self):
        self._history.clear()
        self._latched_kind = 'none'
        self._latched_width = 0.0
        self._latched_throat_s = 0.0
        self._latched_hits = 0

    def update(self, points_map, path_xy, progress_s, robot_z):
        """Process one cloud frame and return a filtered :class:`DoorDetection`."""
        params = self.params
        if len(path_xy) == 0:
            self.reset()
            return DoorDetection()

        cum = cumulative_lengths(path_xy)
        profile = extract_clearance_profile(points_map, path_xy, cum,
                                            progress_s, robot_z, params)
        raw = classify_profile(profile, progress_s, params)
        self._history.append({'kind': raw['kind'],
                              'width': raw['width_m'],
                              'throat_s': raw['throat_s'],
                              'offset': raw['center_offset_m'],
                              'left': raw['left_m'],
                              'right': raw['right_m']})
        raw_kind = raw['kind']
        raw_width = raw['width_m']

        # Release the latch once the robot has driven past the throat.
        if (self._latched_kind != 'none' and
                progress_s > self._latched_throat_s + params.latch_past_distance):
            self._latched_kind = 'none'
            self._latched_width = 0.0
            self._latched_throat_s = 0.0
            self._latched_hits = 0

        # Temporal voting: count door frames in the history window whose throat
        # arc-length agrees with the current frame's throat.
        agreeing = []
        if raw_kind != 'none':
            agreeing = [h for h in self._history
                        if h['kind'] != 'none'
                        and abs(h['throat_s'] - raw['throat_s']) <= params.throat_consistency]
        hits = len(agreeing)
        offset = left_m = right_m = 0.0

        if hits >= params.min_hits:
            # Prefer the majority kind among agreeing entries.
            kinds = [h['kind'] for h in agreeing]
            kind = max(set(kinds), key=kinds.count)
            widths = sorted(h['width'] for h in agreeing if h['kind'] == kind)
            width = float(widths[len(widths) // 2])
            throat_s = float(np.median([h['throat_s'] for h in agreeing]))
            offset = float(np.median([h['offset'] for h in agreeing]))
            left_m = float(np.median([h['left'] for h in agreeing]))
            right_m = float(np.median([h['right'] for h in agreeing]))
            self._latched_kind = kind
            self._latched_width = width
            self._latched_throat_s = throat_s
            self._latched_hits = hits

        if self._latched_kind != 'none':
            dist = self._latched_throat_s - float(progress_s)
            state = 'passing' if dist < 0.2 else 'ahead'
            return DoorDetection(
                state=state, kind=self._latched_kind,
                width_m=self._latched_width, distance_m=dist,
                throat_s=self._latched_throat_s,
                center_offset_m=offset, left_m=left_m, right_m=right_m,
                hits=self._latched_hits if agreeing else self._latched_hits,
                raw_kind=raw_kind, raw_width_m=raw_width)

        return DoorDetection(raw_kind=raw_kind, raw_width_m=raw_width)
