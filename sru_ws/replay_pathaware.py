#!/usr/bin/env python3
"""Offline replay / reproduction for a path-aware SRU recording session.

Works on sessions written by ``sru_ws/record_session.py`` (schema 3.2+) after the path-aware
controller gained the ``/path_aware/trace`` topic. The recorder stores one fixed-size
``Float32MultiArray`` row per policy tick in ``trace/trace.bin``:

    7 header + raw_action 3 + cmd_pre_lowpass 3 + published_cmd 3
    + h_in 512 + c_in 512 + obs 2596          (total 3636 floats, little-endian float64)

with ``obs = [proprio 12 | target_path_local 24 | depth_image 2560]`` (actor-local-only model).
``trace/trace_layout.json`` records the exact offsets.

What this script does (no ROS required):

1. Re-runs the deployed ``policy.onnx`` on every recorded observation (using the recorded
   ``h_in/c_in``) and compares the predicted ``raw_action`` with the recorded ``raw_action``;
   this proves the model + observation bytes reproduce the robot's policy output;
2. Re-applies the recorded controller action chain (``tanh * [1.5,1,1]``, forward-only / speed
   clamps, low-pass, goal-radius deadband) using ``controller_params.yaml`` and compares
   ``cmd_pre_lowpass`` and ``published_cmd``;
3. Checks hidden-state continuity (``h_out/c_out`` of step i vs ``h_in/c_in`` of step i+1) and
   reports segment resets;
4. Re-encodes the lightweight 64x40 ``trace/depth64.bin`` frames with ``vae_encoder.onnx`` and
   compares the 2560-dim embedding against ``obs[36:2596]`` (if no depth64 trace is present but
   ``depth_raw/index.csv`` has raw frames matching the trace depth stamps, it falls back to the
   exact raw-depth preprocessing + VAE check);
5. Writes ``replay_steps.csv`` and ``replay_summary.json`` into ``--out`` (default
   ``<session>/replay``).

Usage (development machine or robot, no ROS needed; on robot source the sru-local python deps):

    python3 sru_ws/replay_pathaware.py ~/nav_logs/latest
    python3 sru_ws/replay_pathaware.py <session_dir> --out /tmp/replay
    python3 sru_ws/replay_pathaware.py <session_dir> --max-forward-speed 0.8   # test a cap
    python3 sru_ws/replay_pathaware.py <session_dir> --depth-check 0           # skip depth re-encode

Notes:
* The output is deterministic up to float32 rounding; typical raw-action difference between the
  recorded robot output and the ONNX replay is ~1e-6..1e-4 (depending on ONNX runtime provider).
* ``--max-forward-speed`` only affects the command-chain replay (steps 2/5), not ``raw_action``;
  use it to see what a different vx cap would have done on the *same* recorded observations.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
from pathlib import Path

import numpy as np

ACTION_SCALE = np.array([1.5, 1.0, 1.0], dtype=np.float64)
OBS_DIM = 2596
PROPRIO_DIM = 12
LOCAL_DIM = 24
DEPTH_DIM = 2560


def parse_scalar_params(path: Path) -> dict[str, float]:
    """Parse the scalar parameters from a ``ros2 param dump`` yaml (regex, no PyYAML)."""
    out: dict[str, float] = {}
    if not path.is_file():
        return out
    number = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*):\s*([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)\s*$")
    boolean = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*):\s*(true|false)\s*$", re.IGNORECASE)
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = number.match(line)
        if m:
            out[m.group(1)] = float(m.group(2))
            continue
        m = boolean.match(line)
        if m:
            out[m.group(1)] = 1.0 if m.group(2).lower() == "true" else 0.0
    return out


def resolve_models_dir(explicit: str | None) -> Path:
    candidates = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    env = os.environ.get("PATH_AWARE_MODELS_DIR")
    if env:
        candidates.append(Path(env).expanduser())
    candidates += [
        Path("~/sru-local/go2w_nav_ros2_ws/src/rl_nav_controller/deployment_policies").expanduser(),
        Path("~/sru-local/go2w_nav_ros2_ws/install/rl_nav_controller/share/rl_nav_controller/deployment_policies").expanduser(),
    ]
    for c in candidates:
        if (c / "policy.onnx").is_file() and (c / "vae_encoder.onnx").is_file():
            return c
    raise SystemExit(f"models not found (looked in {', '.join(str(c) for c in candidates)}); pass --models-dir")


def load_trace(session: Path) -> tuple[np.ndarray, dict]:
    trace_bin = session / "trace" / "trace.bin"
    layout_path = session / "trace" / "trace_layout.json"
    if not trace_bin.is_file() or not layout_path.is_file():
        raise SystemExit(
            f"no policy trace in {session}: need trace/trace.bin + trace_layout.json "
            "(record with record_session.py schema 3.2+ and the path-aware node publishing /path_aware/trace)"
        )
    layout = json.loads(layout_path.read_text(encoding="utf-8"))
    total = int(layout["total_floats"])
    dtype = "<f8" if layout.get("dtype", "float32") == "float64" else "<f4"
    raw = np.fromfile(trace_bin, dtype=dtype)
    if raw.size == 0 or raw.size % total != 0:
        raise SystemExit(f"trace.bin has {raw.size} values, not a positive multiple of {total}")
    rows = raw.reshape(-1, total)
    return rows, layout


def replay_command_chain(
    raw_actions: np.ndarray,
    segment_ids: np.ndarray,
    dist_goals: np.ndarray,
    params: dict[str, float],
    max_forward_speed_override: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Re-run the controller's action chain on raw policy actions.

    Returns (cmd_pre_lowpass, published_cmd), both (N,3).
    """
    alpha = np.array(
        [
            params.get("action_alpha_vx", 0.1),
            params.get("action_alpha_vy", 0.5),
            params.get("action_alpha_wz", 0.5),
        ],
        dtype=np.float64,
    )
    min_fwd = float(params.get("min_forward_velocity", 0.0))
    max_fwd = float(params.get("max_forward_speed", 0.8))
    if max_forward_speed_override is not None:
        max_fwd = float(max_forward_speed_override)
    db_v = max(0.0, float(params.get("cmd_deadband_v", 0.08)))
    db_w = max(0.0, float(params.get("cmd_deadband_w", 0.08)))
    db_exit = max(1.0, float(params.get("cmd_deadband_exit", 2.0)))
    db_radius = float(params.get("cmd_deadband_radius", 0.45))

    n = len(raw_actions)
    out_pre = np.zeros((n, 3), dtype=np.float64)
    out_pub = np.zeros((n, 3), dtype=np.float64)
    prev = np.zeros(3, dtype=np.float64)
    held = np.zeros(3, dtype=bool)
    last_seg = None
    limits = (db_v, db_v, db_w)
    for i in range(n):
        seg = float(segment_ids[i])
        if last_seg is None or seg != last_seg:
            prev = np.zeros(3, dtype=np.float64)
            held[:] = False
            last_seg = seg
        cmd = np.tanh(raw_actions[i]) * ACTION_SCALE
        cmd[0] = max(cmd[0], min_fwd)
        if max_fwd > 0.0:
            cmd[0] = min(cmd[0], max_fwd)
        out_pre[i] = cmd
        prev = alpha * prev + (1.0 - alpha) * cmd
        prev[0] = max(prev[0], min_fwd)
        if max_fwd > 0.0:
            prev[0] = min(prev[0], max_fwd)
        if db_radius <= 0.0 or float(dist_goals[i]) <= db_radius:
            for k in range(3):
                limit = limits[k]
                if limit <= 0.0:
                    held[k] = False
                    continue
                if held[k]:
                    if abs(prev[k]) > limit * db_exit:
                        held[k] = False
                elif abs(prev[k]) < limit:
                    held[k] = True
                if held[k]:
                    prev[k] = 0.0
        else:
            held[:] = False
        out_pub[i] = prev
    return out_pre, out_pub


def depth64_embedding_check(
    session: Path,
    rows: np.ndarray,
    layout: dict,
    depth_stamps: np.ndarray,
    vae_session,
    tol_s: float,
) -> dict:
    """Re-encode recorded 64x40 processed depth rows and compare against trace obs embeddings."""
    bin_path = session / "trace" / "depth64.bin"
    result = {"available": bin_path.is_file(), "mode": "depth64", "matched": 0, "rows": []}
    if not bin_path.is_file():
        return result
    raw = np.fromfile(bin_path, dtype="<f8")
    if raw.size == 0 or raw.size % 2561 != 0:
        result["error"] = f"depth64.bin has {raw.size} float64 values, expected multiple of 2561"
        return result
    drows = raw.reshape(-1, 2561)
    dstamps = drows[:, 0]
    vae_in = vae_session.get_inputs()[0].name
    obs_off = int(layout["fields"]["obs"]["offset"])
    depth_off = obs_off + PROPRIO_DIM + LOCAL_DIM
    seen = {}
    diffs = []
    cosines = []
    for i in range(len(rows)):
        stamp = float(depth_stamps[i])
        if stamp <= 0.0 or stamp in seen:
            continue
        j = int(np.argmin(np.abs(dstamps - stamp)))
        dt = abs(float(dstamps[j]) - stamp)
        if dt > tol_s:
            seen[stamp] = None
            continue
        depth = drows[j, 1:].astype(np.float32).reshape(1, 1, 40, 64)
        feat = vae_session.run(None, {vae_in: depth})[0].reshape(-1).astype(np.float64)
        obs_emb = rows[i, depth_off:depth_off + DEPTH_DIM].astype(np.float64)
        diff = np.abs(feat - obs_emb)
        cos = float(np.dot(feat, obs_emb) / (np.linalg.norm(feat) * np.linalg.norm(obs_emb) + 1e-12))
        rec = {
            "trace_index": i,
            "depth_stamp": stamp,
            "stamp_delta_s": dt,
            "max_abs_diff": float(diff.max()),
            "mean_abs_diff": float(diff.mean()),
            "cosine": cos,
        }
        seen[stamp] = rec
        diffs.append(float(diff.max()))
        cosines.append(cos)
        result["rows"].append(rec)
        result["matched"] += 1
    if diffs:
        result["max_abs_diff_median"] = float(np.median(diffs))
        result["max_abs_diff_max"] = float(np.max(diffs))
        result["cosine_min"] = float(np.min(cosines))
    return result


def depth_embedding_check(
    session: Path,
    rows: np.ndarray,
    layout: dict,
    depth_stamps: np.ndarray,
    params: dict[str, float],
    session_meta: dict,
    vae_session,
    tol_s: float,
) -> dict:
    """Re-encode matching raw depth frames and compare their VAE embeddings with trace obs."""
    index_path = session / "depth_raw" / "index.csv"
    result = {"available": index_path.is_file(), "matched": 0, "rows": []}
    if not index_path.is_file():
        return result
    try:
        import cv2
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"opencv unavailable: {exc}"
        return result
    entries = list(csv.DictReader(index_path.open(encoding="utf-8")))
    if not entries:
        result["error"] = "depth index empty"
        return result
    stamps = np.array([float(e["stamp"]) for e in entries], dtype=np.float64)
    order = np.argsort(stamps)
    entries_sorted = [entries[i] for i in order]
    stamps = stamps[order]

    bounds = session_meta.get("deployment_depth_bounds") or {}
    min_depth = float(bounds.get("min_depth", 0.25))
    max_depth = float(bounds.get("max_depth", 10.0))
    invalid_value = float(params.get("invalid_depth_value", 0.0))
    vae_in = vae_session.get_inputs()[0].name
    obs_off = int(layout["fields"]["obs"]["offset"])
    depth_off = obs_off + PROPRIO_DIM + LOCAL_DIM

    # one check per unique depth stamp is enough (the controller reuses the latest depth frame)
    seen = {}
    diffs = []
    cosines = []
    for i in range(len(rows)):
        stamp = float(depth_stamps[i])
        if stamp <= 0.0 or stamp in seen:
            continue
        j = int(np.argmin(np.abs(stamps - stamp)))
        dt = abs(float(stamps[j]) - stamp)
        if dt > tol_s:
            seen[stamp] = None
            continue
        entry = entries_sorted[j]
        raw_path = session / "depth_raw" / entry["file"]
        if not raw_path.is_file():
            continue
        w, h = int(entry["width"]), int(entry["height"])
        encoding = entry.get("encoding", "")
        buf = np.fromfile(raw_path, dtype=np.uint8)
        if encoding in ("16UC1", "mono16"):
            arr = np.frombuffer(buf.tobytes(), dtype="<u2").astype(np.float32) / 1000.0
        elif encoding == "32FC1":
            arr = np.frombuffer(buf.tobytes(), dtype="<f4").astype(np.float32)
        else:
            seen[stamp] = None
            continue
        if arr.size != w * h:
            seen[stamp] = None
            continue
        arr = arr.reshape(h, w)
        finite = np.isfinite(arr)
        far = ~finite | (arr > max_depth)
        near = finite & (arr < min_depth)
        arr[far] = invalid_value
        arr[near] = invalid_value
        resized = cv2.resize(arr, (64, 40), interpolation=cv2.INTER_LINEAR)
        depth = resized[np.newaxis, np.newaxis, :, :].astype(np.float32)
        feat = vae_session.run(None, {vae_in: depth})[0].reshape(-1).astype(np.float64)
        obs_emb = rows[i, depth_off:depth_off + DEPTH_DIM].astype(np.float64)
        diff = np.abs(feat - obs_emb)
        cos = float(np.dot(feat, obs_emb) / (np.linalg.norm(feat) * np.linalg.norm(obs_emb) + 1e-12))
        rec = {
            "trace_index": i,
            "depth_stamp": stamp,
            "depth_file": entry["file"],
            "stamp_delta_s": dt,
            "max_abs_diff": float(diff.max()),
            "mean_abs_diff": float(diff.mean()),
            "cosine": cos,
        }
        seen[stamp] = rec
        diffs.append(float(diff.max()))
        cosines.append(cos)
        result["rows"].append(rec)
        result["matched"] += 1
    if diffs:
        result["max_abs_diff_median"] = float(np.median(diffs))
        result["max_abs_diff_max"] = float(np.max(diffs))
        result["cosine_min"] = float(np.min(cosines))
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", help="session directory written by record_session.py (or ~/nav_logs/latest)")
    ap.add_argument("--models-dir", default=None, help="directory with policy.onnx + vae_encoder.onnx")
    ap.add_argument("--out", default=None, help="output directory (default: <session>/replay)")
    ap.add_argument("--max-forward-speed", type=float, default=None,
                    help="override max_forward_speed for the command-chain replay (does not change raw_action)")
    ap.add_argument("--depth-check", type=int, default=1, choices=(0, 1),
                    help="1 = re-encode matching raw depth frames and check the depth embedding")
    ap.add_argument("--depth-match-tol", type=float, default=0.002,
                    help="max |stamp difference| (s) for matching a depth_raw frame to a trace depth stamp")
    args = ap.parse_args()

    session = Path(args.session).expanduser().resolve()
    if not session.is_dir():
        raise SystemExit(f"session directory not found: {session}")
    out_dir = Path(args.out).expanduser() if args.out else session / "replay"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, layout = load_trace(session)
    fields = layout["fields"]

    def field(name: str) -> np.ndarray:
        off = int(fields[name]["offset"])
        cnt = int(fields[name]["count"])
        return rows[:, off:off + cnt]

    header = field("header")
    wall_sec = header[:, 0].astype(np.float64)
    segment_ids = header[:, 1]
    s_track = header[:, 2].astype(np.float64)
    distance_to_path = header[:, 3].astype(np.float64)
    dist_goal = header[:, 4].astype(np.float64)
    depth_stamps = header[:, 5].astype(np.float64)
    trace_steps = header[:, 6].astype(np.int64)

    raw_rec = field("raw_action").astype(np.float64)
    cmd_pre_rec = field("cmd_pre_lowpass").astype(np.float64)
    cmd_pub_rec = field("published_cmd").astype(np.float64)
    h_in = field("h_in").astype(np.float32)
    c_in = field("c_in").astype(np.float32)
    obs = field("obs").astype(np.float32)
    if obs.shape[1] != OBS_DIM:
        raise SystemExit(f"trace obs width {obs.shape[1]} != {OBS_DIM}")
    obs_input = obs  # float32, exactly the width the ONNX policy expects

    session_meta = {}
    meta_path = session / "session_meta.json"
    if meta_path.is_file():
        session_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    params = parse_scalar_params(session / "controller_params.yaml")
    models_dir = resolve_models_dir(args.models_dir)
    policy_meta = {}
    meta_file = models_dir / "policy_meta.json"
    if meta_file.is_file():
        policy_meta = json.loads(meta_file.read_text(encoding="utf-8"))

    import onnxruntime as ort

    policy = ort.InferenceSession(str(models_dir / "policy.onnx"), providers=["CPUExecutionProvider"])
    policy_inputs = {i.name: tuple(i.shape) for i in policy.get_inputs()}
    if "obs" not in policy_inputs:
        raise SystemExit(f"policy.onnx has no 'obs' input: {list(policy_inputs)}")

    n = len(rows)
    raw_pred = np.zeros((n, 3), dtype=np.float64)
    h_out = np.zeros_like(h_in)
    c_out = np.zeros_like(c_in)
    for i in range(n):
        hh = h_in[i].reshape(1, 1, 512)
        cc = c_in[i].reshape(1, 1, 512)
        out = policy.run(None, {"obs": obs_input[i:i + 1], "h_in": hh, "c_in": cc})
        raw_pred[i] = np.asarray(out[0], dtype=np.float64).reshape(3)
        h_out[i] = np.asarray(out[1], dtype=np.float32).reshape(-1)
        c_out[i] = np.asarray(out[2], dtype=np.float32).reshape(-1)

    raw_err = np.abs(raw_pred - raw_rec)
    cmd_pre_pred, cmd_pub_pred = replay_command_chain(
        raw_pred, segment_ids, dist_goal, params, args.max_forward_speed
    )
    pre_err = np.abs(cmd_pre_pred - cmd_pre_rec)
    pub_err = np.abs(cmd_pub_pred - cmd_pub_rec)

    # Hidden-state continuity inside a segment: h_out[i] should equal h_in[i+1].
    continuity_h = []
    continuity_c = []
    resets = 0
    for i in range(n - 1):
        same_segment = float(segment_ids[i + 1]) == float(segment_ids[i])
        step_ok = int(trace_steps[i + 1]) == int(trace_steps[i]) + 1
        if same_segment and step_ok:
            continuity_h.append(float(np.max(np.abs(h_out[i] - h_in[i + 1]))))
            continuity_c.append(float(np.max(np.abs(c_out[i] - c_in[i + 1]))))
        else:
            resets += 1

    depth_result = {"available": False}
    if args.depth_check:
        try:
            vae = ort.InferenceSession(str(models_dir / "vae_encoder.onnx"), providers=["CPUExecutionProvider"])
            if (session / "trace" / "depth64.bin").is_file():
                depth_result = depth64_embedding_check(
                    session, rows, layout, depth_stamps, vae, args.depth_match_tol
                )
            else:
                depth_result = depth_embedding_check(
                    session, rows, layout, depth_stamps, params, session_meta, vae, args.depth_match_tol
                )
        except Exception as exc:  # noqa: BLE001
            depth_result = {"available": False, "error": str(exc)}

    # Per-step table (useful for plotting / grep)
    out_csv = out_dir / "replay_steps.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "index", "wall_sec", "segment_id", "trace_step", "s_track", "distance_to_path", "dist_goal",
                "depth_stamp",
                "raw_rec_x", "raw_rec_y", "raw_rec_z",
                "raw_pred_x", "raw_pred_y", "raw_pred_z", "raw_err_max",
                "cmd_pre_rec_vx", "cmd_pre_rec_vy", "cmd_pre_rec_wz",
                "cmd_pre_pred_vx", "cmd_pre_pred_vy", "cmd_pre_pred_wz",
                "cmd_pub_rec_vx", "cmd_pub_rec_vy", "cmd_pub_rec_wz",
                "cmd_pub_pred_vx", "cmd_pub_pred_vy", "cmd_pub_pred_wz",
                "cmd_pub_err_max",
            ]
        )
        for i in range(n):
            writer.writerow(
                [
                    i, f"{wall_sec[i]:.6f}", int(segment_ids[i]), int(trace_steps[i]),
                    f"{s_track[i]:.4f}", f"{distance_to_path[i]:.4f}", f"{dist_goal[i]:.4f}",
                    f"{depth_stamps[i]:.9f}",
                    *[f"{v:.6f}" for v in raw_rec[i]], *[f"{v:.6f}" for v in raw_pred[i]],
                    f"{raw_err[i].max():.6g}",
                    *[f"{v:.6f}" for v in cmd_pre_rec[i]], *[f"{v:.6f}" for v in cmd_pre_pred[i]],
                    *[f"{v:.6f}" for v in cmd_pub_rec[i]], *[f"{v:.6f}" for v in cmd_pub_pred[i]],
                    f"{pub_err[i].max():.6g}",
                ]
            )

    def stats(a: np.ndarray) -> dict:
        a = np.asarray(a, dtype=np.float64).reshape(-1)
        if a.size == 0:
            return {"max": None, "p95": None, "mean": None}
        return {
            "max": float(a.max()),
            "p95": float(np.percentile(a, 95)),
            "mean": float(a.mean()),
        }

    summary = {
        "session": str(session),
        "session_meta": {
            "schema_version": session_meta.get("schema_version"),
            "depth_frames": session_meta.get("depth_frames"),
            "trace_frames": session_meta.get("trace_frames"),
            "paths": session_meta.get("paths"),
            "duration_s": session_meta.get("duration_s"),
        },
        "models_dir": str(models_dir),
        "policy_meta": policy_meta,
        "controller_params_used": {
            k: params.get(k)
            for k in (
                "action_alpha_vx", "action_alpha_vy", "action_alpha_wz",
                "min_forward_velocity", "max_forward_speed",
                "cmd_deadband_v", "cmd_deadband_w", "cmd_deadband_exit", "cmd_deadband_radius",
                "odom_twist_frame", "local_horizon_m",
            )
        },
        "overrides": {"max_forward_speed": args.max_forward_speed},
        "steps": n,
        "segments": sorted({int(v) for v in segment_ids.tolist()}),
        "policy_raw_action_error": stats(raw_err),
        "cmd_pre_lowpass_error": stats(pre_err),
        "published_cmd_error": stats(pub_err),
        "hidden_continuity_h": stats(continuity_h),
        "hidden_continuity_c": stats(continuity_c),
        "segment_boundaries_or_gaps": resets,
        "raw_action_stats": {
            "rec_vx_p50": float(np.median(raw_rec[:, 0])),
            "rec_vx_p90": float(np.percentile(raw_rec[:, 0], 90)),
            "rec_vx_max": float(raw_rec[:, 0].max()),
            "rec_vy_max_abs": float(np.abs(raw_rec[:, 1]).max()),
            "rec_wz_max_abs": float(np.abs(raw_rec[:, 2]).max()),
        },
        "published_cmd_stats": {
            "vx_p50": float(np.median(cmd_pub_rec[:, 0])),
            "vx_p90": float(np.percentile(cmd_pub_rec[:, 0], 90)),
            "vx_max": float(cmd_pub_rec[:, 0].max()),
        },
        "depth_check": depth_result,
        "outputs": {"steps_csv": str(out_csv), "summary_json": str(out_dir / "replay_summary.json")},
    }
    summary_path = out_dir / "replay_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"[replay] session   : {session}")
    print(f"[replay] model     : {policy_meta.get('source_checkpoint', '(meta missing)')}")
    print(f"[replay] steps     : {n}  segments={summary['segments']}  resets/gaps={resets}")
    print(f"[replay] raw_action error  max={raw_err.max():.3e} mean={raw_err.mean():.3e}")
    print(f"[replay] cmd_pre   error  max={pre_err.max():.3e} mean={pre_err.mean():.3e}")
    print(f"[replay] published error  max={pub_err.max():.3e} mean={pub_err.mean():.3e}")
    if continuity_h:
        print(
            f"[replay] hidden continuity h_max={max(continuity_h):.3e} "
            f"c_max={max(continuity_c):.3e}"
        )
    if depth_result.get("matched", 0) > 0:
        print(
            f"[replay] depth emb check: matched={depth_result['matched']} "
            f"max_abs_diff median={depth_result.get('max_abs_diff_median', float('nan')):.3e} "
            f"max={depth_result.get('max_abs_diff_max', float('nan')):.3e} "
            f"cos_min={depth_result.get('cosine_min', float('nan')):.6f}"
        )
    elif args.depth_check:
        print(f"[replay] depth check: no exact raw-depth matches (record with --depth-hz 15 to cover every frame)")
    print(f"[replay] wrote     : {out_csv}")
    print(f"[replay] wrote     : {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
