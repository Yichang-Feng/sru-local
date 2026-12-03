#!/usr/bin/env python3
"""Pick the output deadband from a recorded session.

The path-aware node publishes two velocity streams:

* ``/cmd_vel``            -- what the chassis gets (low-pass filtered, deadband applied)
* ``/path_aware/policy_cmd`` -- the policy's own command, pre-low-pass (recorded as ``raw_cmd_*``)

Near the goal the policy keeps asking for a few cm/s while the robot is not really moving, and
the chassis turns that into a visible forward/back rock. This script looks at the recorded rows
where the robot is stationary and reports the distribution of the policy's command there; the
95th percentile is a good starting point for ``cmd_deadband_v`` / ``cmd_deadband_w``.

    python3 analyze_cmd.py                      # reads ~/nav_logs/latest
    python3 analyze_cmd.py ~/nav_logs/session_20261203_103342_stairs_down
    python3 analyze_cmd.py --stationary-speed 0.03 --out /tmp/cmd.png

No depth, no ROS: it only needs ``trajectory.csv`` (schema 3.0+).
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys

import numpy as np

CANDIDATES = (0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20)


def resolve_session(path: str) -> str:
    path = os.path.realpath(os.path.expanduser(path))
    if not os.path.isdir(path):
        raise SystemExit(f"{path} is not a session directory")
    if not os.path.isfile(os.path.join(path, "trajectory.csv")):
        raise SystemExit(f"{path} has no trajectory.csv")
    return path


def load_columns(session: str) -> dict[str, np.ndarray]:
    rows = list(csv.DictReader(open(os.path.join(session, "trajectory.csv"), encoding="utf-8")))
    if not rows:
        raise SystemExit("trajectory.csv is empty")
    out: dict[str, np.ndarray] = {}
    for key in rows[0]:
        values = []
        for row in rows:
            text = (row.get(key) or "").strip()
            if text == "":
                values.append(np.nan)
            else:
                try:
                    values.append(float(text))
                except ValueError:
                    values.append(np.nan)
        out[key] = np.array(values, dtype=float)
    return out


def stats(name: str, values: np.ndarray, unit: str) -> str:
    values = values[np.isfinite(values)]
    if values.size == 0:
        return f"  {name:<12s} (no samples)"
    p50, p90, p95, p99 = np.percentile(values, [50, 90, 95, 99])
    return (
        f"  {name:<12s} n={values.size:5d}  p50={p50:5.3f}  p90={p90:5.3f}  "
        f"p95={p95:5.3f}  p99={p99:5.3f}  max={values.max():5.3f} {unit}"
    )


def threshold_table(title: str, values: np.ndarray) -> None:
    values = values[np.isfinite(values)]
    print(title)
    if values.size == 0:
        print("  (no samples)")
        return
    print("    threshold   %below   %above")
    for t in CANDIDATES:
        below = float(np.mean(values < t)) * 100.0
        print(f"    {t:8.2f}   {below:6.1f}%  {100.0 - below:6.1f}%")


def sign_flips(x: np.ndarray) -> int:
    """How often the command reverses while the robot is stationary (rocking metric)."""
    signs = np.sign(x[np.isfinite(x) & (np.abs(x) > 1e-4)])
    if signs.size < 2:
        return 0
    return int(np.sum(np.diff(signs) != 0))


def parked_rows(stationary: np.ndarray, min_run: int, margin: int) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Rows well inside a contiguous stationary run.

    A single stationary sample on the ramp into or out of motion tells us nothing about the
    hold behaviour (the policy is asking for 1.5 m/s while the chassis catches up), and a short
    "stationary" window is usually the robot pushing against something. Only runs of at least
    ``min_run`` samples contribute, and ``margin`` samples at each end are dropped.
    """
    mask = np.zeros_like(stationary, dtype=bool)
    runs: list[tuple[int, int]] = []
    i, n = 0, len(stationary)
    while i < n:
        if not stationary[i]:
            i += 1
            continue
        j = i
        while j < n and stationary[j]:
            j += 1
        if j - i >= min_run:
            runs.append((i, j))
            lo, hi = i + margin, j - margin
            if hi > lo:
                mask[lo:hi] = True
        i = j
    return mask, runs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("session", nargs="?", default="~/nav_logs/latest")
    parser.add_argument("--stationary-speed", type=float, default=0.05,
                        help="odom speed below which the robot counts as stationary (m/s, default 0.05)")
    parser.add_argument("--near-goal", type=float, default=1.0,
                        help="goal_dist below which a row counts as 'at the goal' (m, default 1.0)")
    parser.add_argument("--out", default="cmd_deadband.png", help="figure path (default cmd_deadband.png)")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    session = resolve_session(args.session)
    d = load_columns(session)
    print(f"session: {session}  ({len(d['frame_idx'])} rows)")

    speed = d.get("speed_mps", np.full(len(d["frame_idx"]), np.nan))
    gate = d.get("motion_enabled", np.full(len(d["frame_idx"]), np.nan))
    # `nav_state` is a string column, so load_columns turned it into NaN; read it as text.
    with open(os.path.join(session, "trajectory.csv"), encoding="utf-8") as handle:
        states = [row.get("nav_state", "") for row in csv.DictReader(handle)]
    running = np.array([s == "running" for s in states], dtype=bool)

    # Rows the policy was actually driving in: gate open, state running.
    driven = (gate == 1) & running & np.isfinite(speed)
    print(f"rows with gate open + state running: {int(driven.sum())}")
    if not driven.any():
        print("no driven rows; nothing to tune")
        return 1

    stationary_all = driven & (speed < args.stationary_speed)
    cmd_vx = d["cmd_vx"]
    cmd_wz = d["cmd_wz"]
    raw_vx = d.get("raw_cmd_vx", np.full(len(cmd_vx), np.nan))
    raw_vy = d.get("raw_cmd_vy", np.full(len(cmd_vx), np.nan))
    raw_wz = d.get("raw_cmd_wz", np.full(len(cmd_vx), np.nan))
    has_raw = bool(np.isfinite(raw_vx).any())
    t_epoch = d["epoch_sec"]
    dt = float(np.median(np.diff(t_epoch))) if len(t_epoch) > 2 else 0.2
    rate = 1.0 / max(dt, 1e-6)
    min_run = max(3, int(round(2.0 * rate)))
    margin = max(1, int(round(0.5 * rate)))
    stationary, runs = parked_rows(stationary_all, min_run, margin)
    print(
        f"stationary samples (speed < {args.stationary_speed} m/s): {int(stationary_all.sum())}; "
        f"kept inside runs >= 2 s, 0.5 s margins: {int(stationary.sum())}"
    )
    for start, end in runs[:12]:
        seg = slice(start, end)
        v = np.abs(cmd_vx[seg])
        v = v[np.isfinite(v)]
        w = np.abs(cmd_wz[seg])
        w = w[np.isfinite(w)]
        print(
            f"  t={t_epoch[start] - t_epoch[0]:6.1f}..{t_epoch[end - 1] - t_epoch[0]:6.1f} s "
            f"({end - start:3d} rows)  |cmd_vx| p50={np.median(v) if v.size else float('nan'):.3f} "
            f"p95={np.percentile(v, 95) if v.size else float('nan'):.3f} max={v.max() if v.size else float('nan'):.3f}"
            f"  |cmd_wz| p95={np.percentile(w, 95) if w.size else float('nan'):.3f}"
        )
    if len(runs) > 12:
        print(f"  ... {len(runs) - 12} more")

    print("\n=== stationary rows: published command ===")
    print(stats("|cmd_vx|", np.abs(cmd_vx[stationary]), "m/s"))
    print(stats("|cmd_vy|", np.abs(d["cmd_vy"][stationary]), "m/s"))
    print(stats("|cmd_wz|", np.abs(cmd_wz[stationary]), "rad/s"))
    print(f"  vx sign flips while stationary: {sign_flips(cmd_vx[stationary])}")

    if has_raw:
        print("\n=== stationary rows: policy command (pre-low-pass) ===")
        print(stats("|policy vx|", np.abs(raw_vx[stationary]), "m/s"))
        print(stats("|policy vy|", np.abs(raw_vy[stationary]), "m/s"))
        print(stats("|policy wz|", np.abs(raw_wz[stationary]), "rad/s"))
        print(f"  policy vx sign flips while stationary: {sign_flips(raw_vx[stationary])}")
        threshold_table("  policy |vx| distribution while stationary:", np.abs(raw_vx[stationary]))
        threshold_table("  policy |wz| distribution while stationary:", np.abs(raw_wz[stationary]))
    else:
        print("\n(raw_cmd_* is empty: the node was not publishing /path_aware/policy_cmd in this run)")

    goal_dist = d.get("goal_dist", np.full(len(cmd_vx), np.nan))
    near = driven & np.isfinite(goal_dist) & (goal_dist < args.near_goal)
    print(f"\nrows within {args.near_goal:.1f} m of the goal: {int(near.sum())}")
    if near.any():
        print(stats("|cmd_vx|", np.abs(cmd_vx[near]), "m/s"))
        print(stats("|cmd_wz|", np.abs(cmd_wz[near]), "rad/s"))
        if has_raw:
            print(stats("|policy vx|", np.abs(raw_vx[near]), "m/s"))
            print(stats("|policy wz|", np.abs(raw_wz[near]), "rad/s"))

    # The deadband is applied to the *published* (low-pass filtered) command, so tune it on that
    # stream. The pre-low-pass policy command is much larger and would push the threshold too high.
    values = np.abs(cmd_vx[stationary])
    values = values[np.isfinite(values)]
    w_values = np.abs(cmd_wz[stationary])
    w_values = w_values[np.isfinite(w_values)]
    print("\n=== suggested parameters ===")
    if values.size:
        v = round(float(np.percentile(values, 95)) + 0.005, 2)
        w = round(float(np.percentile(w_values, 95)) + 0.005, 2) if w_values.size else 0.05
        print(f"  cmd_deadband_v: {v:.2f}   (published |vx| p95 while stationary)")
        print(f"  cmd_deadband_w: {w:.2f}   (published |wz| p95 while stationary)")
        if has_raw:
            print(
                f"  （低通前的策略指令 p95 = {float(np.percentile(np.abs(raw_vx[stationary][np.isfinite(raw_vx[stationary])]), 95)):.2f} m/s；"
                "死区作用在低通之后，所以按发布值选）"
            )
        print("  cmd_deadband_exit: 2.0   (放行门槛 = 阈值 x exit；抖就把 exit 调大，迟钝就调小)")
        print("  确认方法：同一个场景再录一次，看 stationary 段 cmd_vx 是否恒 0、goal_reached 是否出现。")
    else:
        print("  not enough samples")

    if not args.no_plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib not available; skipping the figure")
            return 0
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
        ax[0].hist(values, bins=60, range=(0, max(0.25, float(values.max()) if values.size else 0.25)))
        for t in CANDIDATES:
            ax[0].axvline(t, color="tab:red", lw=0.6, alpha=0.5)
            ax[0].text(t, ax[0].get_ylim()[1] * 0.95, f"{t:g}", rotation=90, fontsize=6,
                       ha="right", va="top", color="tab:red")
        ax[0].set_xlabel("published |vx| while stationary (m/s)")
        ax[0].set_ylabel("rows")
        ax[0].set_title("deadband candidates")
        t = d["epoch_sec"] - d["epoch_sec"][0]
        show = driven
        ax[1].plot(t[show], cmd_vx[show], lw=0.8, label="cmd_vx (published)")
        if has_raw:
            ax[1].plot(t[show], raw_vx[show], lw=0.6, alpha=0.7, label="policy vx")
        ax[1].plot(t[show], speed[show], lw=0.6, alpha=0.6, label="odom speed")
        for g in (0.05, -0.05):
            ax[1].axhline(g, color="k", lw=0.4, ls=":")
        ax[1].set_xlabel("t (s)")
        ax[1].set_title("commands vs measured speed")
        ax[1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.expanduser(args.out), dpi=110)
        print(f"  figure -> {os.path.expanduser(args.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
