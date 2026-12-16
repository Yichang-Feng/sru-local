#!/usr/bin/env python3
"""分析 SRU 单点模式的记录，判断 S 形绕行更像策略问题还是定位问题。

输入：sru_record.py 产生的会话目录。

输出（写到 <session>/analysis/）：
    metrics.json      所有指标
    REPORT.md         中文报告（含证据与判断）
    *.png             轨迹、时序、频谱、速度观测一致性等图（有 matplotlib 时）

用法：
    python3 sru_ws/tools/analyze_sru_run.py <session_dir>
    python3 sru_ws/tools/analyze_sru_run.py <session_dir> --replay

判断逻辑（报告会逐条给出证据）：
  1. 策略输入的速度观测是否与 odom 的 base 系 twist 一致；
  2. 目标方位角的高频抖动中有多少可以由 odom 航向抖动解释；
  3. 航向抖动是否被 IMU 角速度交叉验证（定位噪声 vs 真实转动）；
  4. 方位角平滑但 cmd_wz / 横向偏移仍在摆动 -> 策略/深度输入问题；
  5. 深度中心空洞/近点与 cmd_wz 的联动 -> 感知诱发绕行。
  这四项只是证据；最终归因仍建议按 README 的 A/B 流程跑 3~5 次。
"""

import argparse
import csv
import glob
import json
import math
import os
import sys

import numpy as np

EPS = 1e-9
BASE_FRAMES = {'base_link', 'base', 'base_footprint', 'body', 'imu'}

# ----------------------------------------------------------------------------
# 数据读取
# ----------------------------------------------------------------------------


def load_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def load_jsonl(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def fnum(value, default=np.nan):
    try:
        if value is None or value == '':
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def col(rows, key, default=np.nan):
    return np.array([fnum(r.get(key), default) for r in rows], dtype=float)


def quat_to_yaw(qw, qx, qy, qz):
    return np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def wrap_deg(angle):
    return (angle + 180.0) % 360.0 - 180.0


def moving_average(x, window):
    x = np.asarray(x, dtype=float)
    if window <= 1 or x.size == 0:
        return x.copy()
    kernel = np.ones(int(window), dtype=float) / float(window)
    pad = int(window) // 2
    padded = np.pad(x, (pad, pad), mode='edge')
    return np.convolve(padded, kernel, mode='same')[pad:pad + x.size]


def moving_average_time(t, x, window_s):
    """按时间窗口（秒）滑动平均，适合非均匀采样。"""
    t = np.asarray(t, dtype=float)
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(t) & np.isfinite(x)
    if ok.sum() < 3:
        return x.copy()
    order = np.argsort(t[ok])
    ts = t[ok][order]
    xs = x[ok][order]
    cs = np.concatenate([[0.0], np.cumsum(xs)])
    lo = np.searchsorted(ts, ts - window_s / 2.0, side='left')
    hi = np.searchsorted(ts, ts + window_s / 2.0, side='right')
    mean = (cs[hi] - cs[lo]) / np.maximum(hi - lo, 1)
    out = np.interp(t, ts, mean)
    out[~np.isfinite(x)] = np.nan
    return out


def _cumtrapz(y, x):
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(y)
    if y.size > 1:
        out[1:] = np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(x))
    return out


def assign_segments(steps, goals):
    """按 base 相对点把策略步切成独立的目标段（跨目标或长时间停顿即分段）。"""
    base = sorted([g for g in goals if g.get('frame_id') in BASE_FRAMES],
                  key=lambda g: fnum(g.get('host_t')))
    segs = []
    cur = None
    last_t = None
    for s in steps:
        t = fnum(s.get('host_t'))
        gt, gi = None, None
        for idx, g in enumerate(base):
            tg = fnum(g.get('host_t'))
            if np.isfinite(tg) and tg <= t:
                gt, gi = tg, idx
        new_seg = (cur is None or gt != cur['goal_t']
                   or (last_t is not None and t - last_t > 2.0))
        if new_seg:
            cur = {'goal_t': gt, 'goal_index': gi, 'steps': []}
            segs.append(cur)
        cur['steps'].append(s)
        last_t = t
    return segs


def segment_metrics(seg, ow, imu_rows=None, gz_bias=0.0):
    """单个目标段的轨迹/方位/指令/抖动指标。"""
    ss = seg['steps']
    out = {
        'goal_index': seg.get('goal_index'),
        'goal_t': seg.get('goal_t'),
        'steps': len(ss),
    }
    if len(ss) < 2:
        return out
    t = np.array([float(s['host_t']) for s in ss])
    pos = np.array([[fnum(v) for v in (s.get('pos_w') or [np.nan, np.nan])[:2]] for s in ss])
    if not np.all(np.isfinite(pos)):
        return out
    out['duration_s'] = float(t[-1] - t[0])
    out['start_xy'] = pos[0].tolist()
    out['end_xy'] = pos[-1].tolist()
    tw = ss[0].get('target_w')
    target = np.array([fnum(v) for v in tw[:2]]) if tw else None
    if target is not None and np.all(np.isfinite(target)):
        out['target_xy'] = target.tolist()
        out['target_dist_start_m'] = float(np.linalg.norm(target - pos[0]))
        out['final_dist_m'] = float(np.linalg.norm(target - pos[-1]))
    out['path_length_m'] = float(np.sum(np.linalg.norm(np.diff(pos, axis=0), axis=1)))
    out['mean_speed_mps'] = out['path_length_m'] / max(out['duration_s'], EPS)
    if target is not None:
        vec = target - pos[0]
        dist = float(np.linalg.norm(vec))
        if dist > 0.2:
            u = vec / dist
            lat = u[0] * (pos[:, 1] - pos[0, 1]) - u[1] * (pos[:, 0] - pos[0, 0])
            lat_s = moving_average(lat, 3)
            extrema = local_extrema(lat_s)
            min_swing = max(0.05, 0.15 * float(np.max(lat) - np.min(lat) + EPS))
            swings = [abs(float(lat_s[b] - lat_s[a]))
                      for a, b in zip(extrema[:-1], extrema[1:])
                      if abs(float(lat_s[b] - lat_s[a])) >= min_swing]
            out.update({
                'straight_line_m': dist,
                'lateral_rms_m': float(np.sqrt(np.mean(lat ** 2))),
                'lateral_min_m': float(np.min(lat)),
                'lateral_max_m': float(np.max(lat)),
                'lateral_range_m': float(np.max(lat) - np.min(lat)),
                'lateral_zero_crossings': zero_crossings(lat_s, deadband=0.03),
                'swing_count': len(swings),
                'swing_amplitude_mean_m': float(np.mean(swings)) if swings else 0.0,
                'lateral_dominant_period_s': (dominant_period(t, lat) or {}).get('period_s'),
            })
    # 目标方位与指令
    tb = np.array([[fnum(v) for v in (s.get('target_b') or [np.nan] * 3)[:2]] for s in ss])
    ok = np.all(np.isfinite(tb), axis=1)
    twist = np.array([[fnum(v) for v in (s.get('twist') or [np.nan] * 3)[:3]] for s in ss])
    if ok.sum() >= 3:
        beta = np.degrees(np.arctan2(tb[ok, 1], tb[ok, 0]))
        tb_t = t[ok]
        beta_hf = beta - moving_average_time(tb_t, beta, 1.0)
        wz = twist[ok, 2]
        wz_hf = wz - moving_average_time(tb_t, wz, 1.0)
        out.update({
            'bearing_range_deg': float(np.max(beta) - np.min(beta)),
            'bearing_hf_std_deg': float(np.std(beta_hf)),
            'cmd_wz_mean_abs': float(np.mean(np.abs(wz))),
            'cmd_wz_rms_dps': float(np.degrees(np.sqrt(np.mean(wz ** 2)))),
            'cmd_wz_peak_dps': float(np.degrees(np.max(np.abs(wz)))),
            'cmd_wz_hf_std': float(np.std(wz_hf)),
            'cmd_wz_zero_crossings': zero_crossings(wz, deadband=0.05),
            'cmd_wz_saturation_frac': float(np.mean(np.abs(wz) > 0.9)),
            'corr_bearing_cmd_wz': corr_lag(tb_t, beta, wz),
            'cmd_wz_period_s': (dominant_period(tb_t, wz) or {}).get('period_s'),
        })
    # 速度观测一致性（策略输入 vs odom 原始 twist）
    fed = np.array([[fnum(v) for v in (s.get('lin_vel') or [np.nan] * 3)[:2]] for s in ss])
    raw = np.array([[fnum(v) for v in (s.get('odom_twist_raw') or [np.nan] * 6)[:2]] for s in ss])
    good = np.all(np.isfinite(fed), axis=1) & np.all(np.isfinite(raw), axis=1)
    if good.sum() >= 3:
        nf = np.linalg.norm(fed[good], axis=1)
        nr = np.linalg.norm(raw[good], axis=1)
        cos = np.sum(fed[good] * raw[good], axis=1) / (nf * nr + EPS)
        ang = np.degrees(np.arccos(np.clip(cos, -1, 1)))
        out['vel_input_dir_err_deg'] = float(np.mean(ang))
        out['vel_input_dir_err_max_deg'] = float(np.max(ang))
    dts = np.diff(t)
    dts = dts[(dts > 0) & (dts < 1.0)]
    if dts.size:
        out['control_period_mean_ms'] = float(1000.0 * np.mean(dts))
        out['control_period_p95_ms'] = float(1000.0 * np.percentile(dts, 95))
    # 段内定位抖动（1 s 时间窗）
    if ow['t'].size:
        m = (ow['t'] >= t[0]) & (ow['t'] <= t[-1])
        if m.sum() >= 10:
            yaww = np.unwrap(np.radians(ow['yaw_deg'][m]))
            tt = ow['t'][m]
            yaw_hf = yaww - moving_average_time(tt, yaww, 1.0)
            xh = ow['x'][m] - moving_average_time(tt, ow['x'][m], 1.0)
            yh = ow['y'][m] - moving_average_time(tt, ow['y'][m], 1.0)
            out['odom_yaw_hf_std_deg'] = float(np.degrees(np.std(yaw_hf)))
            out['odom_pos_hf_std_m'] = float(np.sqrt(np.mean(xh ** 2 + yh ** 2)))
            out['odom_yaw_range_deg'] = float(np.degrees(yaww.max() - yaww.min()))
            # 相机相关航向摆动：odom 角速度（z 轴）重采样到 5 Hz 后统计
            wz_o = ow['tw_ang_z'][m]
            good_w = np.isfinite(wz_o)
            if good_w.sum() >= 3:
                tu = np.arange(t[0], t[-1] + 1e-9, 0.2)
                wz_u = np.interp(tu, tt[good_w], wz_o[good_w])
                out['actual_wz_rms_dps'] = float(np.degrees(np.sqrt(np.mean(wz_u ** 2))))
                out['actual_wz_peak_dps'] = float(np.degrees(np.max(np.abs(wz_u))))
                out['actual_wz_std_dps'] = float(np.degrees(np.std(wz_u)))
                out['actual_wz_zero_crossings'] = zero_crossings(wz_u, deadband=0.05)
                if wz_u.size > 1:
                    out['yaw_accel_rms_dps2'] = float(
                        np.degrees(np.sqrt(np.mean((np.diff(wz_u) / 0.2) ** 2))))
            if imu_rows and len(imu_rows) >= 5:
                ti = col(imu_rows, 'host_t')
                gz = col(imu_rows, 'gz')
                mi = (ti >= t[0]) & (ti <= t[-1]) & np.isfinite(gz)
                if mi.sum() >= 5:
                    imu_dyaw = float(np.sum(0.5 * ((gz[mi] - gz_bias)[1:] + (gz[mi] - gz_bias)[:-1]) * np.diff(ti[mi])))
                    odom_dyaw = float(yaww[-1] - yaww[0])
                    out['imu_yaw_change_deg'] = float(np.degrees(imu_dyaw))
                    out['odom_yaw_change_deg'] = float(np.degrees(odom_dyaw))
                    if abs(imu_dyaw) > math.radians(2.0):
                        out['imu_odom_yaw_ratio'] = float(odom_dyaw / imu_dyaw)
                    out['imu_odom_yaw_residual_deg'] = float(np.degrees(odom_dyaw - imu_dyaw))
    return out


def estimate_camera_geometry(data, max_frames=6):
    """从策略输入的 40x64 深度图拟合地面，估计实机相机俯仰/高度（默认 RealSense 内参）。"""
    di = data.get('depth_index') or []
    if not di:
        return {}
    # 优先使用会话记录的 camera_info；没有则按部署 RealSense 640x480 默认值。
    ci = data.get('camera_info') or {}
    K = ci.get('k')
    if K and len(K) >= 9 and ci.get('width') and ci.get('height'):
        fx0, fy0, cx0, cy0 = float(K[0]), float(K[4]), float(K[2]), float(K[5])
        W0, H0 = int(ci['width']), int(ci['height'])
        src = f"camera_info {W0}x{H0}"
    else:
        fx0, fy0, cx0, cy0 = 387.0457, 387.0457, 317.9153, 244.0599
        W0, H0 = 640, 480
        src = 'assumed RealSense 640x480'
    fx, fy = fx0 * 64.0 / W0, fy0 * 40.0 / H0
    cx, cy = cx0 * 64.0 / W0, cy0 * 40.0 / H0
    rows = [r for r in di if r.get('file')]
    picks = rows[::max(1, len(rows) // max_frames)][:max_frames]
    us, vs = np.meshgrid(np.arange(64), np.arange(40))
    estimates = []
    for r in picks:
        try:
            depth = np.load(os.path.join(data['session_dir'], r['file'])).astype(np.float64)
        except Exception:
            continue
        valid = (depth > 0.4) & (depth < 6.0) & (vs >= 24)
        if valid.sum() < 50:
            continue
        x = (us - cx) * depth / fx
        y = (vs - cy) * depth / fy
        P = np.stack([x[valid], y[valid], depth[valid]], axis=1)
        for _ in range(3):
            c = P.mean(axis=0)
            _, _, vh = np.linalg.svd(P - c)
            n = vh[-1]
            dist = np.abs((P - c) @ n)
            keep = dist < max(0.05, 3.0 * np.median(dist) + 1e-6)
            P = P[keep]
        if len(P) < 30:
            continue
        c = P.mean(axis=0)
        _, _, vh = np.linalg.svd(P - c)
        n = vh[-1]
        if n[1] > 0:
            n = -n
        pitch = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(n, np.array([0.0, -1.0, 0.0])))))))
        estimates.append((pitch, abs(float(np.dot(n, c)))))
    if not estimates:
        return {}
    est = np.asarray(estimates)
    return {
        'floor_pitch_deg': float(np.median(est[:, 0])),
        'camera_height_m': float(np.median(est[:, 1])),
        'frames_used': int(est.shape[0]),
        'assumed_intrinsics': {'fx': fx, 'fy': fy, 'cx': cx, 'cy': cy, 'source': src + ' scaled to 64x40'},
        'source_aspect': float(W0) / float(H0),
        'policy_aspect': 64.0 / 40.0,
        'aspect_stretch': float((64.0 / W0) / (40.0 / H0)),
        'real_hfov_deg': float(np.degrees(2.0 * math.atan(32.0 / fx))),
        'real_vfov_deg': float(np.degrees(2.0 * math.atan(20.0 / fy))),
        'training_pitch_deg': 20.0,
        'training_hfov_deg': 105.8,
        'training_vfov_deg': 79.1,
    }


def detect_twist_frame(ow, segs):
    """用 odom 自带 twist 的 1 s 位移积分判定 twist 是 base 系还是 world 系。"""
    t, x, y = ow['t'], ow['x'], ow['y']
    if t.size < 10:
        return {}
    yaw = np.unwrap(np.radians(ow['yaw_deg']))
    vx, vy = ow['tw_lin_x'], ow['tw_lin_y']
    valid = (np.isfinite(t) & np.isfinite(x) & np.isfinite(y) & np.isfinite(yaw)
             & np.isfinite(vx) & np.isfinite(vy))
    t, x, y, yaw, vx, vy = t[valid], x[valid], y[valid], yaw[valid], vx[valid], vy[valid]
    if t.size < 10:
        return {}
    task = np.zeros(t.size, dtype=bool)
    for seg in segs:
        ss = seg['steps']
        if len(ss) >= 2:
            task |= (t >= float(ss[0]['host_t'])) & (t <= float(ss[-1]['host_t']))
    if task.sum() < 10:
        return {}
    # raw 当作 base：world displacement = ∫ R(yaw)·raw
    wx = np.cos(yaw) * vx - np.sin(yaw) * vy
    wy = np.sin(yaw) * vx + np.cos(yaw) * vy
    cx_raw, cy_raw = _cumtrapz(wx, t), _cumtrapz(wy, t)
    # raw 当作 world：控制器转成 body 再积分回 world，等价于 ∫ raw
    cx_leg, cy_leg = _cumtrapz(vx, t), _cumtrapz(vy, t)
    window_s = 1.0
    errs = {'raw': [], 'legacy': []}
    ratios = {'raw': [], 'legacy': []}
    for i in range(t.size):
        if t[i] - t[0] < window_s:
            continue
        j = int(np.searchsorted(t, t[i] - window_s, side='right')) - 1
        if j < 0 or not (task[i] and task[j]):
            continue
        ax, ay = x[i] - x[j], y[i] - y[j]
        na = math.hypot(ax, ay)
        if na < 0.08:
            continue
        for name, cx, cy in (('raw', cx_raw, cy_raw), ('legacy', cx_leg, cy_leg)):
            px, py = cx[i] - cx[j], cy[i] - cy[j]
            npred = math.hypot(px, py)
            if npred < 1e-6:
                continue
            c = max(-1.0, min(1.0, (ax * px + ay * py) / (na * npred)))
            errs[name].append(math.degrees(math.acos(c)))
            ratios[name].append(npred / na)
    if not errs['raw']:
        return {}
    raw_mean = float(np.mean(errs['raw']))
    leg_mean = float(np.mean(errs['legacy']))
    if raw_mean <= 15.0 and raw_mean <= leg_mean:
        detected = 'base'
    elif leg_mean <= 15.0 and leg_mean < raw_mean:
        detected = 'world'
    else:
        detected = 'unknown'
    return {
        'window_s': window_s,
        'windows': len(errs['raw']),
        'raw_vs_displacement_angle_deg': raw_mean,
        'legacy_vs_displacement_angle_deg': leg_mean,
        'raw_vs_displacement_speed_ratio': float(np.mean(ratios['raw'])),
        'legacy_vs_displacement_speed_ratio': float(np.mean(ratios['legacy'])),
        'detected_twist_frame': detected,
    }


def zero_crossings(x, deadband=0.0):
    x = np.asarray(x, dtype=float)
    if x.size < 2:
        return 0
    sign = np.sign(np.where(np.abs(x) < deadband, 0.0, x))
    sign = sign[sign != 0]
    if sign.size < 2:
        return 0
    return int(np.count_nonzero(np.diff(sign) != 0))


def local_extrema(y):
    """返回序列内部极值点下标（相邻差分变号）。"""
    y = np.asarray(y, dtype=float)
    idx = []
    for i in range(1, len(y) - 1):
        if (y[i] - y[i - 1]) * (y[i + 1] - y[i]) < 0:
            idx.append(i)
    return idx


def dominant_period(t, y, fmin=0.1, fmax=3.0):
    """对非均匀序列插值到 10 Hz 后做 FFT，返回主频周期与幅值。"""
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(t) & np.isfinite(y)
    t, y = t[ok], y[ok]
    if t.size < 8 or (t[-1] - t[0]) < 2.0:
        return None
    order = np.argsort(t)
    t, y = t[order], y[order]
    tu = np.arange(t[0], t[-1], 0.1)
    if tu.size < 8:
        return None
    yu = np.interp(tu, t, y)
    yu = yu - np.polyval(np.polyfit(tu - tu[0], yu, 1), tu - tu[0])
    win = np.hanning(yu.size)
    spec = np.abs(np.fft.rfft(yu * win))
    freqs = np.fft.rfftfreq(yu.size, d=0.1)
    band = (freqs >= fmin) & (freqs <= fmax)
    if not np.any(band):
        return None
    k = np.argmax(spec[band])
    f_peak = freqs[band][k]
    if f_peak <= 0:
        return None
    return {
        'period_s': float(1.0 / f_peak),
        'freq_hz': float(f_peak),
        'amplitude': float(spec[band][k] / max(np.max(spec), EPS)),
    }


def corr_lag(t, a, b, max_lag_s=1.2):
    """在 ±max_lag 内对齐两条非均匀序列，返回最佳滞后与相关系数。"""
    t = np.asarray(t, dtype=float)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 8 or t[-1] - t[0] < 1.0:
        return {'lag_s': None, 'corr': None}
    t, a, b = t[ok], a[ok], b[ok]
    dt = 0.1
    tu = np.arange(t[0], t[-1], dt)
    au = np.interp(tu, t, a)
    bu = np.interp(tu, t, b)
    au = au - au.mean()
    bu = bu - bu.mean()
    if np.std(au) < EPS or np.std(bu) < EPS:
        return {'lag_s': None, 'corr': None}
    best = {'lag_s': 0.0, 'corr': -2.0}
    for lag in np.arange(-max_lag_s, max_lag_s + 1e-9, dt):
        shift = int(round(lag / dt))
        if shift > 0:
            x, y = au[:-shift], bu[shift:]
        elif shift < 0:
            x, y = au[-shift:], bu[:shift]
        else:
            x, y = au, bu
        if x.size < 8:
            continue
        c = float(np.corrcoef(x, y)[0, 1])
        if c > best['corr']:
            best = {'lag_s': float(lag), 'corr': c}
    if best['corr'] < -1.5:
        return {'lag_s': None, 'corr': None}
    return best


# ----------------------------------------------------------------------------
# 指标计算
# ----------------------------------------------------------------------------


def pick_task_window(policy_steps, odom_world, cmd_rows):
    """优先用策略步 state=running 的时间窗，否则用非零 /cmd_vel。"""
    if policy_steps:
        running = [s for s in policy_steps
                   if str(s.get('state', '')).lower() == 'running'
                   and np.isfinite(fnum(s.get('host_t')))]
        if running:
            t0 = min(float(s['host_t']) for s in running)
            t1 = max(float(s['host_t']) for s in running)
            return t0, t1, 'policy_steps.state==running'
    if cmd_rows:
        active = [r for r in cmd_rows if max(abs(fnum(r.get('vx'), 0.0)),
                                             abs(fnum(r.get('vy'), 0.0)),
                                             abs(fnum(r.get('wz'), 0.0))) > 1e-3]
        if active:
            return (min(fnum(r['host_t']) for r in active),
                    max(fnum(r['host_t']) for r in active),
                    '/cmd_vel != 0')
    if odom_world:
        return fnum(odom_world[0]['host_t']), fnum(odom_world[-1]['host_t']), 'whole_odom'
    return None


def load_session(session_dir):
    data = {
        'session_dir': session_dir,
        'meta': {},
        'summary': {},
        'odom_world': load_csv(os.path.join(session_dir, 'odom_world.csv')),
        'odom_map': load_csv(os.path.join(session_dir, 'odom_map.csv')),
        'imu': load_csv(os.path.join(session_dir, 'imu.csv')),
        'cmd': load_csv(os.path.join(session_dir, 'cmd.csv')),
        'marker': load_csv(os.path.join(session_dir, 'target_marker.csv')),
        'goals': load_jsonl(os.path.join(session_dir, 'goals.jsonl')),
        'steps': load_jsonl(os.path.join(session_dir, 'policy_steps.jsonl')),
        'status': load_csv(os.path.join(session_dir, 'status.csv')),
        'loc_status': load_jsonl(os.path.join(session_dir, 'loc_status.jsonl')),
        'depth_index': load_csv(os.path.join(session_dir, 'depth_index.csv')),
    }
    for name in ('meta.json', 'summary.json', 'camera_info.json'):
        path = os.path.join(session_dir, name)
        if os.path.exists(path):
            try:
                with open(path, encoding='utf-8') as f:
                    data[name.split('.')[0]] = json.load(f)
            except json.JSONDecodeError:
                data[name.split('.')[0]] = {}
    return data


def odom_series(rows):
    return {
        't': col(rows, 'host_t'),
        'stamp': col(rows, 'stamp'),
        'x': col(rows, 'x'),
        'y': col(rows, 'y'),
        'z': col(rows, 'z'),
        'yaw_deg': col(rows, 'yaw_deg'),
        'tw_lin_x': col(rows, 'tw_lin_x'),
        'tw_lin_y': col(rows, 'tw_lin_y'),
        'tw_ang_z': col(rows, 'tw_ang_z'),
    }


def compute_metrics(data):
    warnings = []
    steps = [s for s in data['steps']
             if s.get('state') == 'running' and np.isfinite(fnum(s.get('host_t')))]
    odom_w = data['odom_world']
    window = pick_task_window(steps, odom_w, data['cmd'])
    if not window:
        raise SystemExit('没有可用数据：既没有 policy_steps，也没有 odom/cmd。')
    t0, t1, window_src = window
    if t1 - t0 < 1.0:
        warnings.append(f'任务时间窗只有 {t1 - t0:.2f}s，统计意义有限。')
    metrics = {
        'session': data.get('meta', {}).get('session', os.path.basename(data['session_dir'])),
        'note': data.get('meta', {}).get('note', ''),
        'window': {'t0': t0, 't1': t1, 'duration_s': t1 - t0, 'source': window_src},
        'counts': {
            'policy_steps': len(data['steps']),
            'policy_steps_running': len(steps),
            'odom_world': len(data['odom_world']),
            'odom_map': len(data['odom_map']),
            'imu': len(data['imu']),
            'cmd': len(data['cmd']),
            'depth_frames': len(data['depth_index']),
            'goals': len(data['goals']),
        },
        'warnings': warnings,
    }

    # ---- 按目标分段（单点模式可能连续下发多个点）----
    ow_all = odom_series(odom_w)
    segs = assign_segments(steps, data['goals'])
    metrics['segment_count'] = len(segs)
    if len(segs) > 1:
        warnings.append(
            f'检测到 {len(segs)} 个顺序目标段；整段拼接的横向偏差没有物理意义，'
            '请以“按目标分段”表格为准。')
    gz_bias = 0.0
    if data['imu']:
        ti = col(data['imu'], 'host_t')
        gz = col(data['imu'], 'gz')
        if ow_all['t'].size:
            speed = np.hypot(ow_all['tw_lin_x'], ow_all['tw_lin_y'])
            quiet = speed < 0.03
            if quiet.sum() >= 10 and ti.size >= 3 and np.isfinite(gz).any():
                gz_quiet = np.interp(ow_all['t'][quiet], ti, gz)
                gz_bias = float(np.median(gz_quiet))
            elif np.isfinite(gz).any():
                gz_bias = float(np.nanmedian(gz))
    metrics['segments'] = [
        segment_metrics(seg, ow_all, data['imu'], gz_bias) for seg in segs
    ]

    # ---- 轨迹与 S 形指标（优先 policy_steps，其次 odom_world）----
    if len(steps) >= 5:
        st = np.array([float(s['host_t']) for s in steps])
        pos = np.array([[fnum(v) for v in s.get('pos_w', [np.nan, np.nan])[:2]] for s in steps])
        pos_valid = np.all(np.isfinite(pos), axis=1)
        mask = (st >= t0) & (st <= t1) & pos_valid
        t_tr, xy = st[mask], pos[mask]
        source = 'policy_steps.pos_w'
    else:
        ow = odom_series(odom_w)
        mask = (ow['t'] >= t0) & (ow['t'] <= t1) & np.isfinite(ow['x']) & np.isfinite(ow['y'])
        t_tr, xy = ow['t'][mask], np.column_stack([ow['x'][mask], ow['y'][mask]])
        source = 'odom_world'

    goal_world = None
    based_on = None
    if len(steps) >= 1:
        for s in steps:
            tw = s.get('target_w')
            if tw and np.all(np.isfinite([fnum(v) for v in tw[:2]])):
                goal_world = np.array([fnum(tw[0]), fnum(tw[1])])
                based_on = 'policy_steps.target_w'
                break
    if goal_world is None:
        goals = [g for g in data['goals'] if g.get('frame_id', '') in ('base_link', 'base', 'base_footprint', 'body', 'imu')]
        if goals and len(t_tr) > 0:
            g = goals[0]
            xy_odom = odom_series(odom_w)
            if xy_odom['t'].size:
                i = int(np.argmin(np.abs(xy_odom['t'] - float(g['host_t']))))
                yaw = math.radians(xy_odom['yaw_deg'][i])
                gx, gy = fnum(g['x']), fnum(g['y'])
                goal_world = np.array([
                    xy_odom['x'][i] + math.cos(yaw) * gx - math.sin(yaw) * gy,
                    xy_odom['y'][i] + math.sin(yaw) * gx + math.cos(yaw) * gy,
                ])
                based_on = 'first_base_goal transformed with odom at receipt'

    trajectory = {}
    if len(t_tr) >= 3:
        p0 = xy[0]
        if goal_world is not None:
            vec = goal_world - p0
        else:
            vec = xy[-1] - p0
        path_len = float(np.sum(np.linalg.norm(np.diff(xy, axis=0), axis=1)))
        straight = float(np.linalg.norm(vec))
        trajectory['source'] = source
        trajectory['start_xy'] = p0.tolist()
        trajectory['goal_xy'] = goal_world.tolist() if goal_world is not None else None
        trajectory['goal_source'] = based_on
        trajectory['path_length_m'] = path_len
        trajectory['straight_line_m'] = straight
        trajectory['duration_s'] = float(t_tr[-1] - t_tr[0])
        trajectory['mean_speed_mps'] = path_len / max(1e-6, t_tr[-1] - t_tr[0])
        trajectory['final_dist_to_goal_m'] = float(np.linalg.norm(xy[-1] - goal_world)) if goal_world is not None else None
        if straight > 0.2:
            u = vec / straight
            along = (xy - p0) @ u
            lateral = u[0] * (xy[:, 1] - p0[1]) - u[1] * (xy[:, 0] - p0[0])
            lat_s = moving_average(lateral, 3)
            extrema = local_extrema(lat_s)
            # 一次“摆动”= 相邻两个极值之间幅度足够大的往返。
            min_swing = max(0.05, 0.15 * float(np.max(lateral) - np.min(lateral) + EPS))
            swings = []
            for a, b in zip(extrema[:-1], extrema[1:]):
                amp = abs(float(lat_s[b] - lat_s[a]))
                if amp >= min_swing:
                    swings.append(amp)
            crossing_count = zero_crossings(lat_s, deadband=0.03)
            trajectory.update({
                'lateral_rms_m': float(np.sqrt(np.mean(lateral ** 2))),
                'lateral_min_m': float(np.min(lateral)),
                'lateral_max_m': float(np.max(lateral)),
                'lateral_range_m': float(np.max(lateral) - np.min(lateral)),
                'lateral_zero_crossings': crossing_count,
                'swing_extrema_m': [float(lat_s[i]) for i in extrema],
                'swing_amplitudes_m': [round(v, 3) for v in swings],
                'swing_amplitude_mean_m': float(np.mean(swings)) if swings else 0.0,
                'swing_count': len(swings),
                'lateral_profile': {'along_m': along.tolist(), 'lateral_m': lateral.tolist()},
            })
            period = dominant_period(t_tr, lateral)
            if period:
                trajectory['lateral_dominant_period_s'] = period['period_s']
    metrics['trajectory'] = trajectory

    # ---- 策略输入的速度观测一致性 ----
    vel_check = {}
    if len(steps) >= 3:
        fed = np.array([[fnum(v) for v in s.get('lin_vel', [np.nan] * 3)[:2]] for s in steps])
        raw = np.array([[fnum(v) for v in s.get('odom_twist_raw', [np.nan] * 6)[:2]] for s in steps])
        frame = steps[0].get('odom_twist_frame', '?')
        yaw = np.array([quat_to_yaw(*[fnum(v) for v in (s.get('quat_w') or [1.0, 0.0, 0.0, 0.0])])
                        for s in steps])
        ok = np.all(np.isfinite(fed), axis=1) & np.all(np.isfinite(raw), axis=1)
        if ok.sum() >= 3 and np.any(np.abs(raw[ok]) > 0.02):
            correct = raw[ok]
            err = np.linalg.norm(fed[ok] - correct, axis=1)
            speed = np.linalg.norm(correct, axis=1) + EPS
            dot = np.sum(fed[ok] * correct, axis=1) / (np.linalg.norm(fed[ok], axis=1) * speed + EPS)
            angle_err = np.degrees(np.arccos(np.clip(dot, -1.0, 1.0)))
            speed_err = np.abs(np.linalg.norm(fed[ok], axis=1) - speed)
            vel_check = {
                'odom_twist_frame': frame,
                'mean_abs_speed_error_mps': float(np.mean(speed_err)),
                'p95_abs_speed_error_mps': float(np.percentile(speed_err, 95)),
                'max_abs_speed_error_mps': float(np.max(speed_err)),
                'mean_direction_error_deg': float(np.mean(angle_err)),
                'p95_direction_error_deg': float(np.percentile(angle_err, 95)),
                'max_direction_error_deg': float(np.max(angle_err)),
                'mean_abs_yaw_deg': float(np.mean(np.abs(np.degrees(yaw[ok])))),
                'mean_input_speed_mps': float(np.mean(np.linalg.norm(fed[ok], axis=1))),
                'mean_true_body_speed_mps': float(np.mean(speed)),
            }
            if frame != 'base' and (vel_check['mean_abs_speed_error_mps'] > 0.05
                                    or vel_check['mean_direction_error_deg'] > 10.0):
                warnings.append(
                    '策略收到的线速度与 odom 的 base 系 twist 不一致（平均方向误差 '
                    f"{vel_check['mean_direction_error_deg']:.1f}°，速度误差 "
                    f"{vel_check['mean_abs_speed_error_mps']:.2f} m/s）。"
                    '这是代码级的输入坐标系问题，不是定位噪声。')
    metrics['velocity_input'] = vel_check

    # ---- 用 odom 自身的 twist 做 1 s 位移积分，判定 twist 坐标系 ----
    twist_detect = detect_twist_frame(ow_all, segs)
    if twist_detect:
        controller_frame = steps[0].get('odom_twist_frame', '?') if steps else '?'
        twist_detect['controller_twist_frame'] = controller_frame
        vel_check.update(twist_detect)
        detected = twist_detect.get('detected_twist_frame')
        if detected == 'base' and controller_frame != 'base':
            warnings.append(
                'odom twist 判定为 base 系，但控制器按 world 系再旋转一次；策略速度输入方向会随绝对航向偏移。')
        elif detected == 'world' and controller_frame == 'world':
            vel_check['note'] = 'odom twist 与控制器假设一致（world 系），本机未复现二次旋转问题。'
        elif detected == 'unknown':
            warnings.append('twist 坐标系无法由位姿位移可靠判定（窗口或速度不足）。')
    metrics['velocity_input'] = vel_check

    # ---- 控制循环时序（5 Hz 名义频率是否稳定、姿态/深度有多旧）----
    control_loop = {}
    if len(steps) >= 3:
        ts = np.sort(np.array([float(s['host_t']) for s in steps]))
        dts = np.diff(ts)
        dts = dts[(dts > 0) & (dts < 1.0)]  # 去掉目标之间的停顿
        if dts.size >= 2:
            control_loop['period_mean_ms'] = float(1000.0 * np.mean(dts))
            control_loop['period_std_ms'] = float(1000.0 * np.std(dts))
            control_loop['period_p95_ms'] = float(1000.0 * np.percentile(dts, 95))
            control_loop['frequency_mean_hz'] = float(1.0 / np.mean(dts))
        odom_age = np.array([float(s['host_t']) - fnum(s.get('odom_stamp'))
                             for s in steps if np.isfinite(fnum(s.get('odom_stamp')))])
        odom_age = odom_age[(odom_age >= 0.0) & (odom_age < 5.0)]
        if odom_age.size:
            control_loop['odom_age_mean_ms'] = float(1000.0 * np.mean(odom_age))
            control_loop['odom_age_p95_ms'] = float(1000.0 * np.percentile(odom_age, 95))
        depth_age = np.array([float(s['host_t']) - fnum(s.get('depth_stamp'))
                              for s in steps if np.isfinite(fnum(s.get('depth_stamp')))])
        depth_age = depth_age[(depth_age >= 0.0) & (depth_age < 5.0)]
        if depth_age.size:
            control_loop['depth_age_mean_ms'] = float(1000.0 * np.mean(depth_age))
            control_loop['depth_age_p95_ms'] = float(1000.0 * np.percentile(depth_age, 95))
    metrics['control_loop'] = control_loop

    # ---- 目标流：一次性锁存 vs 持续重锁 / 消息时延 ----
    goal_stream = {}
    base_goals = [g for g in data['goals'] if g.get('frame_id') in BASE_FRAMES]
    local_goals = [g for g in base_goals
                   if (t0 - 1.0) <= fnum(g.get('host_t')) <= (t1 + 1.0)]
    if local_goals:
        tgs = np.array([fnum(g['host_t']) for g in local_goals])
        ages = np.array([fnum(g['host_t']) - fnum(g['stamp']) for g in local_goals])
        ages = ages[np.isfinite(ages) & (ages >= 0.0) & (ages < 5.0)]
        ow_g = odom_series(odom_w)
        latched = []
        if ow_g['t'].size:
            for g in local_goals:
                tg = fnum(g['host_t'])
                i = int(np.argmin(np.abs(ow_g['t'] - tg)))
                if abs(ow_g['t'][i] - tg) > 0.3:
                    continue
                gx, gy = fnum(g['x']), fnum(g['y'])
                if not (np.isfinite(gx) and np.isfinite(gy)):
                    continue
                yaw = math.radians(ow_g['yaw_deg'][i])
                latched.append([
                    ow_g['x'][i] + math.cos(yaw) * gx - math.sin(yaw) * gy,
                    ow_g['y'][i] + math.sin(yaw) * gx + math.cos(yaw) * gy,
                ])
        latched = np.asarray(latched) if latched else np.empty((0, 2))
        jumps = np.linalg.norm(np.diff(latched, axis=0), axis=1) if len(latched) > 1 else np.asarray([])
        rate = (len(tgs) - 1) / (tgs[-1] - tgs[0]) if len(tgs) > 1 and tgs[-1] > tgs[0] else 0.0
        goal_stream = {
            'base_goals_in_window': len(local_goals),
            'rate_hz': float(rate),
            'stamp_age_mean_ms': float(1000.0 * np.mean(ages)) if ages.size else None,
            'stamp_age_p95_ms': float(1000.0 * np.percentile(ages, 95)) if ages.size else None,
            'latched_target_jump_mean_m': float(np.mean(jumps)) if jumps.size else None,
            'latched_target_jump_max_m': float(np.max(jumps)) if jumps.size else None,
            'latched_targets': latched.tolist(),
        }
        if len(local_goals) <= 1:
            goal_stream['note'] = '一次性单点：目标在锁存后保持不变'
        elif rate > 1.0 and jumps.size and float(np.mean(jumps)) > 0.10:
            goal_stream['note'] = '持续重锁：目标随每条消息移动，轨迹弯曲可能来自上层点流而非策略/定位'
        elif rate > 1.0:
            goal_stream['note'] = '持续发布相似点：目标基本稳定'
        elif len(local_goals) > 1:
            goal_stream['note'] = '多个顺序单点（非持续重锁）：每个目标锁存后保持固定'
    metrics['goal_stream'] = goal_stream

    # ---- 目标方位角 / 指令摆动 ----
    bearing = {}
    if len(steps) >= 5:
        t_st = np.array([float(s['host_t']) for s in steps])
        tb = np.array([[fnum(v) for v in s.get('target_b', [np.nan] * 3)[:2]] for s in steps])
        ok = np.all(np.isfinite(tb), axis=1)
        if ok.sum() >= 5:
            beta = np.degrees(np.arctan2(tb[ok, 1], tb[ok, 0]))
            t_b = t_st[ok]
            beta_hf = beta - moving_average_time(t_b, beta, 1.0)
            twist = np.array([[fnum(v) for v in s.get('twist', [np.nan] * 3)[:3]] for s in steps])[ok]
            cmd_wz = twist[:, 2]
            cmd_wz_hf = cmd_wz - moving_average_time(t_b, cmd_wz, 1.0)
            bearing = {
                'bearing_range_deg': float(np.max(beta) - np.min(beta)),
                'bearing_hf_std_deg': float(np.std(beta_hf)),
                'bearing_hf_p95_deg': float(np.percentile(np.abs(beta_hf), 95)),
                'cmd_wz_mean_abs': float(np.mean(np.abs(cmd_wz))),
                'cmd_wz_hf_std': float(np.std(cmd_wz_hf)),
                'cmd_wz_zero_crossings': zero_crossings(cmd_wz, deadband=0.05),
                'cmd_wz_saturation_frac': float(np.mean(np.abs(cmd_wz) > 0.9)),
                'corr_bearing_cmd_wz': corr_lag(t_b, beta - beta.mean(), cmd_wz),
                'corr_bearing_hf_cmd_hf': corr_lag(t_b, beta_hf, cmd_wz_hf),
                'bearing_period': dominant_period(t_b, beta) if beta.size > 8 else None,
                'cmd_wz_period': dominant_period(t_b, cmd_wz) if cmd_wz.size > 8 else None,
            }
    metrics['bearing_and_command'] = bearing

    # ---- 航向抖动：odom world / map / IMU ----
    jitter = {}
    ow = odom_series(odom_w)
    if ow['t'].size:
        m = (ow['t'] >= t0) & (ow['t'] <= t1)
        if m.sum() >= 10:
            yaw_w = np.unwrap(np.radians(ow['yaw_deg'][m]))
            t = ow['t'][m]
            yaw_w_hf = yaw_w - moving_average_time(t, yaw_w, 1.0)
            rate_w = np.gradient(yaw_w, t)
            rate_w_s = moving_average_time(t, rate_w, 0.2)
            speed = np.hypot(ow['tw_lin_x'][m], ow['tw_lin_y'][m])
            jitter['world_yaw_hf_std_deg'] = float(np.degrees(np.std(yaw_w_hf)))
            jitter['world_pos_std_m'] = float(np.std(np.hypot(
                ow['x'][m] - moving_average_time(t, ow['x'][m], 1.0),
                ow['y'][m] - moving_average_time(t, ow['y'][m], 1.0))))
            jitter['mean_body_speed_mps'] = float(np.nanmean(speed))

            # 静止段抖动（速度 < 0.02 m/s 且持续 >= 3s，按时间而非采样数）
            quiet = speed < 0.02
            best_len, best_run = 0.0, None
            i = 0
            while i < quiet.size:
                if quiet[i]:
                    j = i
                    while j < quiet.size and quiet[j]:
                        j += 1
                    dur = t[j - 1] - t[i]
                    if dur > best_len:
                        best_len, best_run = dur, (i, j)
                    i = j
                else:
                    i += 1
            if best_len >= 3.0 and best_run is not None:
                sl = slice(best_run[0], best_run[1])
                jitter['static_window_s'] = float(t[sl][-1] - t[sl][0])
                jitter['static_yaw_std_deg'] = float(np.degrees(np.std(np.unwrap(np.radians(ow['yaw_deg'][m][sl])))))
                jitter['static_pos_std_m'] = float(np.std(np.hypot(ow['x'][m][sl], ow['y'][m][sl])))

            # IMU 角速度与 odom yaw 速率交叉验证
            if data['imu']:
                imu = data['imu']
                ti = col(imu, 'host_t')
                gz = col(imu, 'gz')
                im = (ti >= t0) & (ti <= t1) & np.isfinite(gz)
                if im.sum() >= 20:
                    gz_rate = moving_average_time(ti[im], gz[im], 0.2)
                    rate_odom_at_imu = np.interp(ti[im], t, rate_w_s)
                    good = np.isfinite(rate_odom_at_imu) & np.isfinite(gz_rate)
                    if good.sum() >= 20 and np.std(gz_rate[good]) > EPS:
                        c = float(np.corrcoef(gz_rate[good], rate_odom_at_imu[good])[0, 1])
                        # 线性拟合 odom_rate = a*imu_gz + b，残差即“odom 转动的 IMU 无法解释部分”
                        a, b = np.polyfit(gz_rate[good], rate_odom_at_imu[good], 1)
                        residual = rate_odom_at_imu[good] - (a * gz_rate[good] + b)
                        jitter['imu_odom_yawrate_corr'] = c
                        jitter['imu_odom_yawrate_fit_slope'] = float(a)
                        jitter['imu_odom_yawrate_residual_std_dps'] = float(np.degrees(np.std(residual)))
                        jitter['imu_gz_std_dps'] = float(np.degrees(np.std(gz_rate[good])))
    om = odom_series(data['odom_map'])
    if om['t'].size and ow['t'].size:
        interp = lambda key: np.interp(om['t'], ow['t'], ow[key]) if ow['t'].size else np.full_like(om['t'], np.nan)
        yaw_w_at_map = interp('yaw_deg')
        diff = wrap_deg(om['yaw_deg'] - yaw_w_at_map)
        m = (om['t'] >= t0) & (om['t'] <= t1) & np.isfinite(diff)
        if m.sum() >= 10:
            jitter['world_map_yaw_diff_mean_deg'] = float(np.mean(diff[m]))
            jitter['world_map_yaw_diff_std_deg'] = float(np.std(diff[m]))
            jitter['world_map_yaw_diff_range_deg'] = float(np.max(diff[m]) - np.min(diff[m]))
            xw = interp('x')
            yw = interp('y')
            dxy = np.hypot(om['x'] - xw, om['y'] - yw)
            jitter['world_map_pos_diff_mean_m'] = float(np.nanmean(dxy[m]))
            jitter['world_map_pos_diff_std_m'] = float(np.nanstd(dxy[m]))
    # 目标方位的“航向噪声贡献”：β = world_bearing - yaw，高频 yaw 抖动直接进入 β
    if len(steps) >= 5 and jitter.get('world_yaw_hf_std_deg') is not None:
        jitter['bearing_noise_from_yaw_deg_est'] = jitter['world_yaw_hf_std_deg']
    metrics['localization_jitter'] = jitter

    # 结构化定位状态摘要（/localization/status 的 state 计数 + /loc/status 数值范围）
    loc_summary = {}
    if data.get('loc_status'):
        states = {}
        numeric = {}
        for entry in data['loc_status']:
            payload = entry.get('data')
            if isinstance(payload, str):
                try:
                    parsed = json.loads(payload)
                    state = parsed.get('state') or parsed.get('status')
                    if state is not None:
                        states[str(state)] = states.get(str(state), 0) + 1
                except json.JSONDecodeError:
                    pass
            for key, value in entry.items():
                if isinstance(value, bool):
                    continue
                if isinstance(value, (int, float)) and np.isfinite(value):
                    numeric.setdefault(key, []).append(float(value))
        loc_summary = {
            'messages': len(data['loc_status']),
            'state_counts': states,
            'numeric_fields': {
                key: {
                    'min': float(min(vals)),
                    'max': float(max(vals)),
                    'mean': float(np.mean(vals)),
                }
                for key, vals in list(numeric.items())[:20]
                if len(vals) >= 3
            },
        }
    metrics['localization_status'] = loc_summary

    # ---- 深度输入健康度 ----
    depth = {}
    if data['depth_index']:
        di = data['depth_index']
        void = col(di, 'zero_ratio')
        near = col(di, 'near_ratio')
        t_d = col(di, 'host_t')
        m = (t_d >= t0) & (t_d <= t1)
        if m.sum():
            depth = {
                'frames_in_window': int(m.sum()),
                'zero_ratio_mean': float(np.nanmean(void[m])),
                'zero_ratio_max': float(np.nanmax(void[m])),
                'near_ratio_mean': float(np.nanmean(near[m])),
                'near_ratio_max': float(np.nanmax(near[m])),
                'void_frames_gt_40pct': int(np.sum(void[m] > 0.4)),
            }
            if depth['void_frames_gt_40pct'] > 0:
                warnings.append(
                    f"窗口内有 {depth['void_frames_gt_40pct']} 帧深度空洞 > 40%"
                    f"（最大 {depth['zero_ratio_max']:.0%}）；若 S 形与这些帧时间重合，"
                    '应优先排查反光/低纹理导致的感知诱发绕行。')
    metrics['depth_health'] = depth
    camera_geometry = estimate_camera_geometry(data)
    metrics['camera_geometry'] = camera_geometry

    # ---- 自动归因提示 ----
    hints = []
    detected_frame = vel_check.get('detected_twist_frame')
    controller_frame = vel_check.get('controller_twist_frame')
    if detected_frame == 'base' and controller_frame not in (None, '?', 'base'):
        hints.append(
            'HIGH  速度观测坐标系不一致：位姿位移积分判定 odom twist 为 base 系，'
            f"而控制器按 {controller_frame} 系处理。先做 odom_twist_frame=base 的 A/B。")
    elif detected_frame == 'world' and controller_frame == 'world':
        hints.append(
            'INFO  本机 odom twist 判定为 world 系，与控制器假设一致；'
            'E2（odom_twist_frame=base）预计不会改善，S 形要从策略/感知输入找原因。')
    elif detected_frame == 'world' and controller_frame == 'base':
        hints.append(
            'MED   控制器设置为 base，但 odom twist 实测是 world 系：这次运行把世界系速度当机体系喂给了策略，'
            '属于错误条件，不能当作“修正后”的基线。本机应保持默认 world。')
    segs_with_metrics = [s for s in metrics.get('segments', [])
                         if s.get('steps', 0) >= 3 and 'lateral_rms_m' in s and (s.get('straight_line_m') or 0) >= 0.8]
    if segs_with_metrics:
        worst = max(segs_with_metrics, key=lambda s: (s.get('lateral_rms_m') or 0))
        ratio = (worst.get('lateral_rms_m') or 0) / max(worst.get('straight_line_m') or EPS, EPS)
        if ratio > 0.08 or (worst.get('swing_count') or 0) >= 3:
            hints.append(
                f"MED   第 {worst.get('goal_index')} 段（{worst.get('target_dist_start_m', float('nan')):.1f} m）"
                f"横向 RMS {worst.get('lateral_rms_m', float('nan')):.2f} m（直线的 {100 * ratio:.0f}%），"
                f"目标方位摆幅 {worst.get('bearing_range_deg', float('nan')):.0f}°、"
                f"机器人航向摆幅 {worst.get('odom_yaw_range_deg', float('nan')):.0f}°，"
                f"wz RMS/峰值 {worst.get('actual_wz_rms_dps', float('nan')):.1f}/"
                f"{worst.get('actual_wz_peak_dps', float('nan')):.1f}°/s，mean |wz| "
                f"{worst.get('cmd_wz_mean_abs', float('nan')):.2f} rad/s；这一段就是肉眼看到的绕行。")
        else:
            hints.append('INFO  各目标段的横向偏差都不大，没有复现明显的 S 形；请确认目标段和场景。')
    loc = metrics.get('localization_jitter', {})
    yaw_hf = loc.get('world_yaw_hf_std_deg')
    imu_corr = loc.get('imu_odom_yawrate_corr')
    if yaw_hf is not None and yaw_hf < 1.0:
        hints.append(
            f"INFO  /lio 航向高频抖动只有 {yaw_hf:.2f}°（1 s 高通），"
            + (f"IMU 角速度与 odom 航向速率相关 {imu_corr:.2f}" if imu_corr is not None else '')
            + '；目标方位角在 3 m 处对应的横向噪声只有厘米级，**定位抖动不足以解释 S 形**。')
    depth = metrics.get('depth_health', {})
    if depth.get('zero_ratio_max', 0.0) > 0.4:
        hints.append('MED   深度空洞显著，需与轨迹摆动按时间对齐检查（报告图中的 depth 行）。')
    cg = metrics.get('camera_geometry', {})
    if cg and 'floor_pitch_deg' in cg:
        pitch_err = abs(cg['floor_pitch_deg'] - cg.get('training_pitch_deg', 20.0))
        if pitch_err > 5.0:
            hints.append(
                f"HIGH  实机相机俯仰约 {cg['floor_pitch_deg']:.1f}°（由深度图地面拟合），"
                f"训练相机是 {cg.get('training_pitch_deg', 20.0):.0f}° 下俯；"
                f"水平 FOV 约 {cg.get('real_hfov_deg', float('nan')):.0f}°，训练是 "
                f"{cg.get('training_hfov_deg', 105.8):.0f}°。策略看到的地面/障碍几何与训练明显不同，"
                '这是最优先的 A/B：把相机俯仰调到训练值（或做虚拟相机重投影）后复跑。')
        else:
            hints.append(
                f"INFO  相机俯仰拟合约 {cg['floor_pitch_deg']:.1f}°，与训练 "
                f"{cg.get('training_pitch_deg', 20.0):.0f}° 接近。")
    gs = metrics.get('goal_stream', {})
    if gs.get('note', '').startswith('持续重锁'):
        hints.append(
            'MED   目标在持续重锁，且锁存世界点每条消息平均跳变 '
            f"{_fmt(gs.get('latched_target_jump_mean_m'), '{:.2f}')} m。"
            '此时轨迹的“绕行”可能是上层点流/时延造成的移动目标，而不是策略或定位；'
            '先用一次性点（ros2 topic pub --once）复跑对照。')
    if gs.get('stamp_age_mean_ms') is not None and gs['stamp_age_mean_ms'] > 150.0:
        hints.append(
            f"MED   目标消息平均时延 {gs['stamp_age_mean_ms']:.0f} ms（p95 "
            f"{gs.get('stamp_age_p95_ms', float('nan')):.0f} ms）。"
            '时延会让相对点在机器人转向时带一个角度偏差，可能被误认为 S 形；'
            '把上层点的时间戳与 SRU 的 odom 时间对齐后再判断。')
    if not hints:
        hints.append('INFO  当前记录没有触发明显的单一原因；请按 README 的 A/B 流程补充实验。')
    metrics['hints'] = hints
    return metrics


# ----------------------------------------------------------------------------
# 策略回放（反事实）
# ----------------------------------------------------------------------------


def resolve_models(args):
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    pkg = os.path.join(repo_root, 'go2w_nav_ros2_ws', 'src', 'rl_nav_controller', 'deployment_policies')
    vae = args.vae_model or os.path.join(pkg, 'vae_encoder.onnx')
    policy = args.policy_model or os.path.join(pkg, 'nav_policy.onnx')
    return vae, policy


class Replay:
    def __init__(self, vae_path, policy_path):
        import onnxruntime as ort
        self.vae = ort.InferenceSession(vae_path, providers=['CPUExecutionProvider'])
        self.policy = ort.InferenceSession(policy_path, providers=['CPUExecutionProvider'])
        self.vae_in = self.vae.get_inputs()[0].name
        self.vae_out = self.vae.get_outputs()[0].name
        self.policy_scale = np.array([1.5, 1.0, 1.0], dtype=np.float32)
        shape = self.policy.get_inputs()[0].shape
        input_dim = int(shape[1]) if len(shape) > 1 and isinstance(shape[1], int) else 2576
        self.has_heading = (input_dim == 2578)

    def depth_embedding(self, depth40):
        img = depth40[np.newaxis, np.newaxis].astype(np.float32)
        out = self.vae.run([self.vae_out], {self.vae_in: img})[0]
        return out.flatten()

    def step(self, lin_vel, ang_vel, gravity, last_action, target_b, depth40, h, c):
        vec = np.asarray(target_b, dtype=np.float32)
        dist = float(np.linalg.norm(vec)) + 1e-6
        unit = vec / dist
        target_log = np.concatenate([unit, [np.log(dist + 1.0)]]).astype(np.float32)
        state = np.concatenate([
            np.asarray(lin_vel, dtype=np.float32),
            np.asarray(ang_vel, dtype=np.float32),
            np.asarray(gravity, dtype=np.float32),
            np.asarray(last_action, dtype=np.float32),
            target_log,
        ]).astype(np.float32)[np.newaxis]
        if self.has_heading:
            # 单点模式没有独立的目标朝向，与控制器一致补 [1, 0]。
            state = np.concatenate([state, np.array([[1.0, 0.0]], dtype=np.float32)], axis=1)
        emb = self.depth_embedding(depth40)
        obs = np.concatenate([state, emb[np.newaxis]], axis=1).astype(np.float32)
        raw, h2, c2 = self.policy.run(None, {'obs': obs, 'h_in': h, 'c_in': c})
        cmd = np.tanh(raw) * self.policy_scale
        return cmd.flatten(), raw.flatten(), h2, c2


def _synthetic_floor_depth(fx, fy, cx, cy, pitch_deg, height, max_depth=10.0):
    """按针孔模型 + 相机俯仰生成平地深度图（40x64，单位 m，远/无效为 0）。"""
    us, vs = np.meshgrid(np.arange(64), np.arange(40))
    dx = (us - cx) / fx
    dy = (vs - cy) / fy
    dz = np.ones_like(dx)
    th = math.radians(pitch_deg)
    # 相机 x 向右 / y 向下 / z 向前；基座 x 向前 / y 向左 / z 向上。
    # 行 0 在图像上方（dy<0），底部行在下方（dy>0）。
    # 下俯 theta 后中心视线的基座 z 分量 = -sin(theta)；水平时 z = -dy。
    dir_z_base = -(math.sin(th) * dz + math.cos(th) * dy)
    with np.errstate(divide='ignore', invalid='ignore'):
        depth = height / (-dir_z_base)
    depth[(dir_z_base >= 0) | (depth > max_depth) | (depth < 0.15)] = 0.0
    return depth.astype(np.float32)


def _soft_start_limit(new, prev, lin_acc=1.0, lat_acc=0.6, dt=0.2):
    out = np.array(prev, dtype=float)
    for i, lim in ((0, lin_acc), (1, lat_acc)):
        delta = new[i] - prev[i]
        out[i] = prev[i] + min(delta, lim * dt) if delta > 0 else new[i]
    out[2] = new[2]
    return out


def closed_loop_policy(rp, depth40, target_dist, max_steps=100):
    """完美机体系速度反馈下的策略闭环（5 Hz，含部署端缩放/低通/软启动）。"""
    pos = np.array([0.0, 0.0])
    yaw = 0.0
    lin = np.zeros(3, dtype=np.float32)
    ang = np.zeros(3, dtype=np.float32)
    h = np.zeros((1, 1, 512), dtype=np.float32)
    c = np.zeros((1, 1, 512), dtype=np.float32)
    last = np.zeros(3, dtype=np.float32)
    prev = np.zeros(3)
    filt = np.array([0.9, 0.5, 0.5])
    traj, yaws, wzs = [], [], []
    for _ in range(max_steps):
        dx, dy = target_dist - pos[0], 0.0 - pos[1]
        xb = math.cos(yaw) * dx + math.sin(yaw) * dy
        yb = -math.sin(yaw) * dx + math.cos(yaw) * dy
        cmd, raw, h, c = rp.step(
            lin, ang, np.array([0, 0, -1], np.float32), last,
            np.array([xb, yb, 0.0], np.float32), depth40, h, c)
        last = raw
        model = np.array([cmd[0], cmd[1] * 0.6, cmd[2]])
        limited = _soft_start_limit(filt * model + (1 - filt) * prev, prev)
        prev = limited
        vx, vy, wz = float(limited[0]), float(limited[1]), float(limited[2])
        yaw += wz * 0.2
        pos[0] += (vx * math.cos(yaw) - vy * math.sin(yaw)) * 0.2
        pos[1] += (vx * math.sin(yaw) + vy * math.cos(yaw)) * 0.2
        lin = np.array([vx, vy, 0.0], np.float32)
        ang = np.array([0.0, 0.0, wz], np.float32)
        traj.append(pos.copy())
        yaws.append(yaw)
        wzs.append(wz)
        if np.linalg.norm(pos - np.array([target_dist, 0.0])) < 0.2:
            break
    tr = np.asarray(traj)
    if len(tr) < 2:
        return {}
    lat = tr[:, 1]
    return {
        'target_dist_m': target_dist,
        'steps': len(tr),
        'duration_s': 0.2 * len(tr),
        'final_dist_m': float(np.linalg.norm(tr[-1] - np.array([target_dist, 0.0]))),
        'lateral_rms_m': float(np.sqrt(np.mean(lat ** 2))),
        'lateral_range_m': float(np.max(lat) - np.min(lat)),
        'yaw_range_deg': float(np.degrees(max(yaws) - min(yaws))),
        'mean_abs_wz': float(np.mean(np.abs(wzs))),
    }


def run_closed_loop_tests(data):
    """策略单独闭环：固定/合成深度、完美速度反馈，检验策略自身是否画 S。"""
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return {}
    vae, policy = resolve_models(_ModelArgs())
    if not (os.path.exists(vae) and os.path.exists(policy)):
        return {}
    rp = Replay(vae, policy)
    train_floor = _synthetic_floor_depth(72.7025 / 3, 72.7025 / 3,
                                         94.4457 / 3, 62.5424 / 3, 20.0, 0.45)
    real_floor = _synthetic_floor_depth(32.254, 35.614, 31.826, 20.370, 2.0, 0.51)
    cases = [
        ('training_floor_1m', train_floor, 1.0),
        ('training_floor_2m', train_floor, 2.0),
        ('training_floor_3m', train_floor, 3.0),
        ('training_floor_5m', train_floor, 5.0),
        ('real_floor_3m', real_floor, 3.0),
        ('all_far_3m', np.zeros((40, 64), np.float32), 3.0),
    ]
    # 第一帧真实深度（如果可用）
    steps = [s for s in data['steps'] if s.get('state') == 'running']
    if steps and data['depth_index']:
        idx = {fnum(r.get('stamp')): r.get('file') for r in data['depth_index'] if r.get('file')}
        stamps = np.array(sorted(k for k in idx if np.isfinite(k)))
        if stamps.size:
            k = int(np.argmin(np.abs(stamps - fnum(steps[0].get('depth_stamp')))))
            try:
                cases.append(('recorded_first_frame_3m',
                              np.load(os.path.join(data['session_dir'], idx[stamps[k]])).astype(np.float32),
                              3.0))
            except Exception:
                pass
    results = []
    for name, depth, dist in cases:
        try:
            item = closed_loop_policy(rp, depth, dist)
            if item:
                item['case'] = name
                results.append(item)
        except Exception as exc:
            results.append({'case': name, 'error': str(exc)})
    return {'cases': results}


class _ModelArgs:
    vae_model = None
    policy_model = None


def replay_session(data, metrics, args):
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        print('未安装 onnxruntime，跳过 --replay。', file=sys.stderr)
        return {}
    vae, policy = resolve_models(args)
    if not (os.path.exists(vae) and os.path.exists(policy)):
        print(f'找不到模型: {vae} / {policy}', file=sys.stderr)
        return {}
    steps = [s for s in data['steps']
             if s.get('state') == 'running' and np.isfinite(fnum(s.get('host_t')))]
    if len(steps) < 5:
        return {'error': 'policy_steps 不足，无法回放'}
    # 深度索引：stamp -> (host_t, file)
    depth_stamps, depth_files, depth_hosts = [], [], []
    base = data['session_dir']
    for r in data['depth_index']:
        st = fnum(r.get('stamp'))
        if np.isfinite(st) and r.get('file'):
            depth_stamps.append(st)
            depth_files.append(os.path.join(base, r['file']))
            depth_hosts.append(fnum(r.get('host_t')))
    if not depth_stamps:
        return {'error': '没有深度帧，无法回放'}
    order = np.argsort(depth_stamps)
    depth_stamps = np.array(depth_stamps)[order]
    depth_files = [depth_files[i] for i in order]
    depth_hosts = np.array([depth_hosts[i] for i in order], dtype=float)

    def depth_for_step(s):
        target = fnum(s.get('depth_stamp'))
        if not np.isfinite(target) or target <= 0:
            target = fnum(s.get('host_t'))
            if depth_hosts.size:
                # 退化为 host 时间匹配
                idx = int(np.argmin(np.abs(depth_hosts - target)))
                if abs(depth_hosts[idx] - target) > 0.30:
                    return None
            else:
                return None
        else:
            idx = int(np.argmin(np.abs(depth_stamps - target)))
            if abs(depth_stamps[idx] - target) > 0.30:
                return None
        path = depth_files[idx]
        try:
            return np.load(path).astype(np.float32)
        except Exception:
            return None

    rp = Replay(vae, policy)
    dt = 0.2
    branches = ['recorded_state', 'corrected_vel', 'smooth_target', 'depth_far']
    results = {b: {'cmd_wz': [], 'cmd_vx': [], 'n': 0} for b in branches}
    recorded_cmd = []

    # 平滑航向（0.5 s 时间窗）用于 smooth_target 分支
    ow = odom_series(data['odom_world'])
    yaw_smooth_at = None
    if ow['t'].size > 10:
        yaw = np.unwrap(np.radians(ow['yaw_deg']))
        order_w = np.argsort(ow['t'])
        tw_, yaw_ = ow['t'][order_w], yaw[order_w]
        yaw_smooth = moving_average(yaw_, max(3, int(round(1.0 / max(EPS, np.median(np.diff(tw_)))))))
        yaw_smooth_at = lambda t: float(np.interp(t, tw_, yaw_smooth))

    lstm = {b: (np.zeros((1, 1, 512), dtype=np.float32), np.zeros((1, 1, 512), dtype=np.float32))
            for b in branches}
    last_action = {b: None for b in branches}

    for s in steps:
        depth40 = depth_for_step(s)
        if depth40 is None:
            continue
        target_b = np.array([fnum(v) for v in s.get('target_b', [np.nan] * 3)], dtype=np.float32)
        if not np.all(np.isfinite(target_b)):
            continue
        lin = np.array([fnum(v) for v in s.get('lin_vel', [0, 0, 0])], dtype=np.float32)
        ang = np.array([fnum(v) for v in s.get('ang_vel', [0, 0, 0])], dtype=np.float32)
        grav = np.array([fnum(v) for v in s.get('gravity', [0, 0, -1])], dtype=np.float32)
        raw_twist = np.array([fnum(v) for v in s.get('odom_twist_raw', [np.nan] * 6)], dtype=np.float32)
        last_in = s.get('last_action_in') or [0.0, 0.0, 0.0]
        q = s.get('quat_w') or [1.0, 0.0, 0.0, 0.0]
        yaw_raw = quat_to_yaw(*[fnum(v) for v in q])
        cm = s.get('cmd_model')
        if not cm or len(cm) < 3:
            cm = s.get('twist', [np.nan] * 3)
        recorded_cmd.append(np.array([fnum(v) for v in cm[:3]]))

        for b in branches:
            lin_b, ang_b = lin.copy(), ang.copy()
            targ_b = target_b.copy()
            depth_b = depth40
            if b == 'corrected_vel' and np.all(np.isfinite(raw_twist)):
                lin_b, ang_b = raw_twist[:3].copy(), raw_twist[3:6].copy()
            elif b == 'smooth_target' and yaw_smooth_at is not None:
                ys = yaw_smooth_at(float(s.get('host_t')))
                delta = yaw_raw - ys
                x, y = float(targ_b[0]), float(targ_b[1])
                targ_b[0] = math.cos(delta) * x - math.sin(delta) * y
                targ_b[1] = math.sin(delta) * x + math.cos(delta) * y
            elif b == 'depth_far':
                depth_b = np.zeros_like(depth40)

            if b == 'recorded_state':
                la = np.array(last_in, dtype=np.float32)
            else:
                la = last_action[b] if last_action[b] is not None else np.array(last_in, dtype=np.float32)
            h, c = lstm[b]
            cmd, raw, h2, c2 = rp.step(lin_b, ang_b, grav, la, targ_b, depth_b, h, c)
            lstm[b] = (h2, c2)
            # 控制器回灌给策略的是上一拍的 raw_action（tanh 之前），不是缩放后的指令。
            last_action[b] = raw
            results[b]['cmd_wz'].append(float(cmd[2]))
            results[b]['cmd_vx'].append(float(cmd[0]))
            results[b]['n'] += 1

    out = {'steps_replayed': results['recorded_state']['n'], 'branches': {}}
    if out['steps_replayed'] < 5:
        out['error'] = '可对齐的深度帧不足'
        return out
    rec = np.array(recorded_cmd[:out['steps_replayed']])
    for b in branches:
        wz = np.array(results[b]['cmd_wz'])
        vx = np.array(results[b]['cmd_vx'])
        item = {
            'mean_abs_wz': float(np.mean(np.abs(wz))),
            'std_wz': float(np.std(wz)),
            'wz_zero_crossings': zero_crossings(wz, deadband=0.05),
            'mean_vx': float(np.mean(vx)),
        }
        if b == 'recorded_state' and rec.shape[0] == wz.shape[0]:
            valid = np.isfinite(rec[:, 2])
            if valid.sum() > 3:
                item['reproduction_rmse_wz'] = float(np.sqrt(np.mean((wz[valid] - rec[valid, 2]) ** 2)))
                if np.std(rec[valid, 2]) > EPS and np.std(wz[valid]) > EPS:
                    item['reproduction_corr_wz'] = float(np.corrcoef(wz[valid], rec[valid, 2])[0, 1])
        out['branches'][b] = item
    base = out['branches']['recorded_state']
    for b in ('corrected_vel', 'smooth_target', 'depth_far'):
        x = out['branches'][b]
        if base['mean_abs_wz'] > EPS:
            x['mean_abs_wz_vs_recorded_pct'] = 100.0 * (x['mean_abs_wz'] - base['mean_abs_wz']) / base['mean_abs_wz']
    return out


# ----------------------------------------------------------------------------
# 报告与绘图
# ----------------------------------------------------------------------------


def _fmt(value, spec='{:.3f}'):
    if value is None:
        return 'n/a'
    try:
        if isinstance(value, float) and not np.isfinite(value):
            return 'n/a'
        return spec.format(value)
    except (TypeError, ValueError):
        return str(value)


def write_report(session_dir, metrics, replay):
    out_dir = os.path.join(session_dir, 'analysis')
    os.makedirs(out_dir, exist_ok=True)
    lines = []
    add = lines.append
    add(f"# SRU 单点模式分析：{metrics['session']}\n")
    if metrics.get('note'):
        add(f"备注：{metrics['note']}\n")
    w = metrics['window']
    add(f"任务窗口：{w['duration_s']:.1f} s（{w['source']}），"
        f"记录条数：{metrics['counts']}\n")
    add('## 1. 轨迹与 S 形指标\n')
    segs = metrics.get('segments', [])
    tr = metrics.get('trajectory', {})
    usable = [s for s in segs if s.get('steps', 0) >= 3 and 'path_length_m' in s]
    if usable:
        add(f"共 {metrics.get('segment_count', len(segs))} 个目标段，逐段统计（跨目标拼接的整段指标不作数）：\n")
        add('| # | 目标 | 时长 s | 步数 | 直线 m | 路径 m | 横向 RMS m | 横向范围 m | 摆动次数 | 目标方位° | 机器人航向° | mean |wz| | wz RMS°/s | wz 峰值°/s | 角加速°/s² | wz 过零 | 速度方向误差° | odom 航向 HF° | 终点误差 m |')
        add('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
        for s in usable:
            add(f"| {s.get('goal_index')} | {_fmt(s.get('target_dist_start_m'), '{:.1f}')}m | "
                f"{_fmt(s.get('duration_s'), '{:.1f}')} | {s.get('steps')} | "
                f"{_fmt(s.get('straight_line_m'), '{:.2f}')} | {_fmt(s.get('path_length_m'), '{:.2f}')} | "
                f"{_fmt(s.get('lateral_rms_m'), '{:.2f}')} | {_fmt(s.get('lateral_range_m'), '{:.2f}')} | "
                f"{s.get('swing_count', '-')} | {_fmt(s.get('bearing_range_deg'), '{:.0f}')} | "
                f"{_fmt(s.get('odom_yaw_range_deg'), '{:.0f}')} | "
                f"{_fmt(s.get('cmd_wz_mean_abs'), '{:.2f}')} | {_fmt(s.get('actual_wz_rms_dps'), '{:.1f}')} | "
                f"{_fmt(s.get('actual_wz_peak_dps'), '{:.1f}')} | {_fmt(s.get('yaw_accel_rms_dps2'), '{:.0f}')} | "
                f"{s.get('cmd_wz_zero_crossings', '-')} | "
                f"{_fmt(s.get('vel_input_dir_err_deg'), '{:.1f}')} | {_fmt(s.get('odom_yaw_hf_std_deg'), '{:.2f}')} | "
                f"{_fmt(s.get('final_dist_m'), '{:.2f}')} |")
        long_segs = [s for s in usable if (s.get('straight_line_m') or 0) >= 1.0]
        if long_segs:
            worst = max(long_segs, key=lambda s: (s.get('lateral_rms_m') or 0))
            ratio = (worst.get('lateral_rms_m') or 0) / max(worst.get('straight_line_m') or EPS, EPS)
            add(f"\n最明显的一段是第 {worst.get('goal_index')} 段（{_fmt(worst.get('target_dist_start_m'), '{:.1f}')} m）："
                f"横向 RMS {_fmt(worst.get('lateral_rms_m'))} m，占直线距离的 {100 * ratio:.0f}%，"
                f"横向范围 {_fmt(worst.get('lateral_range_m'))} m，目标方位摆幅 {_fmt(worst.get('bearing_range_deg'), '{:.0f}')}°，"
                f"机器人航向摆幅 {_fmt(worst.get('odom_yaw_range_deg'), '{:.0f}')}°，"
                f"mean |wz| {_fmt(worst.get('cmd_wz_mean_abs'))} rad/s；"
                f"实际偏航角速度 RMS {_fmt(worst.get('actual_wz_rms_dps'), '{:.1f}')}°/s、"
                f"峰值 {_fmt(worst.get('actual_wz_peak_dps'), '{:.1f}')}°/s、"
                f"角加速度 RMS {_fmt(worst.get('yaw_accel_rms_dps2'), '{:.0f}')}°/s²。")
    elif tr:
        add(f"- 轨迹来源：{tr.get('source')}；目标：{tr.get('goal_source')}")
        add(f"- 路径长度 {_fmt(tr.get('path_length_m'))} m，直线距离 {_fmt(tr.get('straight_line_m'))} m，"
            f"平均速度 {_fmt(tr.get('mean_speed_mps'))} m/s，"
            f"终点距目标 {_fmt(tr.get('final_dist_to_goal_m'))} m")
        if 'lateral_rms_m' in tr:
            add(f"- 横向偏差 RMS {_fmt(tr['lateral_rms_m'])} m，范围 {_fmt(tr['lateral_range_m'])} m，"
                f"过零 {tr['lateral_zero_crossings']} 次，显著摆动 {tr['swing_count']} 次"
                f"（平均幅度 {_fmt(tr.get('swing_amplitude_mean_m'))} m），"
                f"横向主周期 {_fmt(tr.get('lateral_dominant_period_s'), '{:.1f}')} s")
            add(f"- 极值序列：{[round(v, 2) for v in tr.get('swing_extrema_m', [])]}")
            if not tr.get('goal_xy'):
                add('- 注意：没有固定锁存目标，横向偏差参考线取“起点→终点”，对多航点/路径模式只作粗略参考；'
                    '单点模式请确保控制器开了 debug_policy_trace。')
        else:
            add('- 轨迹近似静止或参考线太短，无法计算 S 形指标。')
    else:
        add('- 轨迹点不足，无法计算。')
    add('\n## 2. 策略输入的速度观测\n')
    vc = metrics.get('velocity_input', {})
    if vc:
        add(f"- odom_twist_frame = `{vc.get('odom_twist_frame')}`")
        if vc.get('detected_twist_frame'):
            add(f"- 位姿位移积分判定：odom twist 实际为 **{vc['detected_twist_frame']} 系**"
                f"（{vc.get('windows')} 个 1 s 窗口）；"
                f"按 base 系解释的预测位移误差 {_fmt(vc.get('raw_vs_displacement_angle_deg'), '{:.1f}')}°，"
                f"按 world 系解释 {_fmt(vc.get('legacy_vs_displacement_angle_deg'), '{:.1f}')}°，"
                f"速度比分别为 {_fmt(vc.get('raw_vs_displacement_speed_ratio'), '{:.2f}')}"
                f" / {_fmt(vc.get('legacy_vs_displacement_speed_ratio'), '{:.2f}')}")
            if vc.get('detected_twist_frame') == 'world' and vc.get('controller_twist_frame') == 'world':
                add('- 结论：本机 odom twist 与控制器假设一致（world 系），**未复现“二次旋转”问题**；'
                    'E2 的 `odom_twist_frame=base` 预计不会改善。')
            elif vc.get('detected_twist_frame') == 'base' and vc.get('controller_twist_frame') != 'base':
                add('- 结论：本机 odom twist 是 base 系，而控制器按 world 系又旋转了一次；'
                    '速度观测存在坐标系问题，E2 值得做。')
        add(f"- 策略输入与 odom 原始 twist 的差异：平均速度误差 {_fmt(vc.get('mean_abs_speed_error_mps'))} m/s，"
            f"平均方向误差 {_fmt(vc.get('mean_direction_error_deg'), '{:.1f}')}°；"
            f"p95 方向误差 {_fmt(vc.get('p95_direction_error_deg'), '{:.1f}')}°，"
            f"最大 {_fmt(vc.get('max_direction_error_deg'), '{:.1f}')}°；"
            f"窗口平均 |航向| {_fmt(vc.get('mean_abs_yaw_deg'), '{:.1f}')}°")
        add("- 说明：机上 Super-LIO 若采用 2026-11-16 之后的版本，odom twist 会按 ROS 标准放在 base 系；"
            "本次用位姿位移积分判定为 world 系，说明机上仍是旧约定（或 odom 来源与预期不同）。"
            "以上判定不依赖版本假设。")
    cl = metrics.get('control_loop', {})
    if cl:
        add(f"- 控制周期：均值 {_fmt(cl.get('period_mean_ms'), '{:.0f}')} ms，"
            f"std {_fmt(cl.get('period_std_ms'), '{:.0f}')} ms，"
            f"p95 {_fmt(cl.get('period_p95_ms'), '{:.0f}')} ms"
            f"（名义 200 ms / 5 Hz）")
        if cl.get('odom_age_mean_ms') is not None:
            add(f"- 策略步时 odom 消息年龄：均值 {_fmt(cl.get('odom_age_mean_ms'), '{:.0f}')} ms，"
                f"p95 {_fmt(cl.get('odom_age_p95_ms'), '{:.0f}')} ms")
        if cl.get('depth_age_mean_ms') is not None:
            add(f"- 策略步时深度帧年龄：均值 {_fmt(cl.get('depth_age_mean_ms'), '{:.0f}')} ms，"
                f"p95 {_fmt(cl.get('depth_age_p95_ms'), '{:.0f}')} ms")
    else:
        add('- 无 policy_steps 或不满足统计条件（需要控制器开 debug_policy_trace）。')
    add('\n## 3. 目标方位角与指令摆动\n')
    if metrics.get('segment_count', 1) > 1:
        add('（跨目标段拼接后的统计，仅供参考；逐段数值见第 1 节表格）')
    bc = metrics.get('bearing_and_command', {})
    if bc:
        add(f"- 目标方位角范围 {_fmt(bc.get('bearing_range_deg'), '{:.2f}')}°，"
            f"高频抖动 std {_fmt(bc.get('bearing_hf_std_deg'), '{:.2f}')}°（p95 {_fmt(bc.get('bearing_hf_p95_deg'), '{:.2f}')}°）")
        add(f"- |cmd_wz| 均值 {_fmt(bc.get('cmd_wz_mean_abs'))} rad/s，高频 std {_fmt(bc.get('cmd_wz_hf_std'))}，"
            f"过零 {bc.get('cmd_wz_zero_crossings')} 次，饱和占比 {_fmt(100 * bc.get('cmd_wz_saturation_frac', np.nan), '{:.1f}')}%")
        c1 = bc.get('corr_bearing_cmd_wz') or {}
        c2 = bc.get('corr_bearing_hf_cmd_hf') or {}
        add(f"- 方位角↔cmd_wz 相关 {_fmt(c1.get('corr'), '{:.2f}')}（滞后 {_fmt(c1.get('lag_s'), '{:.1f}')} s）；"
            f"高频分量相关 {_fmt(c2.get('corr'), '{:.2f}')}")
        bp = bc.get('bearing_period') or {}
        cp = bc.get('cmd_wz_period') or {}
        add(f"- 方位角主周期 {_fmt(bp.get('period_s'), '{:.1f}')} s；cmd_wz 主周期 {_fmt(cp.get('period_s'), '{:.1f}')} s")
    else:
        add('- 无 policy_steps。')
    add('\n## 4. 定位抖动（odom world / map / IMU）\n')
    lj = metrics.get('localization_jitter', {})
    if lj:
        add(f"- /lio 航向高频抖动 std {_fmt(lj.get('world_yaw_hf_std_deg'), '{:.2f}')}°；"
            f"位置高频抖动 std {_fmt(lj.get('world_pos_std_m'), '{:.3f}')} m")
        if lj.get('bearing_noise_from_yaw_deg_est') is not None:
            add(f"- 目标方位角的航向噪声贡献估计 ≈ {_fmt(lj.get('bearing_noise_from_yaw_deg_est'), '{:.2f}')}°")
        if 'world_map_yaw_diff_std_deg' in lj:
            add(f"- /lio 与 /loc 的航向差：均值 {_fmt(lj.get('world_map_yaw_diff_mean_deg'), '{:.2f}')}°，"
                f"std {_fmt(lj.get('world_map_yaw_diff_std_deg'), '{:.2f}')}°，"
                f"范围 {_fmt(lj.get('world_map_yaw_diff_range_deg'), '{:.2f}')}°")
        if 'imu_odom_yawrate_corr' in lj:
            add(f"- IMU 角速度 vs odom 航向速率：相关 {_fmt(lj.get('imu_odom_yawrate_corr'), '{:.2f}')}，"
                f"拟合残差 std {_fmt(lj.get('imu_odom_yawrate_residual_std_dps'), '{:.2f}')} °/s "
                f"（残差越大，odom 的转动中有越多 IMU 解释不了的部分 → 定位噪声/跳变）")
        if 'static_yaw_std_deg' in lj:
            add(f"- 静止段（{_fmt(lj.get('static_window_s'), '{:.1f}')} s）：航向 std "
                f"{_fmt(lj.get('static_yaw_std_deg'), '{:.2f}')}°，位置 std "
                f"{_fmt(lj.get('static_pos_std_m'), '{:.3f}')} m —— 这是定位噪声地板")
        ls = metrics.get('localization_status', {})
        if ls and ls.get('messages'):
            add(f"- 定位状态记录 {ls['messages']} 条；state 计数：{ls.get('state_counts')}")
            interesting = {k: v for k, v in (ls.get('numeric_fields') or {}).items()
                           if any(s in k.lower() for s in ('corr', 'valid', 'score', 'match', 'err', 'resid'))}
            for key, stats in list(interesting.items())[:6]:
                add(f"- /loc/status `{key}`: min {_fmt(stats['min'])} / mean {_fmt(stats['mean'])} / max {_fmt(stats['max'])}")
    else:
        add('- 数据不足。')
    add('\n## 5. 深度输入\n')
    dh = metrics.get('depth_health', {})
    if dh:
        add(f"- 窗口内 {dh.get('frames_in_window')} 帧；空洞比例均值 {_fmt(100 * dh.get('zero_ratio_mean', np.nan), '{:.1f}')}%，"
            f"最大 {_fmt(100 * dh.get('zero_ratio_max', np.nan), '{:.1f}')}%；"
            f"近点比例均值 {_fmt(100 * dh.get('near_ratio_mean', np.nan), '{:.1f}')}%；"
            f"空洞>40% 的帧：{dh.get('void_frames_gt_40pct')}")
    else:
        add('- 未记录深度。')
    cg = metrics.get('camera_geometry', {})
    if cg and 'floor_pitch_deg' in cg:
        add(f"- 相机几何自检（{cg.get('frames_used')} 帧深度拟合地面）：俯仰约 "
            f"**{_fmt(cg.get('floor_pitch_deg'), '{:.1f}')}°**，高度约 "
            f"{_fmt(cg.get('camera_height_m'), '{:.2f}')} m；"
            f"实机有效 FOV 约 {_fmt(cg.get('real_hfov_deg'), '{:.0f}')}°×{_fmt(cg.get('real_vfov_deg'), '{:.0f}')}°"
            "（640×480→64×40 非等比缩放后）。"
            f"训练相机：下俯 {_fmt(cg.get('training_pitch_deg'), '{:.0f}')}°，"
            f"FOV {_fmt(cg.get('training_hfov_deg'), '{:.0f}')}°×{_fmt(cg.get('training_vfov_deg'), '{:.0f}')}°。")
        if cg.get('aspect_stretch'):
            add(f"- 源图宽高比 {_fmt(cg.get('source_aspect'), '{:.2f}')} → 64×40 (1.60)，"
                f"水平相对垂直多放大 {_fmt(cg.get('aspect_stretch'), '{:.2f}')}×；"
                "训练是 192×120 (1.60) → 64×40（1.00×，无畸变）。")
        if abs(cg['floor_pitch_deg'] - cg.get('training_pitch_deg', 20.0)) > 5.0:
            add('- **相机俯仰与训练不一致**：这会让策略看到的深度图整体几何偏移，是重点 A/B 项。')
    add('\n## 6. 目标流（单点锁存 vs 持续重锁）\n')
    gs = metrics.get('goal_stream', {})
    if gs:
        add(f"- 窗口内 base 相对点 {gs.get('base_goals_in_window')} 条，频率 "
            f"{_fmt(gs.get('rate_hz'), '{:.1f}')} Hz；消息时延均值 "
            f"{_fmt(gs.get('stamp_age_mean_ms'), '{:.0f}')} ms，p95 "
            f"{_fmt(gs.get('stamp_age_p95_ms'), '{:.0f}')} ms")
        add(f"- 锁存世界目标逐条跳变：均值 {_fmt(gs.get('latched_target_jump_mean_m'))} m，"
            f"最大 {_fmt(gs.get('latched_target_jump_max_m'))} m"
            + (f"；{gs['note']}" if gs.get('note') else ''))
        if gs.get('stamp_age_mean_ms') is None:
            add('- 上游 `/goal_pose` 的 `header.stamp` 为 0 或缺失，消息时延无法测量；'
                '建议 VLN 侧填捕获时间戳，才能区分“点太旧”与“策略问题”。')
    else:
        add('- 窗口内没有 base 相对点记录（或目标为世界系）。')
    add('\n## 7. 策略回放反事实（可选）\n')
    if replay:
        if replay.get('error'):
            add(f"- 分支回放未完成：{replay['error']}")
        elif 'steps_replayed' not in replay:
            add('- 分支回放未产生结果。')
        else:
            add(f"- 回放步数 {replay['steps_replayed']}")
            rows = [
                ('recorded_state（复现校验）', 'recorded_state'),
                ('corrected_vel（修正速度观测）', 'corrected_vel'),
                ('smooth_target（平滑目标方位/航向）', 'smooth_target'),
                ('depth_far（忽略深度障碍）', 'depth_far'),
            ]
            add('| 分支 | mean |wz| | std wz | wz 过零 | mean vx | 相对复现分支变化 |')
            add('|---|---:|---:|---:|---:|---:|')
            for label, key in rows:
                b = replay['branches'][key]
                change = b.get('mean_abs_wz_vs_recorded_pct')
                add(f"| {label} | {_fmt(b.get('mean_abs_wz'))} | {_fmt(b.get('std_wz'))} | "
                    f"{b.get('wz_zero_crossings')} | {_fmt(b.get('mean_vx'))} | "
                    f"{_fmt(change, '{:+.1f}%') if change is not None else '-'} |")
            rs = replay['branches']['recorded_state']
            add(f"\n复现校验：cmd_wz RMSE {_fmt(rs.get('reproduction_rmse_wz'))}，"
                f"相关 {_fmt(rs.get('reproduction_corr_wz'), '{:.2f}')}。"
                '相关高说明输入拼装正确；再看 corrected_vel / smooth_target / depth_far '
                '哪个分支显著降低 |wz| 与过零数，就是最可能的成因方向。')
    cl = (replay or {}).get('closed_loop', {}) if isinstance(replay, dict) else {}
    if cl and cl.get('cases'):
        add('\n### 策略单独闭环（固定/合成深度、完美机体系速度反馈）\n')
        add('| 用例 | 步数 | 时长 s | 终点误差 m | 横向 RMS m | 横向范围 m | 航向摆幅° | mean |wz| |')
        add('|---|---:|---:|---:|---:|---:|---:|---:|')
        for c in cl['cases']:
            if c.get('error'):
                add(f"| {c.get('case')} | - | - | - | - | - | - | {c['error'][:40]} |")
                continue
            add(f"| {c.get('case')} | {c.get('steps')} | {_fmt(c.get('duration_s'), '{:.1f}')} | "
                f"{_fmt(c.get('final_dist_m'), '{:.2f}')} | {_fmt(c.get('lateral_rms_m'), '{:.2f}')} | "
                f"{_fmt(c.get('lateral_range_m'), '{:.2f}')} | {_fmt(c.get('yaw_range_deg'), '{:.0f}')} | "
                f"{_fmt(c.get('mean_abs_wz'), '{:.2f}')} |")
        add('\n这张表回答“策略在理想条件下会不会自己画 S”。若合成对称地面下横向 RMS 仍随距离增长、'
            '航向大幅摆动，则不是定位或执行层，而是策略/观测语义本身。')
    elif replay:
        add('\n策略单独闭环未运行（需要 onnxruntime）。')
    if not replay:
        add('- 回放未运行（加 `--replay` 开启，需要 onnxruntime 和记录里的深度帧）。')
    add('\n## 8. 归因提示\n')
    for h in metrics.get('hints', []):
        add(f'- {h}')
    if metrics.get('warnings'):
        add('\n## 警告\n')
        for wmsg in metrics['warnings']:
            add(f'- {wmsg}')

    report_path = os.path.join(out_dir, 'REPORT.md')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    return report_path


def make_plots(session_dir, data, metrics, replay):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    out_dir = os.path.join(session_dir, 'analysis')
    os.makedirs(out_dir, exist_ok=True)
    figures = []
    w = metrics['window']
    t0 = w['t0']

    def save(fig, name):
        path = os.path.join(out_dir, name)
        fig.tight_layout()
        fig.savefig(path, dpi=130)
        plt.close(fig)
        figures.append(path)

    steps = [s for s in data['steps']
             if s.get('state') == 'running' and np.isfinite(fnum(s.get('host_t')))]
    if len(steps) >= 5:
        t = np.array([float(s['host_t']) for s in steps]) - t0
        pos = np.array([[fnum(v) for v in s.get('pos_w', [np.nan, np.nan])[:2]] for s in steps])
        tb = np.array([[fnum(v) for v in s.get('target_b', [np.nan] * 3)[:2]] for s in steps])
        tw = np.array([[fnum(v) for v in s.get('twist', [np.nan] * 3)[:3]] for s in steps])
        beta = np.degrees(np.arctan2(tb[:, 1], tb[:, 0]))
        stw = np.array([np.array([fnum(v) for v in s.get('odom_twist_raw', [np.nan] * 6)[:6]])
                        for s in steps])

        # 图 1：轨迹 + 横向偏差
        tr = metrics.get('trajectory', {})
        if np.all(np.isfinite(pos[:, 0])):
            fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
            axes[0].plot(pos[:, 0], pos[:, 1], '-', lw=1.5, label='trajectory')
            axes[0].scatter([pos[0, 0]], [pos[0, 1]], c='g', s=30, label='start')
            if tr.get('goal_xy'):
                axes[0].scatter([tr['goal_xy'][0]], [tr['goal_xy'][1]], c='r', marker='*', s=120, label='latched goal')
            axes[0].set_aspect('equal', adjustable='datalim')
            axes[0].set_xlabel('world x [m]')
            axes[0].set_ylabel('world y [m]')
            axes[0].set_title('trajectory (world)')
            axes[0].legend(loc='best', fontsize=8)
            axes[0].grid(alpha=0.3)
            prof = tr.get('lateral_profile')
            if prof:
                axes[1].plot(prof['along_m'], prof['lateral_m'], '-')
                axes[1].axhline(0.0, color='k', lw=0.6)
                axes[1].set_xlabel('along-track [m]')
                axes[1].set_ylabel('lateral offset [m]')
                axes[1].set_title('lateral deviation from start->goal line')
                axes[1].grid(alpha=0.3)
            save(fig, '01_trajectory.png')

        # 图 2：方位角 / cmd_wz / 实际 wz / 航向
        ow = odom_series(data['odom_world'])
        m = (ow['t'] >= t0)
        fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
        axes[0].plot(t, beta, '.', ms=3, label='target bearing (policy input)')
        axes[0].set_ylabel('deg')
        axes[0].legend(loc='upper right', fontsize=8)
        axes[0].grid(alpha=0.3)
        axes[1].plot(t, tw[:, 2], label='cmd_wz (final)')
        axes[1].plot(t, stw[:, 5], alpha=0.6, label='odom wz (base twist)')
        axes[1].set_ylabel('rad/s')
        axes[1].legend(loc='upper right', fontsize=8)
        axes[1].grid(alpha=0.3)
        axes[2].plot(ow['t'][m] - t0, ow['yaw_deg'][m], label='odom world yaw')
        if len(data['odom_map']):
            om = odom_series(data['odom_map'])
            mm = om['t'] >= t0
            axes[2].plot(om['t'][mm] - t0, om['yaw_deg'][mm], label='odom map yaw', alpha=0.7)
        if data['imu']:
            ti = col(data['imu'], 'host_t')
            gz = col(data['imu'], 'gz')
            mi = (ti >= t0) & np.isfinite(gz)
            # 只画角速度，量纲不同，放第二个 y 轴
            ax2 = axes[2].twinx()
            ax2.plot(ti[mi] - t0, np.degrees(gz[mi]), color='0.6', alpha=0.5, label='IMU gz (deg/s)')
            ax2.set_ylabel('IMU gz [deg/s]', color='0.5')
        axes[2].set_xlabel('t since task start [s]')
        axes[2].set_ylabel('yaw [deg]')
        axes[2].legend(loc='upper right', fontsize=8)
        axes[2].grid(alpha=0.3)
        save(fig, '02_bearing_cmd_yaw.png')

        # 图 3：速度观测一致性
        fed = np.array([[fnum(v) for v in s.get('lin_vel', [np.nan] * 3)[:2]] for s in steps])
        raw = stw[:, :2]
        fig, axes = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True)
        axes[0].plot(t, fed[:, 0], label='fed vx (policy)')
        axes[0].plot(t, fed[:, 1], label='fed vy (policy)')
        axes[0].set_ylabel('m/s')
        axes[0].legend(loc='upper right', fontsize=8)
        axes[0].grid(alpha=0.3)
        axes[0].set_title('velocity fed to policy')
        axes[1].plot(t, raw[:, 0], label='true body vx (odom twist)')
        axes[1].plot(t, raw[:, 1], label='true body vy (odom twist)')
        axes[1].set_xlabel('t since task start [s]')
        axes[1].set_ylabel('m/s')
        axes[1].legend(loc='upper right', fontsize=8)
        axes[1].grid(alpha=0.3)
        axes[1].set_title('odom child-frame twist (ground input)')
        save(fig, '03_velocity_input.png')

        # 图 4：频谱
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
        for ax, series, label in ((axes[0], beta, 'target bearing'), (axes[1], tw[:, 2], 'cmd_wz')):
            tu = np.arange(t[0], t[-1], 0.1)
            if tu.size > 8:
                yu = np.interp(tu, t[np.isfinite(series)], series[np.isfinite(series)])
                yu = yu - yu.mean()
                spec = np.abs(np.fft.rfft(yu * np.hanning(yu.size)))
                freqs = np.fft.rfftfreq(yu.size, 0.1)
                ax.semilogy(freqs, spec + 1e-9)
                ax.set_xlim(0, 3.0)
            ax.set_xlabel('Hz')
            ax.set_title(label)
            ax.grid(alpha=0.3)
        save(fig, '04_spectra.png')

    # 图 5：回放分支对比
    if replay and replay.get('branches') and not replay.get('error'):
        branches = replay['branches']
        labels = ['recorded', 'corrected_vel', 'smooth_target', 'depth_far']
        keys = ['recorded_state', 'corrected_vel', 'smooth_target', 'depth_far']
        wz = [branches[k].get('mean_abs_wz', 0.0) for k in keys]
        zc = [branches[k].get('wz_zero_crossings', 0) for k in keys]
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
        axes[0].bar(labels, wz)
        axes[0].set_ylabel('mean |cmd_wz| [rad/s]')
        axes[0].set_title('yaw command energy by replay branch')
        axes[1].bar(labels, zc)
        axes[1].set_ylabel('wz zero crossings')
        axes[1].set_title('yaw oscillation count by replay branch')
        for ax in axes:
            ax.grid(alpha=0.3, axis='y')
            ax.tick_params(axis='x', labelsize=8)
        save(fig, '05_replay_counterfactual.png')

    return figures


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('session', help='sru_record.py 生成的会话目录')
    parser.add_argument('--replay', action='store_true', help='用记录的输入回放策略并做反事实分支')
    parser.add_argument('--vae-model', default=None)
    parser.add_argument('--policy-model', default=None)
    args = parser.parse_args()

    data = load_session(os.path.abspath(args.session))
    metrics = compute_metrics(data)
    replay = replay_session(data, metrics, args) if args.replay else {}
    if args.replay:
        closed = run_closed_loop_tests(data)
        if closed:
            if isinstance(replay, dict):
                replay['closed_loop'] = closed
            else:
                replay = {'closed_loop': closed}
    out_dir = os.path.join(os.path.abspath(args.session), 'analysis')
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'metrics.json'), 'w', encoding='utf-8') as f:
        json.dump({'metrics': metrics, 'replay': replay}, f, ensure_ascii=False, indent=2)
    report = write_report(os.path.abspath(args.session), metrics, replay)
    figures = make_plots(os.path.abspath(args.session), data, metrics, replay)

    print(f'报告: {report}')
    for fig in figures:
        print(f'图:   {fig}')
    print('\n关键数字:')
    for s in metrics.get('segments', []):
        if s.get('steps', 0) >= 3 and 'lateral_rms_m' in s:
            print(f"  段{s.get('goal_index')}（{s.get('target_dist_start_m', float('nan')):.1f}m）："
                  f"横向 RMS {s['lateral_rms_m']:.2f} m / 范围 {s['lateral_range_m']:.2f} m，"
                  f"目标方位 {s.get('bearing_range_deg', float('nan')):.0f}°/机器人航向 {s.get('odom_yaw_range_deg', float('nan')):.0f}°，"
                  f"wz RMS/峰值 {s.get('actual_wz_rms_dps', float('nan')):.1f}/"
                  f"{s.get('actual_wz_peak_dps', float('nan')):.1f}°/s，"
                  f"角加速 {s.get('yaw_accel_rms_dps2', float('nan')):.0f}°/s²，"
                  f"终点误差 {s.get('final_dist_m', float('nan')):.2f} m")
    vc = metrics.get('velocity_input', {})
    if vc:
        err = vc.get('mean_direction_error_deg')
        err_s = f'{err:.1f}' if err is not None else 'n/a'
        print(f"  速度观测：策略输入 vs odom 原始 twist 方向误差 {err_s}° | "
              f"twist 实测 {vc.get('detected_twist_frame', '?')} 系 / "
              f"控制器设置 {vc.get('controller_twist_frame', '?')} 系")
    for hint in metrics.get('hints', []):
        print(f'  - {hint}')


if __name__ == '__main__':
    main()
