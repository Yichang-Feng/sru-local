#!/usr/bin/env python3
"""把 E1（以及对比用 E2）记录画成适合讲解的图。

用法：
    PYTHONPATH=$HOME/.local/lib/sru-local-python /usr/bin/python3 \
        sru_ws/tools/make_e1_figures.py

输出到 <E1 会话>/analysis/figures/。
"""

import json
import math
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.patches import FancyArrowPatch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_sru_run as A

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
E1 = os.path.join(ROOT, 'sru_diagnostics', 'run_20261210_172441_E1_baseline')
E2 = os.path.join(ROOT, 'sru_diagnostics', 'run_20261210_172643_E2_twist_base')
OUT = os.path.join(E1, 'analysis', 'figures')
os.makedirs(OUT, exist_ok=True)

C = {
    'blue': '#2563eb', 'orange': '#ea580c', 'green': '#16a34a',
    'red': '#dc2626', 'purple': '#7c3aed', 'gray': '#6b7280',
    'light': '#e5e7eb', 'dark': '#111827',
}
SEG_COLORS = ['#2563eb', '#ea580c', '#16a34a', '#dc2626', '#7c3aed']

# 系统 Noto CJK 是 .ttc 集合；Matplotlib 3.5 需要 addfont 后按名字使用。
_font_path = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
try:
    fm.fontManager.addfont(_font_path)
    _font_name = fm.FontProperties(fname=_font_path).get_name()
except Exception:
    _font_name = 'DejaVu Sans'

plt.rcParams.update({
    'font.family': _font_name,
    'font.sans-serif': [_font_name, 'DejaVu Sans'],
    'axes.unicode_minus': False,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'axes.edgecolor': '#9ca3af',
    'axes.grid': True,
    'grid.color': '#e5e7eb',
    'grid.linewidth': 0.8,
    'axes.titlesize': 12,
    'axes.labelsize': 10.5,
    'xtick.labelsize': 9.5,
    'ytick.labelsize': 9.5,
    'legend.fontsize': 9,
})


def load_metrics(session):
    with open(os.path.join(session, 'analysis', 'metrics.json'), encoding='utf-8') as f:
        return json.load(f)['metrics']


def load_replay(session):
    with open(os.path.join(session, 'analysis', 'metrics.json'), encoding='utf-8') as f:
        return json.load(f).get('replay') or {}


def quat_yaw(q):
    if not q:
        return 0.0
    qw, qx, qy, qz = [float(v) for v in q[:4]]
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def segment_local(seg):
    ss = seg['steps']
    t = np.array([float(s['host_t']) for s in ss])
    pos = np.array([[float(s['pos_w'][0]), float(s['pos_w'][1])] for s in ss])
    tw = ss[0].get('target_w')
    target = np.array([float(tw[0]), float(tw[1])])
    vec = target - pos[0]
    dist = float(np.linalg.norm(vec))
    h = math.atan2(vec[1], vec[0])
    R = np.array([[math.cos(h), math.sin(h)], [-math.sin(h), math.cos(h)]])
    local = (pos - pos[0]) @ R.T
    return t, pos, target, dist, local


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=170, bbox_inches='tight')
    plt.close(fig)
    print('saved', path)
    return path


def fig_overview(data, metrics):
    segs = A.assign_segments(
        [s for s in data['steps'] if s.get('state') == 'running'], data['goals'])
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 8.0))
    axs = axes.ravel()
    for i, seg in enumerate(segs[:5]):
        ax = axs[i]
        t, pos, target, dist, local = segment_local(seg)
        m = [s for s in metrics['segments'] if s.get('goal_index') == i]
        info = m[0] if m else {}
        ax.plot(local[:, 0], local[:, 1], '-', color=SEG_COLORS[i], lw=2.2, label='实际轨迹')
        ax.plot([0, dist], [0, 0], '--', color=C['gray'], lw=1.2, label='直线参考')
        ax.scatter([0], [0], c=C['dark'], marker='X', s=80, zorder=5, label='起点')
        ax.scatter([dist], [0], c=SEG_COLORS[i], marker='*', s=180, zorder=5, label='目标')
        ax.set_aspect('equal', adjustable='datalim')
        ax.set_xlabel('沿目标方向 (m)')
        ax.set_ylabel('横向 (m)')
        ax.set_title(f"段{i}：目标 {dist:.1f} m，横向 RMS {info.get('lateral_rms_m', float('nan')):.2f} m")
        ax.grid(alpha=0.35)
        if i == 0:
            ax.legend(loc='lower left', fontsize=8)
        # 标注最大横向偏差
        if len(local):
            k = int(np.argmax(np.abs(local[:, 1])))
            ax.annotate(f"最大 {abs(local[k, 1]):.2f} m", xy=(local[k, 0], local[k, 1]),
                        xytext=(local[k, 0] + 0.1, local[k, 1] - 0.18),
                        fontsize=8.5, color=SEG_COLORS[i],
                        arrowprops=dict(arrowstyle='->', color=SEG_COLORS[i], lw=0.8))
    # 第 6 格：横向 RMS 汇总
    ax = axs[5]
    ids = [i for i in range(5)]
    vals = []
    for i in ids:
        m = [s for s in metrics['segments'] if s.get('goal_index') == i]
        vals.append(m[0].get('lateral_rms_m', 0.0) if m else 0.0)
    bars = ax.bar([f'段{i}' for i in ids], vals, color=SEG_COLORS[:5], alpha=0.85)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f'{v:.2f}', ha='center', fontsize=9)
    ax.set_ylabel('横向 RMS (m)')
    ax.set_title('各目标段横向偏差')
    ax.grid(axis='y', alpha=0.35)
    ax.set_ylim(0, max(vals) * 1.25 + 0.02)
    fig.suptitle('E1 单点模式：5 个顺序目标段的实际轨迹（已转到“起点→目标”局部坐标）',
                 fontsize=15, fontweight='bold')
    fig.text(0.5, 0.005,
             '段0 为 3 m 目标，横向 RMS 0.33 m、最大 0.56 m；段间前两次有人工遥控挪回起点。',
             ha='center', fontsize=10, color=C['gray'])
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    return save(fig, '01_trajectory_overview.png')


def fig_seg0_detail(data, metrics):
    steps = [s for s in data['steps'] if s.get('state') == 'running']
    goals = data['goals']
    seg = A.assign_segments(steps, goals)[0]
    t, pos, target, dist, local = segment_local(seg)
    tr = t - t[0]
    tw = np.array([[float(s['target_b'][0]), float(s['target_b'][1])] for s in seg['steps']])
    beta = np.degrees(np.arctan2(tw[:, 1], tw[:, 0]))
    yaw = np.degrees([quat_yaw(s['quat_w']) for s in seg['steps']])
    cmd_wz = np.array([float(s['twist'][2]) for s in seg['steps']])
    odom = A.odom_series(data['odom_world'])
    odom_wz = np.interp(t, odom['t'], odom['tw_ang_z'])
    speed = np.interp(t, odom['t'], np.hypot(odom['tw_lin_x'], odom['tw_lin_y']))

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.4))
    ax = axes[0, 0]
    ax.plot(local[:, 0], local[:, 1], '-', color=C['blue'], lw=2.4, label='实际轨迹')
    ax.plot([0, dist], [0, 0], '--', color=C['gray'], lw=1.2, label='直线参考')
    ax.scatter([0], [0], c=C['dark'], marker='X', s=90, label='起点')
    ax.scatter([dist], [0], c=C['red'], marker='*', s=200, label='目标')
    ax.set_aspect('equal', adjustable='datalim')
    ax.set_xlabel('沿目标方向 (m)')
    ax.set_ylabel('横向 (m)')
    ax.set_title(f'段0（3 m）：路径 {np.sum(np.linalg.norm(np.diff(pos, axis=0), axis=1)):.2f} m vs 直线 3.00 m')
    ax.legend(loc='lower left', fontsize=8.5)
    ax.grid(alpha=0.35)

    ax = axes[0, 1]
    lat = local[:, 1]
    ax.plot(local[:, 0], lat, '-o', ms=3, color=C['orange'], lw=1.8)
    ax.fill_between(local[:, 0], 0, lat, color=C['orange'], alpha=0.16)
    ax.axhline(0, color=C['gray'], lw=0.8)
    k = int(np.argmax(np.abs(lat)))
    ax.annotate(f'最大 {abs(lat[k]):.2f} m', xy=(local[k, 0], lat[k]),
                xytext=(0.9, -0.05), fontsize=10, color=C['orange'],
                arrowprops=dict(arrowstyle='->', color=C['orange'], lw=1.0))
    ax.set_xlabel('沿目标方向 (m)')
    ax.set_ylabel('横向偏差 (m)')
    ax.set_title(f'横向偏差：RMS {np.sqrt(np.mean(lat**2)):.2f} m，范围 {lat.max()-lat.min():.2f} m')
    ax.grid(alpha=0.35)

    ax = axes[1, 0]
    ax.plot(tr, beta, '-o', ms=3, color=C['purple'], label='目标方位角（策略输入）')
    ax.plot(tr, yaw, '-', color=C['dark'], lw=1.4, label='机器人航向')
    ax.set_xlabel('段内时间 (s)')
    ax.set_ylabel('角度 (°)')
    ax.set_title('目标在正前方，但机器人先右转：方位角与航向都摆到 ±30° 以上')
    ax.legend(loc='upper right')
    ax.grid(alpha=0.35)

    ax = axes[1, 1]
    ax.plot(tr, cmd_wz, '-o', ms=3, color=C['red'], label='策略 cmd_wz')
    ax.plot(tr, odom_wz, '-', color=C['blue'], lw=1.4, label='实际 wz（odom）')
    ax.axhline(0, color=C['gray'], lw=0.7)
    ax.set_xlabel('段内时间 (s)')
    ax.set_ylabel('角速度 (rad/s)')
    ax2 = ax.twinx()
    ax2.plot(tr, speed, '--', color=C['green'], lw=1.2, label='实际线速度')
    ax2.set_ylabel('线速度 (m/s)', color=C['green'])
    ax2.tick_params(axis='y', colors=C['green'])
    ax.set_title('偏航指令反复过零/饱和（mean |wz| 0.68 rad/s）')
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc='upper right', fontsize=8.5)
    ax.grid(alpha=0.35)

    fig.suptitle('E1 段0（3 m 单点）细节：S/绕行来自策略闭环，而不是定位抖动',
                 fontsize=15, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return save(fig, '02_seg0_s_shape.png')


def fig_localization(data, metrics):
    steps = [s for s in data['steps'] if s.get('state') == 'running']
    seg = A.assign_segments(steps, data['goals'])[0]
    t0, t1 = float(seg['steps'][0]['host_t']), float(seg['steps'][-1]['host_t'])
    ow = A.odom_series(data['odom_world'])
    # 任务前静止段：定位噪声地板
    pre = ow['t'] < t0
    tp, yp, xp, yp_pos = ow['t'][pre], np.unwrap(np.radians(ow['yaw_deg'][pre])), ow['x'][pre], ow['y'][pre]
    speedp = np.hypot(ow['tw_lin_x'][pre], ow['tw_lin_y'][pre])
    quiet = speedp < 0.02
    best_len, best_run = 0.0, None
    i = 0
    while i < len(quiet):
        if quiet[i]:
            j = i
            while j < len(quiet) and quiet[j]:
                j += 1
            if tp[j - 1] - tp[i] > best_len:
                best_len, best_run = tp[j - 1] - tp[i], (i, j)
            i = j
        else:
            i += 1
    if best_run is not None:
        i0, i1 = best_run
        st_t = tp[i0:i1]
        st_yaw = np.degrees(yp[i0:i1] - yp[i0])
        st_pos = 1000.0 * np.hypot(xp[i0:i1] - xp[i0], yp_pos[i0:i1] - yp_pos[i0])
        st_yaw_std = float(np.std(st_yaw))
        st_pos_std = float(np.std(st_pos))
    else:
        st_t = tp[:1]
        st_yaw = np.zeros(1)
        st_pos = np.zeros(1)
        st_yaw_std = st_pos_std = float('nan')

    # 段0 的 odom/IMU 角速度
    m = (ow['t'] >= t0) & (ow['t'] <= t1)
    t = ow['t'][m]
    yaw = np.unwrap(np.radians(ow['yaw_deg'][m]))
    rate = np.gradient(yaw, t)
    rate_s = A.moving_average_time(t, rate, 0.2)
    imu = data['imu']
    ti = A.col(imu, 'host_t')
    gz = A.col(imu, 'gz')
    mi = (ti >= t0) & (ti <= t1) & np.isfinite(gz)
    gz_s = A.moving_average_time(ti[mi], gz[mi], 0.2)
    t_i = ti[mi]
    corr = metrics['localization_jitter'].get('imu_odom_yawrate_corr', float('nan'))

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 7.8))
    ax = axes[0, 0]
    ax.plot(t - t0, np.degrees(rate_s), color=C['blue'], lw=1.6, label='odom 航向速率')
    ax.plot(t_i - t0, np.degrees(gz_s), color=C['orange'], lw=1.4, alpha=0.85, label='IMU gz')
    ax.set_xlabel('段内时间 (s)')
    ax.set_ylabel('角速度 (°/s)')
    ax.set_title(f'IMU 与 odom 一致：相关 {corr:.2f}')
    ax.legend(loc='upper right')
    ax.grid(alpha=0.35)

    ax = axes[0, 1]
    r_odom = np.interp(t_i, t, rate_s)
    a, b = np.polyfit(np.degrees(gz_s), np.degrees(r_odom), 1)
    ax.scatter(np.degrees(gz_s)[::3], np.degrees(r_odom)[::3], s=10,
               color=C['blue'], alpha=0.45, label='采样点')
    xs = np.linspace(np.degrees(gz_s).min(), np.degrees(gz_s).max(), 20)
    ax.plot(xs, a * xs + b, color=C['red'], lw=1.6, label=f'拟合：斜率 {a:.2f}')
    ax.set_xlabel('IMU gz (°/s)')
    ax.set_ylabel('odom 航向速率 (°/s)')
    ax.set_title('角速度散点高度相关：转动是机器人真实运动')
    ax.legend(loc='upper left', fontsize=8.5)
    ax.grid(alpha=0.35)

    ax = axes[1, 0]
    ax.plot(st_t - st_t[0], st_yaw, color=C['blue'], lw=1.6, label=f'航向（std {st_yaw_std:.3f}°）')
    ax.set_xlabel(f'任务前静止段 ({best_len:.1f} s)')
    ax.set_ylabel('航向变化 (°)', color=C['blue'])
    ax.tick_params(axis='y', colors=C['blue'])
    ax2 = ax.twinx()
    ax2.plot(st_t - st_t[0], st_pos, color=C['green'], lw=1.4, label=f'位置（std {st_pos_std:.1f} mm）')
    ax2.set_ylabel('位置变化 (mm)', color=C['green'])
    ax2.tick_params(axis='y', colors=C['green'])
    ax.set_title('定位噪声地板：静止时航向 0.02°、位置 2 mm')
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc='upper left', fontsize=8.5)
    ax.grid(alpha=0.35)

    ax = axes[1, 1]
    lat = 0.564
    segm = [s for s in metrics['segments'] if s.get('goal_index') == 0]
    if segm:
        lat = max(abs(segm[0].get('lateral_min_m', 0.0)),
                  abs(segm[0].get('lateral_max_m', 0.0)),
                  segm[0].get('lateral_range_m', 0.0))
    lat_yaw = 3.0 * math.tan(math.radians(st_yaw_std))
    labels = ['静止航向噪声\n在 3 m 处', '静止位置噪声', '实际横向最大偏差\n（段0）']
    vals = [max(lat_yaw, 1e-4), max(st_pos_std / 1000.0, 1e-4), max(lat, 1e-4)]
    colors = [C['gray'], C['gray'], C['red']]
    bars = ax.bar(labels, vals, color=colors, alpha=0.9)
    ax.set_yscale('log')
    ax.set_ylim(1e-4, 1.0)
    for b_, v in zip(bars, vals):
        txt = f'{v*1000:.1f} mm' if v < 0.1 else f'{v*100:.0f} cm'
        ax.text(b_.get_x() + b_.get_width() / 2, v * 1.35, txt, ha='center', fontsize=10)
    ax.set_ylabel('米（对数坐标）')
    ax.set_title(f'定位噪声毫米级，实际偏差 {lat*100:.0f} cm（约 {lat/max(lat_yaw,1e-6):.0f} 倍）')
    ax.grid(axis='y', alpha=0.35, which='both')

    fig.suptitle('定位不是主因：静止噪声毫米级，航向转动被 IMU 证实为真实运动', fontsize=15, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return save(fig, '03_localization_check.png')


def fig_depth_geometry(data):
    steps = [s for s in data['steps'] if s.get('state') == 'running']
    idx = {}
    for r in data['depth_index']:
        st = A.fnum(r.get('stamp'))
        if np.isfinite(st) and r.get('file'):
            idx[st] = r['file']
    stamps = np.array(sorted(idx))
    k = int(np.argmin(np.abs(stamps - A.fnum(steps[0].get('depth_stamp')))))
    real = np.load(os.path.join(data['session_dir'], idx[stamps[k]])).astype(np.float32)
    train_floor = A._synthetic_floor_depth(72.7025 / 3, 72.7025 / 3,
                                           94.4457 / 3, 62.5424 / 3, 20.0, 0.45)
    real_floor = A._synthetic_floor_depth(387.0457 * 64.0 / 640.0, 387.0457 * 40.0 / 480.0,
                                          317.9153 * 64.0 / 640.0, 244.0599 * 40.0 / 480.0,
                                          2.0, 0.57, max_depth=10.0)

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.0))
    def show(ax, img, title, vmax=8.0):
        masked = np.ma.masked_where(img <= 0, img)
        cmap = plt.cm.turbo.copy()
        cmap.set_bad('#e5e7eb')
        im = ax.imshow(masked, cmap=cmap, vmin=0, vmax=vmax, origin='upper', aspect='auto')
        ax.set_title(title, fontsize=11)
        ax.set_xlabel('列（左 → 右）')
        ax.set_ylabel('行（上 → 下）')
        ax.grid(False)
        return im

    im = show(axes[0, 0], real, '实机策略输入（40×64，第一帧）\n0=远/无效；左边界大量 0.15 m 近点')
    cb = fig.colorbar(im, ax=axes[0, 0], fraction=0.046, pad=0.03)
    cb.set_label('深度 (m)')
    # 标出左边界
    axes[0, 0].axvline(0.5, color=C['red'], lw=1.2, ls='--')
    axes[0, 0].annotate('左边界：85% 帧为近点', xy=(0.5, 20), xytext=(8, 32),
                        fontsize=9, color=C['red'],
                        arrowprops=dict(arrowstyle='->', color=C['red'], lw=0.9))

    im = show(axes[0, 1], train_floor, '训练几何合成地面：下俯 20°，FOV 106°×79°\n地面从中部延伸到下部，近处 0.4 m')
    fig.colorbar(im, ax=axes[0, 1], fraction=0.046, pad=0.03).set_label('深度 (m)')

    im = show(axes[1, 0], real_floor, '实机几何合成地面：俯仰约 2°，FOV 79°×64°\n地面只占下半部，形态与训练明显不同')
    fig.colorbar(im, ax=axes[1, 0], fraction=0.046, pad=0.03).set_label('深度 (m)')

    ax = axes[1, 1]
    ax.set_xlim(0, 6.0)
    ax.set_ylim(0, 1.2)
    ax.axhline(0, color=C['dark'], lw=1.5)
    ax.text(5.6, 0.04, '地面', ha='right', fontsize=9)
    cam = (0.6, 0.57)
    ax.scatter([cam[0]], [cam[1]], c=C['dark'], s=60, zorder=5)
    ax.text(cam[0] + 0.1, cam[1] + 0.05, '相机\n0.57 m', fontsize=9)
    for pitch, color, label in [(2.5, C['blue'], '实机 2.5°'), (20.0, C['orange'], '训练 20°')]:
        th = math.radians(pitch)
        x_end = cam[0] + cam[1] / math.tan(th)
        ax.plot([cam[0], min(x_end, 6.0)], [cam[1], cam[1] - math.tan(th) * (min(x_end, 6.0) - cam[0])],
                color=color, lw=2.0, label=label)
        if x_end <= 6.0:
            ax.scatter([x_end], [0], color=color, s=30, zorder=5)
    ax.set_xlabel('前方距离 (m)')
    ax.set_ylabel('高度 (m)')
    ax.set_title('相机俯仰示意：实机接近水平，训练明显下俯')
    ax.legend(loc='upper right')
    ax.grid(alpha=0.3)

    fig.suptitle('深度输入是分布外数据：相机俯仰 / FOV / 宽高比 / 无效像素填充都与训练不同',
                 fontsize=15, fontweight='bold')
    fig.text(0.5, 0.005,
             '实机 640×480→64×40 非等比缩放（水平多放大 1.2×）；训练 192×120→64×40 等比。'
             '实机无效/近距像素填 0.15 m，训练填 0（远）。',
             ha='center', fontsize=9.5, color=C['gray'])
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    return save(fig, '04_depth_geometry.png')


def fig_replay(metrics, replay):
    branches = replay.get('branches', {})
    keys = ['recorded_state', 'corrected_vel', 'smooth_target', 'depth_far']
    labels = ['复现\n(recorded)', '修正速度观测\n(corrected_vel)', '平滑目标方位\n(smooth_target)', '忽略深度障碍\n(depth_far)']
    wz = [branches.get(k, {}).get('mean_abs_wz', 0.0) for k in keys]
    zc = [branches.get(k, {}).get('wz_zero_crossings', 0) for k in keys]
    corr = branches.get('recorded_state', {}).get('reproduction_corr_wz')

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2))
    ax = axes[0]
    bars = ax.bar(labels, wz, color=[C['gray'], C['blue'], C['purple'], C['orange']], alpha=0.9)
    for b, v, z in zip(bars, wz, zc):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f'{v:.2f}\n过零 {z}', ha='center', fontsize=9)
    ax.set_ylabel('mean |cmd_wz| (rad/s)')
    ax.set_ylim(0, max(wz) * 1.3 + 0.02)
    ax.set_title(f'离线回放反事实：三种修正都消不掉摆动\n（复现相关 {corr:.2f}）' if corr else '离线回放反事实')
    ax.grid(axis='y', alpha=0.35)

    cl = (replay.get('closed_loop') or {}).get('cases', [])
    cases = [c for c in cl if c.get('case') in
             ('training_floor_1m', 'training_floor_2m', 'training_floor_3m', 'training_floor_5m',
              'real_floor_3m', 'recorded_first_frame_3m', 'all_far_3m')]
    short = {
        'training_floor_1m': '训练地面\n1 m', 'training_floor_2m': '训练地面\n2 m',
        'training_floor_3m': '训练地面\n3 m', 'training_floor_5m': '训练地面\n5 m',
        'real_floor_3m': '实机地面\n3 m', 'recorded_first_frame_3m': '真实首帧\n3 m',
        'all_far_3m': '全“远”\n3 m',
    }
    ax = axes[1]
    if cases:
        vals = [c.get('lateral_rms_m', 0.0) for c in cases]
        names = [short.get(c['case'], c['case']) for c in cases]
        colors = [C['orange'] if c['case'].startswith('training') else
                  (C['blue'] if c['case'].startswith('real') else
                   (C['green'] if c['case'].startswith('recorded') else C['red'])) for c in cases]
        bars = ax.bar(names, vals, color=colors, alpha=0.9)
        for b, c in zip(bars, cases):
            yaw = c.get('yaw_range_deg', 0)
            ax.text(b.get_x() + b.get_width() / 2, c.get('lateral_rms_m', 0) + 0.015,
                    f"{c.get('lateral_rms_m', 0):.2f}\n航向 {yaw:.0f}°", ha='center', fontsize=8)
        ax.set_ylabel('横向 RMS (m)')
        ax.set_title('策略单独闭环（完美机体系速度反馈）\n固定/合成深度下仍会画弯或打转')
        ax.grid(axis='y', alpha=0.35)
        ax.set_ylim(0, max(vals) * 1.35 + 0.03)
    else:
        ax.text(0.5, 0.5, '无闭环结果', ha='center', va='center')
        ax.axis('off')

    fig.suptitle('策略回放与单独闭环：输入修正不能消除 S 形', fontsize=15, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    return save(fig, '05_policy_replay.png')


def fig_e1_vs_e2(m1, m2, d1, d2):
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2))
    ax = axes[0]
    ids = list(range(5))
    def vals(metrics):
        out = []
        for i in ids:
            seg = [s for s in metrics['segments'] if s.get('goal_index') == i]
            out.append(seg[0].get('lateral_rms_m', 0.0) if seg else 0.0)
        return out
    v1, v2 = vals(m1), vals(m2)
    x = np.arange(5)
    w = 0.36
    b1 = ax.bar(x - w / 2, v1, w, color=C['blue'], label='E1（odom_twist_frame=world）')
    b2 = ax.bar(x + w / 2, v2, w, color=C['orange'], label='E2（odom_twist_frame=base）')
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.006,
                    f'{b.get_height():.2f}', ha='center', fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f'段{i}' for i in ids])
    ax.set_ylabel('横向 RMS (m)')
    ax.set_title('E1 vs E2：逐目标段横向偏差\n（E2 在 3 m 段更小、1.5 m 段更大，无一致趋势）')
    ax.legend(loc='upper right', fontsize=8.5)
    ax.grid(axis='y', alpha=0.35)
    ax.set_ylim(0, max(v1 + v2) * 1.3 + 0.02)

    ax = axes[1]
    def yaw_abs(d):
        vals = []
        for s in d['steps']:
            if s.get('state') == 'running':
                vals.append(abs(math.degrees(quat_yaw(s.get('quat_w')))))
        return np.array(vals)
    y1, y2 = yaw_abs(d1), yaw_abs(d2)
    bins = np.arange(0, 80, 3)
    ax.hist(y1, bins=bins, alpha=0.55, color=C['blue'], label=f'E1 航向分布（均值 {y1.mean():.1f}°，参考）')
    ax.hist(y2, bins=bins, alpha=0.55, color=C['orange'], label=f'E2 航向分布（均值 {y2.mean():.1f}°）')
    ax.axvline(y1.mean(), color=C['blue'], ls='--', lw=1.2)
    ax.axvline(y2.mean(), color=C['orange'], ls='--', lw=1.2)
    ax.set_xlabel('策略步时的 |航向| (°)（E2 的速度输入误差）')
    ax.set_ylabel('帧数')
    ax.set_title('E2 的速度输入误差 = |航向|\n本机平均只有 8–12°，所以差别不大')
    ax.legend(loc='upper right', fontsize=8.5)
    ax.grid(axis='y', alpha=0.35)
    fig.suptitle('E1 与 E2 的区别：不是“两个版本”，而是同一控制器换速度输入坐标系；本机 twist 实测是 world',
                 fontsize=13.5, fontweight='bold')
    fig.text(0.5, 0.005,
             'E2 把 world 系 twist 直接当机体系喂给策略，属于错误条件（非“修正后”基线）。'
             '单次运行的差异主要来自场景/时序波动，不能据此判断坐标系有因果影响。',
             ha='center', fontsize=9.5, color=C['gray'])
    fig.tight_layout(rect=[0, 0.04, 1, 0.92])
    return save(fig, '06_e1_vs_e2.png')


def fig_summary(m1):
    fig = plt.figure(figsize=(13.33, 7.5))
    fig.patch.set_facecolor('white')
    fig.text(0.05, 0.93, 'SRU 单点模式 S 形归因（E1，2026-12-10）',
             fontsize=22, fontweight='bold', color=C['dark'])
    fig.text(0.05, 0.885, '结论：不是定位漂移；S 形来自策略/感知输入侧，优先排查相机几何',
             fontsize=14, color=C['red'], fontweight='bold')
    bullets = [
        ('现象', '3 m 单点：横向 RMS 0.33 m、最大 0.56 m；航向摆幅 70°；mean |wz| 0.68 rad/s。'),
        ('定位', '任务前静止 2.4 s：航向 std 0.02°、位置 std 2 mm；IMU 与 odom 航向速率相关 0.99。'),
        ('量化', '静止定位噪声在 3 m 处约 1 mm，实际横向偏差 56 cm（相差约 500 倍）。'),
        ('坐标系', '位姿位移积分判定 odom twist 为 world 系；控制器 world 一致，E2 的 base 反而是错误条件。'),
        ('策略', '回放复现相关 0.92；修正速度/平滑目标/去深度只降 5–14%；完美速度反馈闭环仍画弯。'),
        ('感知', '实机相机俯仰约 2.5°（训练 20°）；有效 FOV 79°×64°（训练 106°×79°）；1.2× 水平拉伸。'),
        ('填充', '实机无效/近距像素填 0.15 m（训练填 0=远）；最左列 85% 帧为近点。'),
        ('下一步', '相机几何 A/B（物理 20° 或虚拟重投影）+ 宽高比/填充对齐；每条件 3–5 次重复。'),
    ]
    y = 0.80
    for key, text in bullets:
        fig.text(0.05, y, key, fontsize=12.5, fontweight='bold',
                 color=C['blue'] if key not in ('现象', '下一步') else C['red'])
        fig.text(0.13, y, text, fontsize=12, color=C['dark'])
        y -= 0.083
    # 右下角小图
    ax = fig.add_axes([0.68, 0.10, 0.27, 0.30])
    vals = [0.0011, 0.0021, 0.564]
    labels = ['静止航向噪声\n@3m', '静止位置噪声', '实际最大\n横向偏差']
    bars = ax.bar(labels, vals, color=[C['gray'], C['gray'], C['red']], alpha=0.9)
    ax.set_yscale('log')
    ax.set_ylim(1e-4, 1.0)
    for b, v in zip(bars, vals):
        txt = f'{v*1000:.1f} mm' if v < 0.1 else f'{v*100:.0f} cm'
        ax.text(b.get_x() + b.get_width() / 2, v * 1.4, txt, ha='center', fontsize=10)
    ax.set_title('静止定位噪声 vs 实际偏差（对数）', fontsize=11)
    ax.grid(axis='y', alpha=0.35, which='both')
    fig.text(0.05, 0.035,
             '数据：sru_diagnostics/run_20261210_172441_E1_baseline（66 个策略步、5 个顺序目标）。'
             '定位/IMU 均来自同一段记录。',
             fontsize=9, color=C['gray'])
    return save(fig, '00_summary.png')


def main():
    d1 = A.load_session(E1)
    d2 = A.load_session(E2)
    m1 = load_metrics(E1)
    m2 = load_metrics(E2)
    r1 = load_replay(E1)
    fig_overview(d1, m1)
    fig_seg0_detail(d1, m1)
    fig_localization(d1, m1)
    fig_depth_geometry(d1)
    fig_replay(m1, r1)
    fig_e1_vs_e2(m1, m2, d1, d2)
    fig_summary(m1)
    print('\n输出目录:', OUT)


if __name__ == '__main__':
    main()
