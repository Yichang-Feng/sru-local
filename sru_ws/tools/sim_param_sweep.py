#!/usr/bin/env python3
"""在记录的深度帧上做闭环参数扫描（理想执行器 / 带执行器滞后模型）。

用途：筛选控制器输出后处理参数（vy 缩放/限幅、wz 限幅/滤波/速率限制），
输出每个候选参数相对基线的横向 RMS/航向摆幅变化，用于决定实机 A/B 的候选值。

注意：
- 单点模式当前默认输出整形为 B6（vy_scale=0.2, wz_scale=0.3，2026-12-14 实机选定）；
  本脚本的 `baseline` 变体仍使用历史基线 0.6/1.0 以便对比。
- 这是离线开环深度 + 5 Hz 策略闭环，不包含真实底盘步态、打滑、障碍物动态。
- `--actuator avg` 使用由 E1/E2 指令-实际速度拟合的一阶滞后/增益/延迟模型：
    vx: gain 0.65, tau 0.2 s, delay 0.3 s
    vy: gain 0.40, tau 0.1 s, delay 0.2 s
    wz: gain 0.50, tau 0.1 s, delay 0.25 s
- 结论只能用于参数排序（sim 内方向一致性），绝对值不等同实机。

用法：
    PYTHONPATH=$HOME/.local/lib/sru-local-python /usr/bin/python3 \
      sru_ws/tools/sim_param_sweep.py \
      --session sru_diagnostics/run_20261210_172441_E1_baseline \
      --extra-session sru_diagnostics/run_20261210_172643_E2_twist_base \
      --frames 7 --actuator avg
"""

import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_sru_run as A

SCALE = np.array([1.5, 1.0, 1.0], dtype=np.float32)
ACTUATORS = {
    'ideal': None,
    'avg': [(0.65, 0.2, 0.30), (0.40, 0.1, 0.20), (0.50, 0.1, 0.25)],
    'e1': [(0.70, 0.1, 0.10), (0.50, 0.05, 0.10), (0.60, 0.05, 0.10)],
    'e2': [(0.60, 0.3, 0.50), (0.30, 0.1, 0.30), (0.40, 0.1, 0.40)],
}
VARIANTS = [
    ('baseline', {}),
    ('vy_scale_0.4', {'vy_scale': 0.4}),
    ('vy_scale_0.2', {'vy_scale': 0.2}),
    ('vy_scale_0.0', {'vy_scale': 0.0}),
    ('vy_clamp_0.10', {'vy_clamp': 0.10}),
    ('vy_clamp_0.05', {'vy_clamp': 0.05}),
    ('wz_scale_0.7', {'wz_scale': 0.7}),
    ('wz_scale_0.5', {'wz_scale': 0.5}),
    ('wz_clamp_0.5', {'wz_clamp': 0.5}),
    ('wz_clamp_0.3', {'wz_clamp': 0.3}),
    ('wz_alpha_0.2', {'wz_alpha': 0.2}),
    ('wz_rate_1.0', {'wz_rate': 1.0}),
    ('vy0.2+wz_scale0.7', {'vy_scale': 0.2, 'wz_scale': 0.7}),
    ('vy0.2+wz_scale0.5', {'vy_scale': 0.2, 'wz_scale': 0.5}),
    ('vy0.0+wz_scale0.7', {'vy_scale': 0.0, 'wz_scale': 0.7}),
    ('vy0.0+wz_scale0.5', {'vy_scale': 0.0, 'wz_scale': 0.5}),
    ('vy_clamp0.05+wz_scale0.5', {'vy_clamp': 0.05, 'wz_scale': 0.5}),
    ('vy0.2+wz_rate1.0', {'vy_scale': 0.2, 'wz_rate': 1.0}),
]


def collect_frames(session, n_frames):
    data = A.load_session(session)
    steps = [s for s in data['steps'] if s.get('state') == 'running']
    idx = {}
    for r in data['depth_index']:
        st = A.fnum(r.get('stamp'))
        if np.isfinite(st) and r.get('file'):
            idx[st] = r['file']
    if not steps or not idx:
        return [], data
    stamps = np.array(sorted(idx))
    picks = list(np.linspace(0, len(steps) - 1, min(n_frames, len(steps))).astype(int))
    frames = []
    seen = set()
    for i in picks:
        if i in seen:
            continue
        seen.add(i)
        k = int(np.argmin(np.abs(stamps - A.fnum(steps[i].get('depth_stamp')))))
        try:
            arr = np.load(os.path.join(data['session_dir'], idx[stamps[k]])).astype(np.float32)
            frames.append((f"{os.path.basename(session)}_{i}", arr))
        except Exception:
            pass
    return frames, data


class Sim:
    def __init__(self, replay):
        self.rp = replay
        self._emb_cache = {}

    def embedding(self, depth):
        key = id(depth)
        if key not in self._emb_cache:
            self._emb_cache[key] = self.rp.depth_embedding(depth)
        return self._emb_cache[key]

    def step(self, lin, ang, last, tgt, emb, h, c):
        vec = np.asarray(tgt, np.float32)
        dist = float(np.linalg.norm(vec)) + 1e-6
        unit = vec / dist
        tl = np.concatenate([unit, [math.log(dist + 1.0)]]).astype(np.float32)
        obs = np.concatenate([
            np.concatenate([lin, ang, np.array([0, 0, -1], np.float32), last, tl]).astype(np.float32)[None],
            emb[None],
        ], axis=1).astype(np.float32)
        raw, h2, c2 = self.rp.policy.run(None, {'obs': obs, 'h_in': h, 'c_in': c})
        return (np.tanh(raw) * SCALE).flatten(), raw.flatten(), h2, c2

    def run(self, depth, dist=3.0, vy_scale=0.6, vy_clamp=None, wz_scale=1.0,
            wz_clamp=None, wz_alpha=0.5, wz_rate=None, actuator=None, max_steps=100):
        emb = self.embedding(depth)
        p = np.array([0.0, 0.0])
        yaw = 0.0
        act = np.zeros(3)
        h = np.zeros((1, 1, 512), np.float32)
        c = np.zeros((1, 1, 512), np.float32)
        last = np.zeros(3, np.float32)
        prev = np.zeros(3)
        hist = []
        pts, yaws, wz_cmds, wz_acts = [], [], [], []
        dt = 0.2
        if actuator:
            gains = np.array([a[0] for a in actuator])
            taus = np.array([a[1] for a in actuator])
            delays = np.array([a[2] for a in actuator])
        else:
            gains = np.ones(3)
            taus = np.full(3, 1e-6)
            delays = np.zeros(3)
        for _ in range(max_steps):
            dx, dy = dist - p[0], -p[1]
            xb = math.cos(yaw) * dx + math.sin(yaw) * dy
            yb = -math.sin(yaw) * dx + math.cos(yaw) * dy
            lin = np.array([act[0], act[1], 0.0], np.float32)
            ang = np.array([0.0, 0.0, act[2]], np.float32)
            cmd, raw, h, c = self.step(lin, ang, last, np.array([xb, yb, 0.0], np.float32), emb, h, c)
            last = raw
            model = np.array([cmd[0], cmd[1] * vy_scale, cmd[2] * wz_scale])
            filt = np.array([0.9, 0.5, wz_alpha]) * model + (1 - np.array([0.9, 0.5, wz_alpha])) * prev
            lim = prev.copy()
            for i, acc in ((0, 1.0), (1, 0.6)):
                delta = filt[i] - prev[i]
                lim[i] = prev[i] + min(delta, acc * dt) if delta > 0 else filt[i]
            lim[2] = filt[2]
            if vy_clamp is not None:
                lim[1] = np.clip(lim[1], -vy_clamp, vy_clamp)
            if wz_rate is not None:
                lim[2] = prev[2] + np.clip(lim[2] - prev[2], -wz_rate * dt, wz_rate * dt)
            if wz_clamp is not None:
                lim[2] = np.clip(lim[2], -wz_clamp, wz_clamp)
            prev = lim
            hist.append(lim.copy())
            dcmd = np.zeros(3)
            for j in range(3):
                ds = delays[j] / dt
                k = int(math.floor(ds))
                f = ds - k
                v1 = hist[-1 - k][j] if len(hist) - 1 - k >= 0 else 0.0
                v2 = hist[-2 - k][j] if len(hist) - 2 - k >= 0 else v1
                dcmd[j] = (1 - f) * v1 + f * v2
            new_act = np.array([
                act[j] + (1 - math.exp(-dt / taus[j])) * (gains[j] * dcmd[j] - act[j])
                for j in range(3)
            ])
            vx = (act[0] + new_act[0]) / 2.0
            vy = (act[1] + new_act[1]) / 2.0
            wz = (act[2] + new_act[2]) / 2.0
            act = new_act
            yaw += wz * dt
            p[0] += (vx * math.cos(yaw) - vy * math.sin(yaw)) * dt
            p[1] += (vx * math.sin(yaw) + vy * math.cos(yaw)) * dt
            pts.append(p.copy())
            yaws.append(yaw)
            wz_cmds.append(lim[2])
            wz_acts.append(wz)
            if math.hypot(dist - p[0], p[1]) < 0.2:
                break
        tr = np.asarray(pts)
        lat = tr[:, 1]
        yaw_arr = np.asarray(yaws)
        wz_act_arr = np.asarray(wz_acts)
        sign = np.sign(np.where(np.abs(wz_act_arr) < 0.05, 0.0, wz_act_arr))
        sign = sign[sign != 0]
        wz_zc = int(np.count_nonzero(np.diff(sign) != 0)) if sign.size > 1 else 0
        acc = float(np.sqrt(np.mean((np.diff(wz_act_arr) / dt) ** 2))) if wz_act_arr.size > 1 else 0.0
        return {
            'lat_rms': float(np.sqrt(np.mean(lat ** 2))),
            'lat_range': float(lat.max() - lat.min()),
            'yaw_range_deg': float(np.degrees(yaw_arr.max() - yaw_arr.min())),
            'yaw_rate_rms_dps': float(np.degrees(np.sqrt(np.mean(wz_act_arr ** 2)))),
            'yaw_rate_peak_dps': float(np.degrees(np.max(np.abs(wz_act_arr)))),
            'wz_std_dps': float(np.degrees(np.std(wz_act_arr))),
            'wz_zero_crossings': wz_zc,
            'yaw_accel_rms_dps2': float(np.degrees(acc)),
            'duration_s': dt * len(tr),
            'final_dist': float(math.hypot(dist - tr[-1, 0], tr[-1, 1])),
            'mean_wz_cmd': float(np.mean(np.abs(wz_cmds))),
            'mean_wz_act': float(np.mean(np.abs(wz_acts))),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--session', required=True)
    parser.add_argument('--extra-session', action='append', default=[])
    parser.add_argument('--frames', type=int, default=6)
    parser.add_argument('--actuator', default='avg', choices=list(ACTUATORS.keys()))
    parser.add_argument('--target-dist', type=float, default=3.0)
    parser.add_argument('--out', default=None)
    args = parser.parse_args()

    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        raise SystemExit('需要 onnxruntime')
    vae, policy = A.resolve_models(A._ModelArgs())
    rp = A.Replay(vae, policy)
    sim = Sim(rp)

    frames = []
    for s in [args.session] + args.extra_session:
        fs, _ = collect_frames(s, args.frames)
        frames.extend(fs)
    # 加一个实机几何合成地面
    real_floor = A._synthetic_floor_depth(
        387.0457 * 64.0 / 640.0, 387.0457 * 40.0 / 480.0,
        317.9153 * 64.0 / 640.0, 244.0599 * 40.0 / 480.0, 2.0, 0.57)
    frames.append(('floor_real', real_floor))
    act = ACTUATORS[args.actuator]
    print(f'frames={len(frames)} actuator={args.actuator} target={args.target_dist}m')

    results = {v[0]: [] for v in VARIANTS}
    for name, dep in frames:
        for vn, kw in VARIANTS:
            kw2 = {}
            for k, v in kw.items():
                if k == 'vy_scale':
                    kw2['vy_scale'] = v
                elif k == 'vy_clamp':
                    kw2['vy_clamp'] = v
                elif k == 'wz_scale':
                    kw2['wz_scale'] = v
                elif k == 'wz_clamp':
                    kw2['wz_clamp'] = v
                elif k == 'wz_alpha':
                    kw2['wz_alpha'] = v
                elif k == 'wz_rate':
                    kw2['wz_rate'] = v
            results[vn].append(sim.run(dep, dist=args.target_dist, actuator=act, **kw2))
    cols = ['lat_rms', 'yaw_range_deg', 'yaw_rate_rms_dps', 'yaw_rate_peak_dps',
            'yaw_accel_rms_dps2', 'duration_s', 'final_dist']
    base = np.array([[r[c] for c in cols] for r in results['baseline']])
    lines = []
    lines.append(f'# 闭环参数扫描（actuator={args.actuator}, target={args.target_dist}m, frames={len(frames)}）\n')
    lines.append('| 参数 | 横向 RMS m | 相对基线 | 改善帧数 | 航向范围° | 相对基线 | wz RMS°/s | wz 峰值°/s | 角加速度°/s² | 时长 s | 终点误差 m |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for vn, _ in VARIANTS:
        arr = np.array([[r[c] for c in cols] for r in results[vn]])
        rel_lat = (arr[:, 0] - base[:, 0]) / np.maximum(base[:, 0], 1e-6) * 100
        rel_yaw = (arr[:, 1] - base[:, 1]) / np.maximum(base[:, 1], 1e-6) * 100
        improved = int(np.sum(rel_lat < -5))
        lines.append(f'| {vn} | {arr[:,0].mean():.3f} | {rel_lat.mean():+.1f}% | {improved}/{len(rel_lat)} | '
                     f'{arr[:,1].mean():.1f} | {rel_yaw.mean():+.1f}% | {arr[:,2].mean():.1f} | '
                     f'{arr[:,3].mean():.1f} | {arr[:,4].mean():.0f} | {arr[:,5].mean():.2f} | {arr[:,6].mean():.3f} |')
    lines.append('\n注：仅用于参数排序；实机存在底盘步态/打滑、动态深度与环境交互，绝对值不等同实机。')
    text = '\n'.join(lines)
    print(text)
    out = args.out or os.path.join(os.path.abspath(args.session), 'analysis', 'sim_param_sweep.md')
    out = os.path.abspath(out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w', encoding='utf-8') as f:
        f.write(text + '\n')
    print('\nwritten', out)


if __name__ == '__main__':
    main()
