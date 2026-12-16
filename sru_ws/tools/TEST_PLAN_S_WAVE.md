# S 形/航向摆动抑制：实机 A/B 测试记录与步骤

> **最终结论（2026-12-14，已写入单点默认）**：采用 **B6**：
> `lateral_velocity_scale=0.2`、`angular_velocity_scale=0.3`（`lateral_velocity_limit=0`、`angular_velocity_limit=0`）。
>
> 实机 3 m 正前方结果（均值；B6 为 3 次，B3 为 6 次无障，B/B2/A 各 3 次）：
>
> | 配置 | 横向 RMS | 机器人航向摆幅 | 实际 wz RMS | 实际 wz 峰值 | 偏航角加速度 | 时长 |
> |---|---:|---:|---:|---:|---:|---:|
> | A 历史基线 (.6/1.0) | 0.185 m | 38.8° | 27.1°/s | 53.3°/s | 140°/s² | 3.50 s |
> | B (.2/.7) | 0.103 m | 24.1° | 17.6°/s | 34.2°/s | 106°/s² | 3.49 s |
> | B2 (.2/.5) | 0.114 m | 25.0° | 17.7°/s | 31.9°/s | 103°/s² | 3.61 s |
> | B3 (.0/.5) | 0.082 m | 20.2° | 14.7°/s | 30.3°/s | 91°/s² | 3.63 s |
> | **B6 (.2/.3，默认)** | 0.108 m | 22.8° | **13.1°/s** | **24.8°/s** | **75°/s²** | 3.79 s |
>
> B6 的角速度平滑最优，横向与 B 相当（不如 B3 直）；到达比 B 慢约 0.3 s。B3 绕障 7.08 s、B6 绕障 8.87 s 均成功（B6 转向更慢）。B2 无额外收益。
> 需要复现历史基线时显式传 `--lateral-velocity-scale 0.6 --angular-velocity-scale 1.0`。下面保留当时的实验步骤作为记录。

目标：验证输出整形参数能否同时降低**横向偏差（S 形）**与**航向摆动（相机画面抖动）**：

- **第一轮**：**B** `lateral_velocity_scale=0.2` + `angular_velocity_scale=0.7`；**C** `lateral_velocity_limit=0.05 m/s` + `angular_velocity_scale=0.5`；可选 **D** `lateral_velocity_scale=0.0` + `angular_velocity_scale=0.7`
- **第二轮**：**B2**（.2/.5）、**B3**（.0/.5）、**B6**（.2/.3）

仿真（15 个深度帧 × 3 套执行器模型）的预期方向：

| 参数 | 横向 RMS | 实际偏航角速度 RMS / 峰值 | 偏航角加速度 | 到达时间 |
|---|---:|---:|---:|---:|
| B `vy_scale 0.2 + wz_scale 0.7` | −36 ~ −42% | −25 ~ −31% / −29 ~ −34% | −36 ~ −43% | +0 ~ +0.5 s |
| C `vy_limit 0.05 + wz_scale 0.5` | −45 ~ −50% | −39 ~ −48% / −46 ~ −52% | −57 ~ −62% | +0 ~ +1.3 s |

> 仿真绝对值明显低于实机（实机 E1 段0：实际偏航角速度 RMS 31°/s、峰值 63.5°/s、角加速度 100°/s²、机器人航向摆幅 66°），**只看实机 A/B 的相对变化和多次重复的中位数**。

## 1. 本轮修改的文件

| 文件 | 说明 |
|---|---|
| `go2w_nav_ros2_ws/src/rl_nav_controller/rl_nav_controller/rl_nav_controller.py` | 新增 4 个 ROS 参数与 `model_cmd` 整形；trace 记录参数值 |
| `sru_ws/start_local_sru.sh` | 新增 `--lateral-velocity-scale / --lateral-velocity-limit / --angular-velocity-scale / --angular-velocity-limit` |
| `sru_ws/tools/analyze_sru_run.py` | 分段报告新增机器人航向摆幅、实际 `wz` RMS/峰值、偏航角加速度 |
| `sru_ws/tools/TEST_PLAN_S_WAVE.md` | 本文件 |
| `sru_ws/tools/sim_param_sweep.py` | 离线参数扫描脚本（可选，不需要在狗上运行） |

控制器参数语义（单点默认已改为 B6；括号内为历史默认）：

| 参数 | 当前默认 | 历史默认 | 作用 |
|---|---:|---:|---|
| `lateral_velocity_scale` | **0.2** | 0.6 | 乘在策略输出的 `vy` 上 |
| `lateral_velocity_limit` | 0.0（关闭） | 0.0 | 低通/软启动之后对 `|vy|` 限幅，m/s |
| `angular_velocity_scale` | **0.3** | 1.0 | 乘在策略输出的 `wz` 上（低通之前，等比缩放、不变形、不增加相位滞后） |
| `angular_velocity_limit` | 0.0（关闭） | 0.0 | 低通/软启动之后对 `|wz|` 限幅，rad/s（不推荐作为主手段） |

均支持 `ros2 param set` 在线调整，且不影响摇杆手动输入。

## 2. 传到机器狗

机器狗仓库路径是 `~/sru-local`。在本机执行（单引号保留 `~` 给机器人端展开）：

```bash
ROBOT=agile@192.168.31.186
REPO='~/sru-local'

rsync -av --mkpath go2w_nav_ros2_ws/src/rl_nav_controller/rl_nav_controller/rl_nav_controller.py \
  "$ROBOT:$REPO/go2w_nav_ros2_ws/src/rl_nav_controller/rl_nav_controller/"
rsync -av --mkpath sru_ws/start_local_sru.sh "$ROBOT:$REPO/sru_ws/"
rsync -av --mkpath sru_ws/tools/analyze_sru_run.py "$ROBOT:$REPO/sru_ws/tools/"
rsync -av --mkpath sru_ws/tools/sim_param_sweep.py "$ROBOT:$REPO/sru_ws/tools/"
rsync -av --mkpath sru_ws/tools/TEST_PLAN_S_WAVE.md "$ROBOT:$REPO/sru_ws/tools/"
```

不需要 `colcon build`：`start_local_sru.sh` 会优先直接运行源码。验证：

```bash
ssh agile@192.168.31.186 "grep -n 'lateral_velocity_scale\|angular_velocity_scale' \
  ~/sru-local/go2w_nav_ros2_ws/src/rl_nav_controller/rl_nav_controller/rl_nav_controller.py | head -4"
```

启动后终端应出现：

```text
Policy output shaping: vy_scale=0.20 vy_limit=0.00m/s | wz_scale=0.30 wz_limit=0.00rad/s (0 limit = disabled)
```

并且 `ros2 param list /navigation_policy_node` 能看到 4 个新参数。

## 3. 实机测试步骤

场地：平整空旷、前方至少 6 m 无障碍、同一起点与朝向。**每次 session 只发一个 3 m 单点**；每个条件 3~5 次，按 A-B-C-A-B-C 交错。

### 条件 A：历史基线（需显式传旧默认值；当前默认已是 B6）

```bash
./sru_ws/start_local_sru.sh --record --debug-trace --record-note A_baseline \
  --lateral-velocity-scale 0.6 --angular-velocity-scale 1.0
```

### 条件 B：温和组合

```bash
./sru_ws/start_local_sru.sh --record --debug-trace --record-note B_vy02_wz07 \
  --lateral-velocity-scale 0.2 --angular-velocity-scale 0.7
```

### 条件 C：更强组合

```bash
./sru_ws/start_local_sru.sh --record --debug-trace --record-note C_vyclamp005_wz05 \
  --lateral-velocity-limit 0.05 --angular-velocity-scale 0.5
```

### 可选 D：完全禁止侧移（仅空旷场地）

```bash
./sru_ws/start_local_sru.sh --record --debug-trace --record-note D_vy0_wz07 \
  --lateral-velocity-scale 0.0 --angular-velocity-scale 0.7
```

### 发点

等机器人就绪（`First odometry message received`，手柄 START/A 放行 `/motion_enabled` 后）：

```bash
ros2 topic pub --once /goal_pose geometry_msgs/msg/PoseStamped \
  "{header: {frame_id: 'base_link'}, \
    pose: {position: {x: 3.0, y: 0.0, z: 0.0}, orientation: {w: 1.0}}}"
```

等到策略到达（约 3–10 s，`/local_planner/status` 变成 `goal_reached`/`idle`；近距 0.15 m 内会转入原地朝向对齐），然后 Ctrl+C 结束本次记录。换下一个 session 重新启动脚本（参数在启动时确定，避免前后 session 混淆）。

也可以在运行中用参数实时试，不重启：

```bash
ros2 param set /navigation_policy_node lateral_velocity_scale 0.2
ros2 param set /navigation_policy_node angular_velocity_scale 0.7
ros2 param set /navigation_policy_node lateral_velocity_limit 0.05
ros2 param set /navigation_policy_node angular_velocity_limit 0.5
```

注意：**不要传 `--odom-twist-frame base`**。本机 odom twist 实测是 world 系，默认 `world` 才是正确的。

安全：先测 A 再测 B；B 若转向明显变慢/避不开障碍立即停（手柄 B 或 Ctrl+C）。D（`vy_scale=0`）仅在空旷场地验证，确认侧移避障能力是否受影响后再决定是否使用。

## 4. 数据拉回与分析

机器人上每次会生成 `sru_diagnostics/run_<时间>_<备注>/`（`--record` 默认目录）。全部拉回：

```bash
rsync -av agile@192.168.31.186:~/sru-local/sru_diagnostics/ ./sru_diagnostics/
```

对每个 session 分析（本机 onnxruntime 在隔离目录，回放用它）：

```bash
PYTHONPATH=$HOME/.local/lib/sru-local-python /usr/bin/python3 \
  sru_ws/tools/analyze_sru_run.py sru_diagnostics/run_xxx_B_vy02_wz07 --replay
```

报告 `analysis/REPORT.md` 第 1 节表格新增列：

- **机器人航向°**：整段 odom yaw 摆幅
- **wz RMS°/s / wz 峰值°/s**：实际偏航角速度，来自 odom twist（5 Hz 重采样）
- **角加速°/s²**：偏航角速度差分 RMS
- 原有：横向 RMS、横向范围、目标方位、mean |wz|、时长、终点误差

比较时看同一条件 3~5 次的**中位数**：
1. 横向 RMS 与最大横向偏差是否下降；
2. 机器人航向摆幅、wz RMS/峰值、角加速度是否下降；
3. 到达时间、终点误差是否可接受；
4. 检查 `policy_steps.jsonl` 中 `lateral_velocity_scale / angular_velocity_scale / lateral_velocity_limit / angular_velocity_limit` 是否与启动参数一致（确认设置生效）；
5. 用相机视频/画面对比主观抖动（仿真不覆盖 roll/pitch 步态抖动）。

### 参考基线（E1 段0，3 m）

| 指标 | 实测 |
|---|---:|
| 横向 RMS / 范围 | 0.33 m / 0.56 m |
| 机器人航向摆幅 | 66° |
| 实际 wz RMS / 峰值 | 31.0 / 63.5 °/s |
| 偏航角加速度 RMS | 100 °/s² |
| 到达时间 | 5.2 s |
| 终点误差 | 0.19 m |

最终于 2026-12-14 完成两轮实机 A/B 后，将单点默认设为 **B6**（`0.2 / 0.3`）；B/B2/B3 保留为历史对照/备选。相机几何对齐（俯仰 ~2.5° vs 训练 20°、FOV/宽高比/无效像素填充）仍是根因层面的优先项。

## 5. 排障

- 启动报 `Unknown parameter` 或没有 `Policy output shaping` 行：控制器文件没传成功/启动脚本加载了别的副本；看启动日志里的 `直接加载最新策略源码: <路径>`。
- `ros2 param set` 报失败：节点名不是 `/navigation_policy_node`（`ros2 node list` 确认）。
- 记录目录没有 `policy_steps.jsonl` 内容：`debug_policy_trace` 没生效；记录器日志 `/tmp/sru_record.log`。
- B/C 参数看起来没生效：检查 `policy_steps.jsonl` 里对应字段；必要时重启节点。
