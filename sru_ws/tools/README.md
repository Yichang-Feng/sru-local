# SRU 单点模式诊断：S 形绕行是策略还是定位？

这套工具用于回答一个问题：**单点模式下发的目标明明在正前方，机器人却走 S 形/蛇形过去，是策略本身的问题，还是定位（航向/位置）抖动的问题？**

**实机 A/B 测试步骤（相机航向摆动 / S 形抑制）见 [`TEST_PLAN_S_WAVE.md`](TEST_PLAN_S_WAVE.md)。**

它由三部分组成：

| 文件 | 作用 |
|---|---|
| `sru_record.py` | ROS 2 记录节点：同步记录两路里程计、IMU、原始目标、策略每步的精确输入输出、`/cmd_vel` 和策略输入深度图 |
| `analyze_sru_run.py` | 离线分析：轨迹 S 形量化、目标方位角/航向抖动分离、速度观测一致性、IMU 交叉校验、可选策略回放反事实 |
| 控制器参数 | `odom_twist_frame`（速度观测坐标系 A/B）、`debug_policy_trace`（每步策略输入输出） |

---

## 0. 结论摘要（2026-12 实机 A/B）

**单点 S 形/航向摆动不是定位漂移，主因在策略/感知输入侧；单点默认输出整形已采用 B6。**

- **定位**：任务前静止 2.4 s 航向 std 0.02°、位置 std 2.1 mm；IMU 与 odom 航向速率相关 0.99；3 m 处定位噪声约 1 mm，而实际最大横向偏差 56 cm（约 500 倍）。
- **odom twist 坐标系**：2026-12-10 的 E1/E2 用 1 s 位姿位移积分判定本机 odom twist 实际为 **world 系**（按 world 解释误差 3.2°，按 base 6.5°），控制器默认 `odom_twist_frame=world` 与之一致；E2（`base`）反而是错误条件。注意本地 Super-LIO 源码在 2026-11-16 之后按 ROS 标准发布 **base 系** twist——若更换/升级到该版本，需用本工具重新判定并切换 `odom_twist_frame`。
- **策略/感知**：策略回放复现相关 0.92~0.95；修正速度观测、平滑目标方位、去掉深度障碍都只能把 `mean |wz|` 降 5~14%，消不掉摆动；策略单独闭环（完美机体系速度反馈）也会画弯。实机相机俯仰约 2.5°（训练 20°）、有效 FOV 约 79°×64°（训练 106°×79°）、640×480→64×40 水平多放大 1.2×、无效像素填 0.15 m（训练填 0=远）。**相机几何对齐仍是根因层面的优先项。**
- **输出整形（已落为单点默认 B6）**：`lateral_velocity_scale=0.2`、`angular_velocity_scale=0.3`（限幅关闭）。2026-12-14 实机 3 m 正前方 A/B（B6 vs 历史默认 0.6/1.0）：横向 RMS 0.185→0.108 m（−42%）、机器人航向摆幅 38.8→22.8°（−41%）、实际 `wz` RMS 27.1→13.1°/s（−52%）、峰值 53.3→24.8°/s（−53%）、偏航角加速度 140→75°/s²（−46%），到达时间 3.50→3.79 s（+0.3 s）；绕障一次 8.87 s 仍成功（转向变慢）。
  - 备选 B3（`vy_scale=0.0, wz_scale=0.5`）：横向更直（0.082 m）、航向摆幅更低（20.2°）、绕障更快（7.08 s），但角速度平滑不如 B6（wz RMS 14.7°/s、峰值 30.3°/s、角加速度 91°/s²）。
  - B2（`vy_scale=0.2, wz_scale=0.5`）相对 B 无进一步收益。
  - 复现历史基线：`--lateral-velocity-scale 0.6 --angular-velocity-scale 1.0`。完整过程见 [`TEST_PLAN_S_WAVE.md`](TEST_PLAN_S_WAVE.md)。

> 现有 `door_diagnostics/` 里的会话都是 11 月的全局路径模式数据，早于当前单点模式，也没有记录策略每步输入，不能直接复现这次问题。所以需要下面的现场记录。

---

## 1. 快速开始

```bash
# 1) 加载环境（和平时启动 SRU 一样）
source sru_ws/setup_sru.bash

# 2) 在单点模式下带记录启动（默认已是 B6 输出整形；--debug-trace 发布每步策略输入/输出）
./sru_ws/start_local_sru.sh --record --debug-trace --record-note straight_3m

# 3) 等机器人就绪（看到 First odometry message received），确认平地空旷，
#    用一次性的 base 相对点（3~5 m 正前方）：
ros2 topic pub --once /goal_pose geometry_msgs/msg/PoseStamped \
  "{header: {frame_id: 'base_link'}, \
    pose: {position: {x: 3.0, y: 0.0, z: 0.0}, orientation: {w: 1.0}}}"

# 4) 观察机器人走到目标；结束后 Ctrl+C 关闭（记录器会一起退出）
# 5) 离线分析
python3 sru_ws/tools/analyze_sru_run.py sru_diagnostics/run_*_straight_3m
#    有 onnxruntime 的机器上再加：
python3 sru_ws/tools/analyze_sru_run.py sru_diagnostics/run_*_straight_3m --replay
```

输出在会话目录的 `analysis/` 下：`REPORT.md`、`metrics.json` 和若干 png。

也可以把记录器单独跑（例如只想测静止定位抖动）：

```bash
python3 sru_ws/tools/sru_record.py --note static_jitter --duration 60 --no-depth --no-cmd
```

记录器默认写 `./sru_diagnostics/run_<时间>_<备注>/`，可用 `--out` 改根目录。

---

## 2. 记录了什么

每个会话目录：

| 文件 | 内容 |
|---|---|
| `odom_world.csv` | `/lio/robo/odom`：位置、四元数、yaw、**原始 twist（base 系）** |
| `odom_map.csv` | `/loc/robo/odom`：地图定位位姿与 twist |
| `imu.csv` | IMU 角速度/加速度（独立校验 odom 姿态抖动） |
| `cmd.csv` | `/cmd_vel` |
| `target_marker.csv` | `/vis/goal_vector_marker`：策略看到的目标向量（base 系） |
| `goals.jsonl` | 每条 `/goal_pose` 原始消息（frame_id、相对点、时间戳） |
| `policy_steps.jsonl` | 控制器每个策略步的精确输入与输出（需 `debug_policy_trace=true`） |
| `status.csv` | `/local_planner/status`、`/motion_enabled` |
| `loc_status.jsonl` | `/localization/status` 与（若可用）/loc/status 结构化定位状态（修正量、匹配质量等） |
| `depth_index.csv` + `depth/*.npy` | 策略实际输入的 40x64 float32 深度图，按相机时间戳索引 |
| `depth_raw/*.png` | 可选原始深度（`--raw-depth-hz 2`） |
| `meta.json` / `summary.json` | 参数、仓库 commit、条数统计 |

`policy_steps.jsonl` 每行包含：

```text
wall, odom_stamp, depth_stamp, state,
pos_w, quat_w, pos_map, quat_map,
target_w, target_b, target_dist, target_yaw, goal_is_relative, goal_has_heading,
lin_vel, ang_vel, gravity, odom_twist_raw, odom_twist_frame,
last_action_in, raw_action, cmd_model, cmd_filtered, twist,
near_align_active, motion_enabled
```

其中 `lin_vel/ang_vel` 是**实际喂给策略**的值，`odom_twist_raw` 是 odom 里未经二次旋转的原始 twist，两者对比就是速度观测一致性的直接证据。

---

## 3. 实验设计（建议 3~5 次/组，交错 A/B）

> 说明：本节保留 2026-12-10 第一轮的实验设计与记录；当前单点默认已是 B6（`lateral_velocity_scale=0.2`、`angular_velocity_scale=0.3`）。复现下面的历史基线 E1 时请显式传 `--lateral-velocity-scale 0.6 --angular-velocity-scale 1.0`。

同一段空旷平地、同一朝向、每次从同一位置发 3~5 m 的单点目标。记录目录用 `--record-note` 区分。

### E0 静止定位抖动基线（2 分钟）

机器人静止、`/motion_enabled=false`，只记录 odom 与 IMU：

```bash
python3 sru_ws/tools/sru_record.py --note static_jitter --duration 120 --no-depth --no-cmd
```

看 `REPORT.md` 的"静止段"：航向 std、位置 std，以及 IMU 与 odom 航向速率的拟合残差。这是定位噪声地板。若静止时航向 std 已 > 1°，目标方位角在 3 m 处就有 ~5 cm 的横向噪声，后续任何 S 形都要先扣掉这部分。

### E1 基线：当前默认行为

```bash
./sru_ws/start_local_sru.sh --record --debug-trace --record-note E1_baseline
```

发点务必用 `--once`（一次性锁存），并且**一个 session 只跑一个点**（或到达后保持机器人不动再发下一个）。12-10 的 E1 在 65 s 内发了 5 个顺序点，前两个点之间还遥控把机器人挪回了起点，分析脚本会自动按目标分段，但跨段的整段轨迹没有物理意义。如果你的上层 VLN 是持续发点，另做一组 `E1b_stream` 对照：报告第 6 节会给出点流频率、消息时延和锁存目标逐条跳变；若 `E1b` 的 S 形明显更重，先修上层点流/时延，而不是策略。

### E2 A/B：修正速度观测坐标系（2026-12-10 数据显示本机不需要）

```bash
./sru_ws/start_local_sru.sh --record --debug-trace --odom-twist-frame base --record-note E2_twist_base
```

**注意**：12-10 的 E1 记录里，`odom_world.csv` 的 twist 用 1 s 位移积分判定为 **world 系**，与控制器 `odom_twist_frame=world` 的假设一致（按 world 解释误差 3.2°，按 base 解释 6.5°）。因此本机大概率没有“二次旋转”问题，E2 不是优先项；如果换了 Super-LIO 版本再复测。

### E2b 优先项：相机几何对齐（12-10 分析的第一嫌疑）

12-10 的 E1 记录里，从 40×64 深度图拟合地面得到实机相机**俯仰约 2.5°（接近水平）**、高度 0.57 m、有效 FOV 约 79°×64°（640×480→64×40 非等比缩放）；训练相机是**下俯 20°、FOV 106°×79°、192×120→64×40 等比缩放**。策略看到的地面/障碍几何与训练明显不同，这是当前最值得做的 A/B：

1. 若支架允许，把 RealSense 物理调到训练的下俯约 20°，复跑 E1；
2. 或做“虚拟相机重投影”（按训练内参/俯仰从点云重采样 64×40），不改硬件；
3. 同时把无效像素填充从 `min_depth` 改为与训练一致的 **0（远）**，或先裁掉图像边界无效列，再做 A/B。

报告第 5 节会自动给出俯仰/高度/FOV/宽高比，后续记录会带 `camera_info.json`，不再靠假设内参。

### E3 A/B：换定位源

```bash
./sru_ws/start_local_sru.sh --record --debug-trace --odom-topic /loc/robo/odom --record-note E3_loc_odom
```

控制器改用地图定位里程计做目标锁存和跟踪。注意这同时会改变 `map_frame_id` 和 twist 的噪声特性。若 E3 与 E1 表现相近、或报告里 `/lio` 与 `/loc` 的航向差很小，说明"定位源切换"本身不是变量，S 形更可能在策略/输入侧。

### E4 离线反事实（不占现场时间）

对 E1 的记录跑：

```bash
python3 sru_ws/tools/analyze_sru_run.py <E1_session> --replay
```

四个分支（同一批记录输入，只改一个因素）：

| 分支 | 改了什么 | 若显著降低 `|wz|` / 过零数，说明 |
|---|---|---|---|
| `recorded_state` | 不改，复现校验 | 相关高才说明输入拼装正确 |
| `corrected_vel` | 用 odom 原始 base twist 替换策略速度输入 | 速度坐标系是主因 |
| `smooth_target` | 用平滑航向重算目标方位 | 定位航向抖动是主因 |
| `depth_far` | 深度输入置为"全开阔" | 深度/障碍物诱发绕行是主因 |

注意回放是开环（用记录的状态/深度，不改物理），只能比较"同状态下改一个输入后指令摆动能量的变化"，不能替代闭环实机 A/B。另外回放的 LSTM 从零状态起步，`recorded_state` 分支的复现相关度用于校验输入拼装是否一致（看相关，不看绝对误差）。

---

## 4. 怎么看报告（决策表）

`REPORT.md` 的"归因提示"会自动给 HIGH/MED/INFO，但最终按这张表读：

| 观察 | 判断 |
|---|---|
| 报告第 5 节相机俯仰/ FOV /宽高比与训练（20°、106°×79°、等比）不一致，S 形随场景/朝向变化 | **深度几何分布外**：优先调相机俯仰/做虚拟相机重投影，并统一无效像素填充 |
| 目标流是持续重锁、锁存世界点每条消息跳变；改用 `--once` 一次性点后 S 形消失 | **上层点流/时延**造成的移动目标，不是策略或定位 |
| 报告判定 odom twist 实际为 `base` 系而控制器设 `world`（或反过来），改 `odom_twist_frame` 后轨迹明显变化 | **策略输入坐标系问题**（以报告位姿积分判定为准；本机 2026-12-10 实测为 world，控制器 world 正确） |
| 目标方位角高频抖动 ≈ odom 航向高频抖动，且 IMU 拟合残差大；E0 静止抖动也大 | **定位航向抖动**被策略放大；先改善定位或对目标方位低通 |
| 方位角很平滑（HF std < 1°），cmd_wz 仍频繁过零/饱和；`depth_far` 分支明显下降 | **策略/深度输入**自身的极限环或避障绕行 |
| 深度空洞 >40% 的帧与 S 形时间重合 | **感知诱发**（反光/低纹理），先处理深度或换填充策略 |
| 轨迹横向摆动周期与 cmd_wz 周期一致、但与方位角/航向噪声无关 | **策略闭环动力学**（5 Hz + 低通 + LSTM）的稳定裕度问题 |

如果报告里 `lateral_zero_crossings` 少、`swing_count` 少，但路径仍然"绕"过去，更多是目标点本身偏向一侧或全局目标与机器人起始朝向不共线，不是 S 形。

---

## 5. 参数与开关速查

| 开关 | 默认 | 说明 |
|---|---|---|
| `--record` | 关 | 启动脚本同时拉起记录器 |
| `--debug-trace` | 关 | 控制器发布 `/sru/debug/policy_step`；也可运行时 `ros2 param set /navigation_policy_node debug_policy_trace true` |
| `--odom-twist-frame` | `world` | `base` = 按 ROS 标准直用 odom child twist；`world` = 历史二次旋转 |
| `--odom-topic` | `/lio/robo/odom` | 切 `/loc/robo/odom` 做定位源 A/B |
| `--record-dir` / `--record-note` | `sru_diagnostics` / 空 | 会话目录与备注 |
| `--lateral-velocity-scale` | 0.2 | 策略输出 `vy` 缩放（单点默认 B6；历史 0.6） |
| `--lateral-velocity-limit` | 0.0 | 低通/软启动后 `|vy|` 限幅 m/s（0=关闭） |
| `--angular-velocity-scale` | 0.3 | 低通前策略输出 `wz` 缩放（单点默认 B6；历史 1.0） |
| `--angular-velocity-limit` | 0.0 | 低通/软启动后 `|wz|` 限幅 rad/s（0=关闭） |
| `--raw-depth-hz` | 0 | >0 时额外保存原始深度 PNG |
| `sru_record.py --duration` | 0 | 0 = 直到 Ctrl+C |
| `sru_record.py --no-depth` | - | 只记 odom/imu/cmd（E0 用） |
| `analyze_sru_run.py --replay` | 关 | 需要 onnxruntime 与模型文件 |

控制器动态参数（无需重启）：

```bash
ros2 param set /navigation_policy_node odom_twist_frame base
ros2 param set /navigation_policy_node debug_policy_trace true
ros2 param set /navigation_policy_node lateral_velocity_scale 0.2
ros2 param set /navigation_policy_node angular_velocity_scale 0.3
```

---

## 6. 限制

- 回放使用记录的深度帧按 `depth_stamp` 对齐；若记录时 `--no-depth` 或深度断流，回放会跳过对应步并给出提示。
- 分析脚本的"定位抖动"只能量化 `/lio` 与 `/loc` 的差异和 IMU 一致性，没有绝对真值；要得到绝对误差，需要在已知地图标记处做对比（E0 可加一段静态标记对照）。
- `start_local_sru.sh --record` 会把记录器日志写到 `/tmp/sru_record.log`；Ctrl+C 时所有后台进程一并清理。
