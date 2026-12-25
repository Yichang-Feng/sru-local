# 局部规划模块及全局导航系统集成说明

> 适用对象：导航系统集成、局部规划器联调、任务调度接入和现场部署人员。
>
> 文档范围：Go2W 全栈导航系统。当前仓库直接提供 SRU 局部规划器、启动脚本和 ONNX 模型；全局规划器、任务管理、SCAN-Planner、Super-LIO 定位和底盘桥接由团队元仓库 `agile_nav_ws` 中的其他包提供。硬件参数与控制阈值均以仓库配置和启动脚本为依据，未经实机验收的内容明确标为 `[待确认: ...]`。


> **deploy 分支说明**：本分支只保留全局路径模式部署所需的 `rl_nav_controller` 包、ONNX 模型、配置与 `sru_ws/start_global_sru.sh` 一键启动入口；单点/VLN 脚本（`start_local_sru.sh` 等）、`sru_ws/tools/` 调试工具与调试数据仅在 `main` 分支维护。本文说明与 `main` 同步。

## 部署与编译

### 仓库与分支

- `main`：完整开发分支，包含单点/VLN 模式、调试工具（`sru_ws/tools`）和本文完整说明。
- `deploy`：交付 / WebUI 部署分支，只保留全局路径模式运行所需的 `rl_nav_controller` 包、ONNX 模型、配置与启动脚本；本文说明与 `main` 同步。

### 依赖

- Ubuntu 22.04 / Jetson Orin，ROS 2 Humble；
- Python：`numpy`、`scipy`、`opencv`（Python 3.10）；
- `onnxruntime`（Jetson 使用 GPU 版；可用 `SRU_PYTHON_DEPS` 指向隔离安装目录）；
- RealSense 驱动 `ros-humble-realsense2-camera`（升级到 >= 4.59 以支持固件 5.17，配置格式见 2.2）。

### 拉取与编译

直接克隆本仓库即可（不依赖其他仓库的清单工具）：

```bash
git clone -b deploy git@github.com:agile-nav/sru-local.git ~/sru-local
cd ~/sru-local

# 编译 rl_nav_controller（包源码在 go2w_nav_ros2_ws/src/rl_nav_controller）
colcon build --base-paths go2w_nav_ros2_ws/src \
  --packages-select rl_nav_controller --symlink-install
```

也可以跳过手动编译：直接运行下面的启动脚本，首次运行且 `install/` 中找不到
`rl_nav_controller` 时，`setup_sru.bash` 会自动执行同样的 `colcon build`。

### 一键启动

```bash
cd ~/sru-local
SRU_BUILD_WS=$HOME/sru-local ./sru_ws/start_global_sru.sh
```

脚本会 source `sru_ws/setup_sru.bash` 并加载 `SRU_BUILD_WS` 下的 `install/setup.bash`；
如果该工作空间里还没有 `rl_nav_controller` 的安装产物，会自动执行
`colcon build --packages-select rl_nav_controller --symlink-install`。
强制重编：`SRU_BUILD=1 SRU_BUILD_WS=$HOME/sru-local ./sru_ws/start_global_sru.sh`。
常用覆盖参数：`depth_topic:=...`、`report_failure:=true`、`backward_velocity_limit:=0.1`、`lateral_velocity_scale:=0.2`、`angular_velocity_scale:=0.3`、`lateral_velocity_limit:=0.0`、`angular_velocity_limit:=0.0`、`odom_twist_frame:=world`（仅在旧版 Super-LIO 发布 world 系 twist 时使用）、`vae_encoder:=vae_realsense_3.onnx`（深度编码器 A/B，默认 `vae_encoder.onnx`）。

深度编码器切换：`deployment_policies/` 下默认使用 `vae_encoder.onnx`（`vae_pretrain_new.pth` 导出）；deploy 分支同时附带上游 RealSense
fine-tune 权重导出的 `vae_realsense_3.onnx`，启动时加 `vae_encoder:=vae_realsense_3.onnx` 即切换（默认不启用）。该权重的 latent
空间与当前 `nav_policy.onnx` 不兼容（2026-12-25 离线对比报告：单步反事实 raw action MAE 1.51、闭环 cmd 差 0.24 m/s），仅供实机验证；
它按 RealSense 4 m 量程训练，如需匹配其输入域可同时加 `max_depth:=4.0`（默认仍为 10.0）。实机验证后回退：去掉 `vae_encoder` 参数或设回 `vae_encoder.onnx`。

### 默认参数（按默认编译部署即为当前实测最佳组合）

| 参数 | 默认值 |
|---|---|
| `adaptive_mode` | `curvature_only` |
| `lookahead_min` / `lookahead_max` | 0.4 m / 2.0 m |
| `switch_mode` | `corner_dist` |
| `corner_switch_thresh_deg` / `corner_switch_margin` | 25.0° / 0.25 m |
| `slew_rate_increase` / `slew_rate_decrease` | 0.8 / 2.5 m/s |
| `adaptive_window_dist` | 1.6 m |
| `turn_angle_low_deg` / `turn_angle_high_deg` | 20.0° / 50.0° |
| `stair_lookahead_dist` / `stair_up_lookahead_dist` | 0.40 m / 0.45 m |
| `lookahead_distance`（固定模式） | 2.0 m |
| `segment_arrive_threshold` | 0.45 m |
| `terminal_align_enter_dist` / `terminal_align_abort_dist` / `terminal_align_lever_arm` | 0.50 / 0.60 / 0.55 m |
| `terminal_heading_tol` | 0.26 rad |
| `min_depth` / `max_depth` | 0.15 m / 10.0 m |
| `vae_encoder` | `vae_encoder.onnx`（deploy 另附 `vae_realsense_3.onnx`，可用 `vae_encoder:=vae_realsense_3.onnx` 切换） |
| `odom_twist_frame` | `base`（Super-LIO twist 为 child/base 系，直接透传） |
| `door_speed_boost` | 0.0 |
| `report_failure` | `true` |
| `backward_velocity_limit` | 0.1 m/s |
| `lateral_velocity_scale` / `angular_velocity_scale` | 0.6 / 1.0（全局历史行为；B6 为 0.2 / 0.3） |
| `lateral_velocity_limit` / `angular_velocity_limit` | 0.0 / 0.0（关闭） |
| `use_fixed_hidden_state` / `fixed_hidden_state_path` | `true` / 空（自动加载模型同目录 `fixed_hidden_state.npz`） |
| `depth_topic` | `/camera/camera/depth/image_rect_raw`（自动兼容 `/camera/depth/image_rect_raw`） |

深度话题兼容：`rl_nav_controller`（单点）、`rl_nav_controller_adaptive`、`rl_nav_controller_stairs`（全局）
会同时订阅配置的主话题和另一种 RealSense 命名空间话题（`/camera/camera/depth/image_rect_raw` 与
`/camera/depth/image_rect_raw`）；主话题有数据时优先使用，主话题超过 1 s 无数据时自动切到备用话题。

## 1. 系统概述与运行模式

### 1.1 系统组成与实现边界

整套导航系统按职责可以划分为：

- 定位（Localization）：提供机器人在地图与世界坐标系中的位姿、TF 和定位健康状态。
- 建图（Mapping）：生成并维护先验点云地图，为定位和全局规划提供环境数据。
- 全局规划（Global Planner）：基于静态三维地形和任务目标生成全局路径。
- 局部规划器 A：SRU，基于深度图、里程计和全局路径前瞻点输出速度指令。
- 局部规划器 B：SCAN-Planner，基于 LiDAR 点云、里程计和全局路径生成并跟踪局部 B 样条轨迹。
- Task Manager / Bridge：拆分任务、下发目标、处理暂停/恢复/取消，并把 ROS 2 速度指令转发给 Unitree 运动接口。
- 前端（Frontend）：提交任务、展示当前目标、运行状态、诊断与执行结果。
- 硬件平台、传感器和计算单元：Go2W 本体、LiDAR-IMU、深度相机、机载计算机及通信/安全外设。

当前实现边界如下：

| 能力 | 当前状态 |
|---|---|
| SRU 局部规划器 | 已在本仓库实现 |
| SRU 全局路径结合启动 | 已实现，只启动局部控制器 |

### 1.2 SRU 在全栈中的角色

SRU 是“路径末端执行器”之一，不是全局规划器，也不负责定位、建图、任务排序或底盘电机控制。其主要职责是：

1. 接收全局规划器发布的 `/global_path`。
2. 将三维路径投影到二维弧长坐标，并按当前进度生成前瞻点（carrot point）。
3. 将前瞻点转换为机器人 base 坐标系下的目标向量和朝向。
4. 将深度图、机器人状态、目标向量输入 ONNX 策略。
5. 以 5 Hz 名义控制频率输出 `/cmd_vel`，并根据状态机、运动使能和传感器健康状态主动刹停。
6. 通过 `/local_planner/status` 上报 `idle / running / stopped / goal_reached / error / failed`。

SRU 的典型数据链为：

`/global_path` → 路径分段与进度更新 → 自适应前瞻点 → base 系目标 → 深度编码与策略推理 → `/cmd_vel`

### 1.3 当前运行模式：全局路径与前瞻点跟踪

当前全局导航模式采用以下闭环：

1. Task Manager 向 `/goal_3d` 下发当前任务点。
2. Global Planner 根据起点、目标和静态三维地形生成 `/global_path`。
3. SRU 用路径累计弧长更新机器人进度，取机器人前方一定距离处的路径点作为局部目标。
4. 转弯、狭窄通道或楼梯区域缩短前瞻距离，使机器人严格贴近路径。
5. 平地逐步恢复至最大 2.0 m 前瞻，以提高速度、预留障碍物响应空间并减少路径左右摆动。
6. SRU 到达该任务点后上报 `/local_planner/status`，Task Manager 完成该点并下发下一点。

当前关键默认值：

| 参数 | 当前值/行为 | 来源 |
|---|---:|---|
| 最大前瞻距离 `lookahead_max` | 2.0 m | `rl_nav_controller_adaptive.py`、`config/global.yaml` |
| 最小前瞻距离 `lookahead_min` | 0.4 m | `rl_nav_controller_adaptive.py` |
| 自适应输入 | 路径曲率（`curvature_only`，避免深度窄门分支误触发） | `adaptive_mode: curvature_only` |
| 转弯切换规则 | 到下一弯角的距离 `corner_dist` | `switch_mode: corner_dist` |
| 弯角判定阈值 | 25°，保留 0.25 m 余量 | `corner_switch_thresh_deg`、`corner_switch_margin` |
| 下行楼梯前瞻 | 0.40 m | `stair_lookahead_dist` |
| 上行楼梯前瞻 | 0.45 m | `stair_up_lookahead_dist` |
| 路径段到达半径 | 0.45 m | `segment_arrive_threshold` |
| 机器人停滞判定 | 4.0 s 内路径进度增量小于 0.1 m 且速度低于 0.1 m/s | `blocked_timeout` 及 `BlockedDetector` 默认值 |

楼梯模式根据路径的三维坡度开启：下行阈值为 `slope < -0.20` 且高度下降至少 0.15 m；上行阈值为 `slope >= 0.20` 且高度上升至少 0.15 m。退出楼梯门控前需在平地继续保持一定路径距离，以避免在台阶边缘反复切换。

### 1.4 演示视频挂载位

> `[视频占位: 整体系统总览——前端下发任务、全局路径、SRU 局部执行、底盘运动的连续演示]`

> `[视频占位: 全局路径 → 前瞻点序列 → SRU 点跟踪；重点展示平地 2 m 前瞻与转弯前瞻收缩]`

> `[视频占位: 上下楼梯门控、前瞻缩短、到点与终点转向对齐]`

> `[视频占位: SRU 单点启动与全局路径集成启动的操作对比]`

## 2. 硬件与计算平台说明

以下信息优先取自仓库配置、launch 和启动脚本。

### 2.1 硬件清单

| 层级 | 组件 |
|---|---|
| 机器人本体 | Unitree Go2W 轮足机器人 |
| 机载计算单元 | Jetson Orin DevKit |
| 深度相机 | Intel RealSense D435/D435i |
| 备用深度相机 | ZED 2i |
| 主感知传感器 | Livox MID-360 |
| 定位/里程计 | Super-LIO / MapLoc |
| 底盘通信 | Unitree DDS / sport API |
| 计算网络 | 机载以太网 |
| 电源 | Go2W 整机电池及传感器供电 |
| 安全急停 | 软件运动门与独立急停 |

### 2.2 深度感知配置

SRU 默认使用 RealSense D435i：

| 项目 | 配置 |
|---|---|
| 深度话题 | `/camera/camera/depth/image_rect_raw`（自动兼容 `/camera/depth/image_rect_raw`） |
| 分辨率与帧率 | 640×480 @ 15 Hz |
| 有效深度 | 0.15～10.0 m（`min_depth=0.15`，按实测最佳参数） |
| 相机外参 | `base_link -> camera_link`: 向下俯视约 20° |
| 当前预处理 | 启用空间、时间、空洞填充滤波；关闭深度对齐与点云发布 |

### 2.3 LiDAR、定位与坐标链

主链路使用 Livox MID-360 与内置 IMU：

- Livox 驱动输入：`/livox/lidar`、`/livox/imu`。
- Super-LIO 前端里程计：`/lio/robo/odom`，`frame_id` 为 `world`，child frame 为 `base`。
- MapLoc 地图定位里程计：`/loc/robo/odom`，`frame_id` 为 `map`，child frame 为 `base`。
- MapLoc 动态发布 `map -> world` TF，将前端连续里程计与先验地图定位结果组合起来。
- 先验地图：`/loc/map`；实时世界系点云：`/lio/cloud_world`。
- 定位健康状态：`/localization/status`；结构化定位状态：`/loc/status`。

Super-LIO 配置中的 LiDAR-IMU 外参为：

```text
translation = [-0.011, -0.02329, 0.04412] m
rotation    = identity
```

`base_lidar` 当前配置为 `[0, 0, 0, 0, 20.89, 0]`，其中 roll/pitch 会在开机静止时根据重力自动校正，yaw 使用配置值。

### 2.4 通信、供电与安全边界

- ROS 2 节点间通过 DDS 通信；Unitree 底层使用其 sport API/DDS 接口。
- `/cmd_vel` 是局部规划器与底盘桥之间唯一应被关注的速度接口。
- `unitree_bridge.cmd_vel_bridge` 的 `/cmd_vel` 看门狗默认 0.5 s：运动过程中超过该时间没有新指令即发送 StopMove。
- 软件运动门 `/motion_enabled=false` 会阻止速度转发；`/startNavi` 被 SRU 和部分旧桥接实现用作底盘导航门。
- 上述软件门不能替代独立硬件急停。硬件急停、断电制动、急停后的恢复步骤必须按实车安全规范执行。
- 强电与弱电分路、LiDAR/相机供电纹波、掉电顺序及 USB/Ethernet 抗振固定均需现场验证。

## 3. SRU 单点启动与全局路径启动

### 3.1 两种启动方式对比

| 项目 | 单点启动 | 全局路径启动 |
|---|---|---|
| launch 文件 | `sru_local.launch.py` | `sru_global.launch.py` |
| 启动脚本 | `start_local_sru.sh` | `start_global_sru.sh` |
| 节点入口 | `rl_nav_controller` | `rl_nav_controller_stairs` |
| 主要目标输入 | `/goal_pose` | `/global_path` |
| 目标坐标系 | 默认按 base 相对坐标处理 | 路径所在的世界或地图坐标 |
| 任务控制 | 可通过 `/mission/control` 暂停、恢复 | `/global_path` 与 `/mission/control` 联合使用 |
| 到点判定 | 相对点默认 0.10 m（`goal_arrive_mode=external` 时不做本节点判定） | 路径段默认 0.45 m |
| 全局规划依赖 | 不依赖全局规划器 | 依赖全局规划器持续提供路径 |
| 楼梯门控 | 不启用全局路径分段模式 | 默认启用上下楼梯门控 |
| 主要用途 | VLN 单点跟随、局部功能测试 | 全栈任务中的长距离路径跟踪 |

### 3.2 SRU 单点启动

`sru_local.launch.py` 只启动 `rl_nav_controller`，不启动底盘桥、定位、相机、静态 TF 或 RViz。定位、深度和底盘桥已在运行时，可直接使用该 launch：

```bash
source sru_ws/setup_sru.bash
ros2 launch rl_nav_controller sru_local.launch.py
```

若需要脚本同时拉起底盘桥、Livox/Super-LIO、深度相机、静态 TF 和 SRU，则使用：

```bash
./sru_ws/start_local_sru.sh
```

默认行为：

- `goal_frame_mode=base`，所有 `/goal_pose` 均按当前机器人 base 系下的相对点处理。
- 默认 `goal_arrive_mode=internal`：相对目标进入 0.10 m 半径后刹停并上报到达。
- 上层 VLN 自行判断到点时改为 `goal_arrive_mode=external`：本节点不再做位置到点判断，持续跟随最新发布的相对点，不自行刹停或上报 `goal_reached`；上层判定到点后直接对底盘发 `/motion_enabled=false` 停止。两种启动方式均支持：

  ```bash
  ros2 launch rl_nav_controller sru_local.launch.py goal_arrive_mode:=external
  ./sru_ws/start_local_sru.sh --external-arrive
  ```

- RealSense D435i 为默认相机，默认不启动 RViz。
- 相对点距离（或机器狗到已锁存目标的当前距离）小于 `near_goal_align_radius`（默认 0.15 m）时不再运行策略跟随，只做**原地朝向对齐**（线速度为 0，不位移）：目标方向优先取消息里的相对朝向，否则取“指向该点的方向”；超过 `near_goal_align_exit_radius`（默认 0.20 m）才恢复策略跟随。一次性下发的较远目标（例如 1 m）在接近到 0.15 m 内也会自动切换，不需要再发新点。对齐收敛后进入保持状态，**不再按偏航误差反复纠偏**，因此可以用摇杆手动转身；只有收到明显不同的目标朝向（超过 `near_goal_align_update_deadband`）才会重新触发对齐。`near_goal_align_*` 参数支持 `ros2 param set` 在线调整；在线只改进入半径时，退出半径会自动收紧到不超过“进入半径 + 0.10 m”（除非同一次设置里显式给了退出半径），避免缩小阈值后旧的对齐状态仍按旧退出半径保持。该行为对 base 相对点生效，建议与 `goal_arrive_mode=external` 搭配，`internal` 模式可设 `near_goal_align_enable:=false` 保持原来的 0.10 m 位置到点逻辑。
- 启动/加速时对策略输出的线速度做**软启动加速度限幅**（默认纵向 1.0 m/s²、横向 0.6 m/s²）：从原地转或停车状态恢复前进会平滑加速；减速、反向和刹停不经过限幅，仍然立即执行。参数 `soft_start_*` 支持 `ros2 param set` 在线调整。
- 新的相对目标会覆盖上一目标，并按收到该消息时的机器人位姿重新锁定世界目标。
- 单点模式的 S 形/蛇形归因与数据记录：`./sru_ws/start_local_sru.sh --record --debug-trace` 会同时记录两路里程计、IMU、原始目标、策略每步输入输出与深度图；离线用 `python3 sru_ws/tools/analyze_sru_run.py <会话目录>` 分析。参数 `odom_twist_frame`（`world|base`）用于兼容不同 Super-LIO 版本；**单点与全局模式现默认 `base`**：2026-12-21 实机录包运动学验证表明 `/lio/robo/odom` 的 twist 为 child/base 系（`R(yaw)·twist` 与位置导数相关 0.92–0.96），此前"world 系"的结论来自车头 yaw 基本为 0 的直行测试（两种解释不可区分）。若按 `world` 处理会多旋转一次 `R(yaw)⁻¹`，机器人转向 150°+ 时速度观测被时变旋转，策略会陷入持续饱和转向的原地绕圈极限环（全局模式 2026-12-21 两次录包 R182505/R182831 即此问题，修复后复测见 `rl_nav_controller_adaptive.py` 的 `odom_twist_frame`）；旧版 Super-LIO 若确实发布 world 系 twist，可显式传 `odom_twist_frame:=world` 回退。详见 `sru_ws/tools/README.md`。
- 策略输出整形参数（在线可调；**单点默认采用 B6**，全局模式同样支持并在 `sru_global.launch.py` / `config/global.yaml` 暴露，默认保持全局历史行为 `lateral_velocity_scale=0.6`、`angular_velocity_scale=1.0`、两个 limit 关闭；要对齐 B6 传 `lateral_velocity_scale:=0.2 angular_velocity_scale:=0.3`，也可以运行中用 `ros2 param set /rl_nav_controller <参数> <值>` 修改）：`lateral_velocity_scale`（默认 0.2，乘在策略 `vy` 上）、`lateral_velocity_limit`（默认 0 关闭，低通/软启动后对 `|vy|` 限幅 m/s）、`angular_velocity_scale`（默认 0.3，低通前等比缩放策略 `wz`）、`angular_velocity_limit`（默认 0 关闭，对 `|wz|` 限幅 rad/s）、`backward_velocity_limit`（默认 0.1，正值幅值 m/s，低通/软启动后将后退速度钳制为 `vx ≥ -0.1 m/s`，前向不限；0 关闭。深度相机看不到身后/身侧，后退是盲动，限速用于减轻狭窄空间盲退碰墙）。2026-12-14 实机 3 m 正前方 A/B（B6 相对历史默认 0.6/1.0）：横向 RMS 0.185→0.108 m（−42%）、机器人航向摆幅 38.8→22.8°（−41%）、实际 `wz` RMS 27.1→13.1°/s（−52%）、峰值 53.3→24.8°/s（−53%）、偏航角加速度 140→75°/s²（−46%），到达时间 3.50→3.79 s（+0.3 s）；绕障仍可完成但转向变慢。复现历史行为请显式传 `--lateral-velocity-scale 0.6 --angular-velocity-scale 1.0`。各轮 A/B 记录与 B3 备选见 `sru_ws/tools/TEST_PLAN_S_WAVE.md`。
- 任务间策略状态：收到新的全局任务（当前无活动路径，或新路径终点相对当前任务终点移动 > 0.5 m）时，节点会重置策略 LSTM hidden/cell 状态、`last_action` 与低通滤波状态（`prev_cmd`），避免上一条路线、人工挪车或长时间暂停留下的状态影响新任务；同一任务内的路径重规划（终点不变）保留策略状态。任务完成/取消时同样复位。默认新任务重置时 LSTM hidden/cell 不再置零，而是加载 `deployment_policies/fixed_hidden_state.npz` 中的固定初始隐状态（由 2026-12-22 16:26 录制离线回放中成功跟踪段末隐状态平均得到），以减轻零隐状态冷启动时的右偏；可通过 `use_fixed_hidden_state:=false`（或 `ros2 param`）回退为全零初始化，`fixed_hidden_state_path` 可指定自定义 npz（键 `h`、`c`，形状 `(1,1,512)`）。另外，B 急停（`/motion_enabled=False`）期间控制循环不调用策略，LSTM hidden/cell、`last_action`、`prev_cmd` 会冻结在按 B 前状态；A 恢复（包括 `/mission/control pause` 后按 A）时执行同样的策略状态复位：hidden 恢复固定初始隐状态（未加载固定态则全零）、`last_action`/`prev_cmd` 清零，避免恢复第一拍被旧的前进/避障历史推着撞墙。
- 手柄 B / `/motion_enabled=false` 是**底盘急停**：立即刹停，但导航状态保持 `running`（任务未中止）、路径/目标保留，且急停期间永不判 `failed`；只有 `/mission/control=pause` 才进入 `stopped`。手柄 A 清除急停并重新开始 4.0 s 停滞计时，此后 4.0s 无位移才上报一次 `failed`（单发，`msgs` 带失败原因），随后自动回落 `idle` 并清空当前任务；`/mission/control=resume` 恢复 `stopped`。

单点目标示例：

```bash
ros2 topic pub /goal_pose geometry_msgs/msg/PoseStamped \
  "{header: {frame_id: 'base_link'}, \
    pose: {position: {x: 1.2, y: 0.0, z: 0.0}, orientation: {w: 0.0}}}" \
  --rate 5
```

该命令表示从收到消息时的机器人位置出发，向前 1.2 m 生成目标。若持续发布同一相对点，目标会随机器人运动不断向前重新锁定。

### 3.3 全局路径启动

`sru_global.launch.py` 默认同时启动 SRU 控制器 `rl_nav_controller_stairs`、RealSense 深度相机节点（`realsense2_camera_node`，640×480@15 + 滤波配置）以及 `base_link -> camera_link` 静态 TF；不启动全局规划器、任务管理器、底盘桥或定位。相机/TF 可用 `enable_camera:=false`、`enable_camera_tf:=false` 关闭，相机参数文件可用 `camera_config:=<yaml>` 覆盖。默认相机先启动，SRU 控制器延迟 `camera_startup_delay`（默认 4.0 s；`enable_camera=false` 时不延迟）后拉起；节点启动后若 `startup_depth_timeout`（默认 5.0 s）内仍未收到任何深度帧，会直接上报 `error`（`msgs=["camera_lost"]`），无需等到全局路径下发才报错：

```bash
source sru_ws/setup_sru.bash
ros2 launch rl_nav_controller sru_global.launch.py
# 相机和 TF 已由本 launch 启动；如已单独启动相机可关闭
ros2 launch rl_nav_controller sru_global.launch.py enable_camera:=false
```

对应包装脚本为：

```bash
./sru_ws/start_global_sru.sh
```

该模式接收：

- `/global_path`：`nav_msgs/msg/Path`，全局路径。
- `/mission/control`：`std_msgs/msg/String`，`pause` 或 `resume`。
- `/lio/robo/odom`：世界系机器人里程计。
- `/camera/camera/depth/image_rect_raw`：深度图（默认；节点同时兼容 `/camera/depth/image_rect_raw`，自动切换）。

该模式输出：

- `/cmd_vel`：速度指令。
- `/local_planner/status`：局部规划状态。

全局模式下，路径进度按累计弧长更新，前瞻点沿路径生成：

- 平地逐渐增大至 2.0 m。
- 接近弯道或进入狭窄通道时缩短至最小 0.4 m。
- 下楼梯时前瞻为 0.40 m，上楼梯时为 0.45 m。
- 机器人到达当前路径终点后刹停并上报 `goal_reached`。
- 暂停时保留当前路径；恢复时按当前位置重新投影路径进度。

### 3.4 两种模式的共同行为

- 两种模式均使用同一套 ONNX 深度策略和 5 Hz 名义控制频率。
- 两种模式都支持 `backward_velocity_limit`（正值幅值 m/s，默认 0.1，即后退速度钳制在 `-0.1 m/s`，前向不限，0 关闭）：单点由 `sru_local.launch.py` / `start_local_sru.sh --backward-velocity-limit` 传入，全局由 `sru_global.launch.py` / `start_global_sru.sh backward_velocity_limit:=...` 传入，节点内默认值一致。深度相机看不到身后与身侧，后退是盲动，限速用于减轻狭窄空间盲退碰墙。
- 两种模式均通过 `/local_planner/status` 发布 `idle/running/stopped/goal_reached/error/failed`。
- 两种模式均支持 `/motion_enabled`、手柄 A/B 和 `/mission/control` 控制。
- 相机断流超过 2.0 s 时主动刹停并进入 `error`；`error` 为锁存终态，需重启节点才能清除（与 SCAN-Planner 一致，相机恢复不会自动退回 `running`）。
- 收到新路径或新单点目标都会清空旧的路径跟踪状态，并重新初始化目标。
- `auto_unlock_bridge=true` 时，收到第一条里程计后只置 `/startNavi=true`；`/motion_enabled` 不自动打开，需手柄 START/A 放行。退出时二者恢复 `false`。

## 4. 接口协议与联调规范

### 4.1 关键话题

#### 4.1.1 任务与全局规划

| 话题 | 类型 | 发布者 → 订阅者 | 默认 QoS/节奏 | 说明 |
|---|---|---|---|---|
| `/mission/command` | `std_msgs/msg/String` | Frontend → Task Manager | reliable, volatile, depth 10；事件驱动 | JSON 命令，`command` 只接受 `start/pause/resume/stop` |
| `/mission/status` | `std_msgs/msg/String` | Task Manager → Frontend | reliable, volatile, depth 10；状态变化即发，普通状态 2 Hz，idle 1 Hz | 完整 JSON 快照 |
| `/mission/control` | `std_msgs/msg/String` | Task Manager → Local Planner | reliable, volatile, depth 10；事件驱动 | 统一使用纯字符串 `pause` 或 `resume` |
| `/goal_3d` | `geometry_msgs/msg/PoseStamped` | Task Manager → Global Planner、SRU 也兼容订阅 | reliable, volatile, depth 10 | 当前 step 的地图系目标；朝向写入四元数 |
| `/global_path` | `nav_msgs/msg/Path` | Global Planner → Task Manager、Local Planner | reliable, transient-local, KeepLast(1)；事件驱动 | 路径坐标系由 `header.frame_id` 给出，当前默认 `map` |
| `/global_planner/status` | `std_msgs/msg/String` | Global Planner → Task Manager | reliable, transient-local, KeepLast(1)；仅事件，无心跳 | JSON：`ready/planning/path_found/goal_reached/failed/error` |
| `/initialpose` | `geometry_msgs/msg/PoseWithCovarianceStamped` | RViz/Frontend → Localization、Global Planner | 测试或重定位事件 | 初始位姿必须与当前地图版本一致 |

Task Manager 必须等待至少两条连续的定位 `succeed`，并在任务执行中持续收到定位成功心跳；缺定位、`/estop=true`、`map -> base` TF 超时或地图加载硬错误均会中止任务。

#### 4.1.2 定位、感知与局部规划

| 话题 | 类型 | 发布者 → 订阅者 | 默认 QoS/节奏 | 说明 |
|---|---|---|---|---|
| `/livox/lidar` | Livox 点云消息 | Livox 驱动 → Super-LIO | 配置 10 Hz | MID-360 原始点云 |
| `/livox/imu` | `sensor_msgs/msg/Imu` | Livox 驱动 → Super-LIO | 以驱动实际配置为准，`[待确认: 实机频率]` | IMU 输入 |
| `/lio/robo/odom` | `nav_msgs/msg/Odometry` | Super-LIO → SRU、Task Manager 路径距离链路 | 以扫描/前端输出为准，`[待确认: ros2 topic hz]` | `world` 系 base 里程计 |
| `/loc/robo/odom` | `nav_msgs/msg/Odometry` | MapLoc → Task Manager、Global Planner、SRU 地图系查询 | 前端扫描/IMU 频率；`[待确认: 实机频率]` | `map` 系 base 位姿 |
| `/localization/status` | `std_msgs/msg/String` | MapLoc → Task Manager | reliable, transient-local, KeepLast(1)；变化即发，成功约 1 Hz | JSON：`ready/succeed/error/initialized_failed/failed` |
| `/loc/status` | `super_lio/msg/LocStatus` | MapLoc → 调试/诊断 | 结构化状态 | 包含有效位、匹配质量、修正量等 |
| `/loc/map` | `sensor_msgs/msg/PointCloud2` | MapLoc → RViz/诊断 | transient-local | 先验地图 |
| `/camera/camera/depth/image_rect_raw`（兼容 `/camera/depth/image_rect_raw`） | `sensor_msgs/msg/Image` | RealSense → SRU | 640×480 @ 15 Hz；默认可靠订阅 depth 10 | SRU 主感知输入，双话题自动兼容 |
| `/zed/zed_node/depth/depth_registered` | `sensor_msgs/msg/Image` | ZED → SRU | 15 Hz | 备用深度输入 |

#### 4.1.3 局部执行与底盘

| 话题 | 类型 | 发布者 → 订阅者 | 默认 QoS/节奏 | 说明 |
|---|---|---|---|---|
| `/local_planner/status` | `std_msgs/msg/String` | Local Planner → Task Manager | reliable, transient-local, KeepLast(1)；状态变化即发，1 Hz 心跳 | `msgs` 必须是字符串数组 |
| `/cmd_vel` | `geometry_msgs/msg/Twist` | SRU → Bridge | 5 Hz | 同时只允许一个局部规划器发布 |
| `/motion_enabled` | `std_msgs/msg/Bool` | Bridge/遥控器/控制器 → SRU、Bridge | reliable, volatile, depth 1/10 | `false` 立即停车但状态保持 `running`（底盘急停）；`true` 解除急停并重新开始 4.0s 停滞计时 |
| `/startNavi` | `std_msgs/msg/Bool` | SRU → 底盘门控桥 | SRU 启动/退出时发布 | 正式消费者与互锁逻辑 `[待确认]` |
| `/rsl_joy` | `sensor_msgs/msg/Joy` | 手柄桥 → SRU | 事件流 | SRU 使用 A 解除急停/恢复、B 底盘急停（状态保持 `running`） |
| `/wirelesscontroller` | `unitree_go/msg/WirelessController` | Unitree DDS → Bridge | Unitree 实际频率 | START 使能、B 停车 |
| `/api/sport/request` | `unitree_api/msg/Request` | Bridge → Unitree | 由 `/cmd_vel` 驱动 | Move API `1008`；StopMove API `1003` |
| `/estop` | `std_msgs/msg/Bool` | 安全监控/Frontend → Task Manager | reliable, volatile, depth 10 | `true` 时拒绝新任务；不直接等价于物理急停 |

SRU 还会发布 `/walle_nav/robot_base_vel` 和 `/goal_pose` 回显；这些是调试/兼容接口，不能作为任务终止或实际底盘速度的唯一依据。

### 4.2 局部规划器状态协议

Task Manager 当前接受以下最小 JSON schema：

```json
{"state": "running", "msgs": []}
```

允许的局部状态：

- `idle`
- `running`
- `stopped`
- `goal_reached`
- `error`
- `failed`

状态语义：

| 状态 | Task Manager 行为 |
|---|---|
| `idle` | 更新诊断，不判定到达 |
| `running` | 确认局部执行开始；不解除人工暂停或待确认取消 |
| `goal_reached` | 完成当前目标，进入 dwell 或任务完成流程（SRU 随后立即回落 `idle`） |
| `stopped` | 确认 pause/stop；或作为外部暂停（仅存在活动任务时 `/mission/control=pause` 才报 `stopped`，无任务时保持 `idle`） |
| `failed` | 软故障单发事件：SRU 发一帧带失败原因 `msgs` 的 `failed` 后自动回落 `idle` 并清空当前任务（与 SCAN-Planner 一致，Task Manager 据此收尾） |
| `error` | 锁存终态：相机启动后收不到深度帧（`startup_depth_timeout`）或运行中断流（`camera_timeout`）触发，节点启动阶段即会上报，需重启节点才能清除，不会自动恢复 |

> **手柄 B 急停不产生 `stopped`**：B / `/motion_enabled=false` 期间 SRU 持续上报 `running`（任务仍在进行），Task Manager 不会收到暂停确认；停止任务请发送 `/mission/control=pause`。B 期间停滞窗口持续清零且 `failed` 转移被拒绝，按 A 后重新计时，4.0s 无位移才报一次 `failed` 并回落 `idle`。

### 4.3 坐标系与路径约定

| 坐标系 | 含义 | 当前约定 |
|---|---|---|
| `map` | 先验点云地图和全局任务坐标 | Global Planner、Task Manager、`/loc/robo/odom` 默认使用 |
| `world` | Super-LIO 前端连续里程计 | `/lio/robo/odom`、`/lio/cloud_world` 使用 |
| `base` | 机器人本体坐标系 | x 向前、y 向左、z 向上；Task Manager 默认 `robot_frame` |
| `base_link` | ROS 常用机器人本体帧 | SRU 单点模式可识别并作为相对目标坐标系 |

集成要求：

1. 必须存在连续的 `map -> world -> base` TF 链；MapLoc 动态发布 `map -> world`，其 timestamp 和定位健康状态必须参与安全判断。
2. `/global_path` 内各 pose 的 `frame_id` 需一致；Task Manager 会在目标 frame 与路径 frame 不同时通过 TF 转换后校验终点。
3. Global Planner 默认给路径所有点加 `path_z_offset=0.5 m`。Task Manager 使用相同的 `global_path_z_offset=0.5` 校验终点；两处必须同步修改。
4. SRU 相对目标使用 `base_link/base_footprint/base/body/imu` 等 base 帧；全局路径模式使用世界或地图绝对坐标。
5. 不得让多个驱动同时发布相同的 `world -> base` 或 `map -> world` TF。

### 4.4 频率、超时与安全保护

| 项目 | 当前值 | 行为 |
|---|---:|---|
| SRU 策略名义频率 | 5 Hz | 输出 `/cmd_vel` 并更新路径目标 |
| SRU 状态心跳 | 1 Hz | 状态变化即时发布 |
| SRU 相机超时 | 2.0 s | `running` 时断流则刹停并上报 `camera_lost` |
| SRU 停滞判定 | 4.0 s | 路径进度和底盘速度均无有效变化时视为停滞 |
| SRU 全局路径段到达 | 0.45 m | 到达后按需进入终点朝向对齐，再上报到达 |
| SRU 终点转身门槛 | 0.50 m 起转，0.60 m 放弃 | `terminal_align_enter_dist`、`terminal_align_abort_dist` |
| SRU 终止朝向容差 | 0.26 rad（约 15°） | 连续两帧稳定后完成 |
| SRU 终止朝向超时 | 5.0 s | 超时后结束朝向对齐流程 |
| SRU VLN 目标流看门狗 | 默认关闭 | 设为正值后，无新 base 目标超过该时间即刹停 |
| SRU VLN 到点判定 | 默认 internal | `goal_arrive_mode=external` 时不做本节点到点判断，由上层通过 `/motion_enabled` 停止底盘 |
| SRU VLN 近距原地对齐 | ≤0.15 m 进入，>0.20 m 退出 | 相对点进入半径后只做朝向对齐、不平移；容差 0.15 rad |
| SRU 软启动加速度限幅 | 纵向 1.0 m/s²，横向 0.6 m/s² | 仅限制加速；减速、反向、刹停立即执行 |
| Global Planner 搜索超时 | 3.0 s | 单请求超时；不是严格端到端硬实时上限 |
| Global Planner 状态 | 事件式 | 无心跳；订阅端不得依靠固定周期判断在线 |
| MapLoc 输入断流门槛 | 2.0 s | 停止发布 `succeed`，监控转为错误，禁止继续运动 |
| Task Manager 定位心跳有效期 | 3.0 s | 连续两条 `succeed` 才就绪；心跳超时立即安全中止活动任务 |
| Task Manager 任务状态频率 | 2 Hz；idle 1 Hz | 状态变化即时发布 |
| Unitree Bridge `/cmd_vel` 超时 | 0.5 s | 运动中的速度指令断流后发送 StopMove |

安全优先级从高到低建议保持为：

1. 物理急停与底盘失能。
2. `/motion_enabled=false` 或遥控器 B。
3. Task Manager `/estop=true`、定位失效、TF 失效。
4. 局部规划硬错误、感知断流、路径不可用。
5. 任务暂停、取消和正常到点。

任何低优先级事件都不得覆盖高优先级停车或人工暂停锁存。SRU 已实现 B/`/motion_enabled=false` 的**底盘急停**（状态保持 `running`、永不误报 `failed`）与 `/mission/control=pause` 的 `stopped` 暂停锁存，持续发布目标点不会把人工暂停或急停顶掉。

### 4.5 联调启动顺序

推荐的启动顺序：

1. 启动 Unitree 底层服务、DDS 环境和底盘桥。
2. 启动 Livox 驱动与 Super-LIO MapLoc。
3. 确认 `/livox/lidar`、`/livox/imu`、`/lio/robo/odom`、`/loc/robo/odom` 和 `map -> world -> base` TF。
4. 启动全局规划器，确认 `/global_planner/status` 至少到达 `ready`。
5. 启动深度相机并确认 15 Hz 深度流。
6. 启动 SRU。
7. 启动 Task Manager；设置 `robot_id` 与前端任务一致。当前默认值为 `a2`，Go2W 部署应显式覆盖并核对前端字段。
8. 等待 `/localization/status` 连续两条 `succeed` 后，由 Frontend 发送 `start`。

## 源码索引

当前仓库：

- `go2w_nav_ros2_ws/src/rl_nav_controller/launch/sru_local.launch.py`
- `go2w_nav_ros2_ws/src/rl_nav_controller/launch/sru_global.launch.py`
- `go2w_nav_ros2_ws/src/rl_nav_controller/config/local.yaml`
- `go2w_nav_ros2_ws/src/rl_nav_controller/config/global.yaml`
- `go2w_nav_ros2_ws/src/rl_nav_controller/rl_nav_controller/rl_nav_controller_adaptive.py`
- `go2w_nav_ros2_ws/src/rl_nav_controller/rl_nav_controller/rl_nav_controller_stairs.py`
- `go2w_nav_ros2_ws/src/rl_nav_controller/rl_nav_controller/adaptive_path_tracker.py`
- `go2w_nav_ros2_ws/src/rl_nav_controller/rl_nav_controller/stairs_depth_processor.py`
- `sru_ws/start_local_sru.sh`
- `sru_ws/start_global_sru.sh`
- `sru_ws/tools/sru_record.py`
- `sru_ws/tools/analyze_sru_run.py`
- `sru_ws/tools/README.md`
- `sru_ws/tools/TEST_PLAN_S_WAVE.md`
- `sru_ws/tools/sim_param_sweep.py`

元仓库参考：

- `~/agile_nav_ws/src/global_planner/`
- `~/agile_nav_ws/src/task_manager/`
- `~/agile_nav_ws/src/SCAN-Planner/`
- `~/agile_nav_ws/src/Super-LIO-Maploc/`
- `~/agile_nav_ws/src/unitree_bridge/`
