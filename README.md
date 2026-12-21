# SRU ROS 2 部署（rl_nav_controller）

本分支（`deploy`）只保留真机部署所需的 SRU 局部规划器代码、ONNX 策略模型、
全局路径模式配置与启动脚本。开发/调试工具（数据录制、离线分析、参数扫描、单点模式脚本等）
保留在 `main` 分支，不在本分支维护。

SRU 是导航链路中的局部执行器：订阅全局规划器发布的 `/global_path`，
经深度策略推理后以 5 Hz 输出 `/cmd_vel`，并通过 `/local_planner/status` 上报任务状态。
定位、全局规划、任务管理、底盘桥与深度相机由元仓库 `agile_nav_ws` 中的其他包提供。

## 目录结构

```
sru_ws/
├── start_global_sru.sh          # 一键启动入口（自动准备环境/首次自动编译）
├── setup_sru.bash               # 加载 ROS 2 / 工作空间并校验安装
├── realsense_nav_override.yaml  # RealSense D435i 导航深度配置
go2w_nav_ros2_ws/src/rl_nav_controller/
├── launch/sru_global.launch.py  # 全局路径模式（rl_nav_controller_stairs）
├── config/global.yaml
├── deployment_policies/*.onnx   # nav_policy.onnx + vae_encoder.onnx
└── rl_nav_controller/           # 控制器源码
```

## 构建

环境：Ubuntu 22.04 + ROS 2 Humble（Jetson Orin），`numpy` / `scipy` / `opencv`，
以及 `onnxruntime`（Jetson 上用 GPU 版；可用 `SRU_PYTHON_DEPS` 指定隔离目录）。

在元工作空间中（`~/agile_nav_ws/src/sru-local`）：

```bash
cd ~/agile_nav_ws
colcon build --packages-select rl_nav_controller --symlink-install
source install/setup.bash
```

也可以不手动编译：直接运行 `./sru_ws/start_global_sru.sh`，
`setup_sru.bash` 会在首次运行且安装产物缺失时自动执行上述 colcon 编译。

可选环境变量：

| 变量 | 说明 |
|---|---|
| `SRU_BUILD_WS` | 指定编译/加载的工作空间（独立 clone 时可用，例如 `SRU_BUILD_WS=$HOME/sru-local`） |
| `SRU_BUILD=1` | 强制重编 `rl_nav_controller` |
| `ROS_SETUP` | ROS 2 setup 路径，默认 `/opt/ros/humble/setup.bash` |
| `SRU_PYTHON_DEPS` | 额外 `PYTHONPATH` 目录（onnxruntime） |

## 一键启动

全局路径模式只启动 SRU 控制器节点本身，前置的定位、全局规划、相机、底盘桥由元仓库节点提供：

```bash
./sru_ws/start_global_sru.sh
```

常用参数覆盖（直接追加 `key:=value`，对应 `sru_global.launch.py` 的 launch 参数）：

```bash
# RealSense 话题为 /camera/camera/... 时
./sru_ws/start_global_sru.sh depth_topic:=/camera/camera/depth/image_rect_raw
# 调试查看将执行的命令
./sru_ws/start_global_sru.sh --dry-run
```

### 输入 / 输出

| 方向 | 话题 | 类型 | 说明 |
|---|---|---|---|
| 输入 | `/global_path` | `nav_msgs/msg/Path` | 全局路径（`header.frame_id` 默认 `map`） |
| 输入 | `/mission/control` | `std_msgs/msg/String` | `pause` / `resume` |
| 输入 | `/lio/robo/odom`、`/loc/robo/odom` | `nav_msgs/msg/Odometry` | Super-LIO / MapLoc 位姿 |
| 输入 | `/camera/depth/image_rect_raw` | `sensor_msgs/msg/Image` | RealSense 深度图（默认，可用 `depth_topic:=` 覆盖） |
| 输入 | `/motion_enabled` | `std_msgs/msg/Bool` | 手柄/急停运动门控 |
| 输出 | `/cmd_vel` | `geometry_msgs/msg/Twist` | 5 Hz 速度指令 |
| 输出 | `/local_planner/status` | `std_msgs/msg/String` | JSON 状态：`idle/running/stopped/goal_reached/error/failed` |

## 默认参数（实测最佳组合）

| 参数 | 默认值 | 说明 |
|---|---|---|
| `adaptive_mode` | `curvature_only` | 仅按路径曲率收缩前瞻，避免走廊侧墙误判窄门 |
| `lookahead_min` / `lookahead_max` | 0.4 / 2.0 m | 平地保持 2.0 m，转弯/窄处收缩至 0.4 m |
| `switch_mode` | `corner_dist` | 按到下一拐角的距离线性收缩 |
| `corner_switch_thresh_deg` / `corner_switch_margin` | 25° / 0.25 m | 拐角判定阈值与提前量 |
| `stair_lookahead_dist` / `stair_up_lookahead_dist` | 0.40 / 0.45 m | 下/上楼时坡度门控锁存的前瞻距离 |
| `min_depth` | 0.15 m | RealSense 深度下限 |
| `segment_arrive_threshold` | 0.45 m | 路径段到点判定 |
| `report_failure` | `true` | 停滞 4 s 上报 `failed` |
| `backward_velocity_limit` | 0.1 m/s | 后退限幅（`vx ≥ -0.1`，0 关闭） |

楼梯门控：`slope < -0.20` 且 `dz ≥ 0.15 m` 判下楼；`slope ≥ 0.20` 且 `dz ≥ 0.15 m` 判上楼。
手柄 A 解除急停/恢复，B 底盘急停（状态保持 `running`，不产生 `stopped`）。相机断流 2.0 s 进入 `error`。

## 深度相机配置

`realsense2_camera >= 4.59` 的参数文件为扁平键格式（`depth_module.depth_profile`、
`rgb_camera.color_profile` 等），配置见 `sru_ws/realsense_nav_override.yaml`
（640×480@15 + spatial/temporal/hole_filling 滤波 + emitter 配置）。
注意 `realsense-viewer` 与 ROS 相机节点不能同时占用相机。

## 源码索引

- `sru_ws/start_global_sru.sh`：全局模式启动入口
- `sru_ws/setup_sru.bash`：环境加载与自动编译
- `go2w_nav_ros2_ws/src/rl_nav_controller/launch/sru_global.launch.py`
- `go2w_nav_ros2_ws/src/rl_nav_controller/rl_nav_controller/rl_nav_controller_stairs.py`
- `go2w_nav_ros2_ws/src/rl_nav_controller/rl_nav_controller/adaptive_path_tracker.py`
- `go2w_nav_ros2_ws/src/rl_nav_controller/config/global.yaml`
