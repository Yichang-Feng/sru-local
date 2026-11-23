# SRU 局部导航：单点跟随 / 全局路径结合

> 适用对象：需要在 Go2W 上部署 SRU 局部导航的开发者，以及上层 VLN / 全局规划模块开发者。
> 仓库范围：`go2w_nav_ros2_ws/src/rl_nav_controller` 完整控制器 + `sru_ws/` 启动脚本 + 默认 ONNX 模型。**全局规划器本体不在本仓库**，由团队元仓库的其他模块提供；本仓库只通过标准 topic 与它协作。
> 平台：Unitree Go2W（Jetson Orin / Ubuntu 22.04 / ROS 2 Humble）；深度相机默认 RealSense D435i，可用 `depth_topic` 切到 ZED。
> 推送地址：`git@github.com:Yichang-Feng/sru-local.git`（个人）、`git@github.com:agile-nav/sru-local.git`（团队）。

---

## 0. 两种运行模式（同一个 `main` 分支）

| 模式 | launch / 脚本 | 入口 | 目标来源 | 说明 |
|:---|:---|:---|:---|:---|
| 单点跟随（VLN） | `sru_local.launch.py` / `start_local_sru.sh` | `rl_nav_controller` | `/goal_pose`，支持 `base_link` 相对点 | 不涉及全局规划；10 cm 到点；本README §1~§4 详述 |
| 全局路径结合 | `sru_global.launch.py` / `start_global_sru.sh` | `rl_nav_controller_stairs` | `/global_path` + `/mission/control` | 前瞻胡萝卜点、分段到点上报、上下楼梯门控、终点转向对齐 |

两种模式共享同一套安全核心：`/motion_enabled` 的 `VOLATILE` 订阅、B 键暂停锁存、`stopped` 只能由 A/`resume` 退出、暂停期间停滞检测冻结。差异只在入口、launch 参数和配置文件，因此**不需要拆成长久分支**；实验性功能用短期 `feature/*` 分支开发后合回 `main`。

```bash
# 单点跟随
./sru_ws/start_local_sru.sh

# 全局路径结合（全局规划器/定位/相机/底盘桥由其他模块启动）
./sru_ws/start_global_sru.sh
```

---

## 1. 一句话接口

| 项目 | 内容 |
|:---|:---|
| 话题 | `/goal_pose`（`geometry_msgs/msg/PoseStamped`，与 RViz 2D Goal Pose 相同） |
| 坐标系 | `header.frame_id: "base_link"`（或 `base` / `base_footprint` / `body` / `imu`） |
| 位置语义 | `pose.position` 为**相对当前机器人 base 的位移**，单位 m |
| 朝向语义 | `pose.orientation` 可选：相对当前车头朝向的偏航增量；全零/norm≈0 表示不约束朝向 |
| 发点节奏 | VLN 在未到点前持续周期发布（建议 2~5 Hz） |
| 到点/停止 | 机器人进入目标 **0.10 m** 半径内即刹停并进入 `IDLE` |
| 恢复 | VLN 再发布任意新点，SRU 自动回到 `RUNNING` 继续跟随 |
| 重复发点 | 不做去重；每条消息都按收到时的机器人位姿重新锁定世界目标，允许 VLN 在同一点附近微调 |

示例：

```bash
ros2 topic pub /goal_pose geometry_msgs/msg/PoseStamped \
"{header: {frame_id: 'base_link'}, pose: {position: {x: 1.2, y: 0.0, z: 0.0}, orientation: {w: 0.0}}}" --rate 5
```

> 上例每次消息都表示“收到消息这一刻，车头正前方 1.2 m”。每条点都会按当时位姿重新锁定世界目标；机器人进入目标 0.10 m 内即停。持续重复同一相对点会持续把目标保持在车前 1.2 m（相对语义）。

### 1.1 坐标系与话题速查

| 来源 | 话题 | `frame_id` | 说明 |
|:---|:---|:---|:---|
| RViz 2D Goal Pose | `/goal_pose` | `map` | `local_sru.rviz` / `rviz.rviz` 的 Fixed Frame 为 `map` |
| VLN（本功能） | `/goal_pose` | `base_link` 等 base 帧 | 位置相对当前机器人 base |
| Super-LIO 里程计 | `/lio/robo/odom` | `world`（child `base`） | `map -> world` 静态 TF 由定位/外部模块广播；SRU 的 launch 不负责（旧版一键脚本曾广播） |

因此 RViz 下点（`map`）与 SRU 的 `world` 里程计是一致的；VLN 下点则必须先经 base→world 变换（节点内部完成）。

---

## 2. 实现位置

改动直接集成在 SRU 控制器内部（未新增节点/话题）：

- `go2w_nav_ros2_ws/src/rl_nav_controller/rl_nav_controller/rl_nav_controller.py`
- `go2w_nav_ros2_ws/src/rl_nav_controller/rl_nav_controller/rl_nav_controller_adaptive.py`
  （`rl_nav_controller_stairs.py` 继承自 adaptive，自动生效）

关键函数：

| 函数 | 作用 |
|:---|:---|
| `target_position_callback()` | 按 `goal_frame_mode` 区分 base 相对点 / 世界绝对点 |
| `_is_base_frame_goal()` | 判断 `frame_id` 是否属于 base 帧 |
| `_handle_base_frame_goal()` | 用当前 odom 位姿把相对点转换到 world，设置目标与朝向 |
| `check_goal_stream_timeout()` | 可选的 10 Hz 看门狗（默认关闭）：无新点超时 → 刹停 → `STOPPED` |

---

## 3. 行为细节

### 3.1 相对点 → 世界点

每次收到 base 相对点时，用当前里程计位姿做一次刚体变换：

```
p_world = R(robot_yaw/pitch/roll) * p_base + p_robot
```

- 位姿来源：`/lio/robo/odom`（参数 `odom_topic`），与 SRU 策略输入使用同一份里程计。
- **一次性变换**：点收到后固定在世界系；VLN 下一次发点会覆盖为上一点的新世界位置。
- z 分量：`p_base.z = 0` 时结果约为机器人当前高度；需要抬升/俯仰目标时可给非零 z。
- 距离钳位：`base_goal_max_distance`（默认 5 m）防止异常大点把机器人带飞。

### 3.2 朝向

- `orientation` 有效（四元数范数 > 0.5）：解析为**相对车头的偏航增量**，
  `target_yaw_world = robot_yaw + relative_yaw`。
- `orientation` 全零：继承机器人当前朝向，即“只跟点、不额外转向”。

### 3.3 到点与停止（位置判定，10 cm）

对 base 相对点使用**位置到点判定**：

1. 收到点后立即按当前位姿转换到世界系并进入 `RUNNING`；
2. 机器人进入目标 **`base_goal_arrive_threshold`（默认 0.10 m）** 内：
   - 主动发布零速刹停；
   - 清空当前目标，状态 `GOAL_REACHED` → `IDLE`；
3. VLN 再发布新点（包括在同一点附近的微调）→ 自动回到 `RUNNING`，继续跟随。

**不做同点去重**：每一条 base 点都会按收到时的机器人位姿重新锁定世界目标。
因此如果持续发布**同一个相对点**（如恒定的“车头前方 1.2 m”），目标会随车前进，机器人会持续行走——这是相对坐标的语义决定的。需要到点停止时，VLN 应在到达后发布接近当前机器人位置的点或停止发布。

**可选的“无新点”看门狗**：`goal_stream_timeout` 默认 **0（关闭）**。如需上游长时间断流时兜底刹停，可设为 2~3 倍发点周期；超时后进入 `STOPPED`，新点到达自动恢复 `RUNNING`。

### 3.6 到点后原地朝向对齐（VLN 目标点）

当 `/goal_pose`（含 base 相对点）携带有效 orientation（四元数范数 > 0.5）时，SRU 在进入 10 cm 位置到点半径后**不再立即上报 `goal_reached`**，而是原地旋转，使机身朝向与 `target_yaw` 对齐（默认容差 15°，连续 2 帧稳定后上报）。orientation 全零/范数≈0 的点保持原有“只跟点”行为，到达后立即刹停上报。

相关 ROS 2 参数（`rl_nav_controller` 节点）：
- `enable_terminal_heading_align`（默认 true）
- `terminal_heading_tol`（默认 0.26 rad ≈ 15°）
- `terminal_heading_kp` / `terminal_heading_deadband` / `terminal_heading_min_vel` / `terminal_heading_max_vel`

### 3.4 手动暂停优先

为避免持续以 5 Hz 发点的 VLN 把人工急停“顶回去”，以下操作会锁存暂停状态：

- 遥控器 B 键（`/rsl_joy`）；
- `/motion_enabled = false`（宇树遥控 B / 桥接急停）；
- `/mission/control: "pause"`。

暂停期间 VLN 继续发点只会更新目标，机器人保持 `STOPPED` 不动；按遥控器 A、发布 `/motion_enabled = true` 或 `/mission/control: "resume"` 解除锁存，下一帧 VLN 点即恢复 `RUNNING`。

### 3.5 与全局路径 / RViz 共存

- 收到 `frame_id` 为 `world` / `map` / `odom`（或与 odom 帧一致）的点：按世界绝对点处理，退出 VLN 流模式；
- 收到 `/global_path` 路径：退出 VLN 流模式，走原有分段路径跟踪；
- 因此同一套 SRU 既可以接 VLN，也可以接 RViz / 全局规划，不需要重启。

---

## 4. 参数

| 参数 | 默认 | 说明 |
|:---|:---:|:---|
| `goal_frame_mode` | `auto` | `auto`：`frame_id` 属于 base 帧才按相对点处理；`base`：所有 `/goal_pose` 都按相对点；`world`：全部按绝对点（旧行为） |
| `base_frame_ids` | `base,base_link,base_footprint,body,imu` | `auto` 模式下识别为 base 帧的 ID 列表 |
| `base_goal_arrive_threshold` | `0.10` | VLN 相对点的位置到点半径（m） |
| `goal_stream_timeout` | `0.0` | 可选的无新点看门狗（s）；`0` = 关闭（默认，按位置到点） |
| `base_goal_max_distance` | `5.0` | 相对点最大距离（m），超出按方向等比钳位；`0` 关闭 |
| `odom_topic` | `/lio/robo/odom` | 相对点转换使用的里程计话题 |

默认 `goal_stream_timeout=0`（关闭），到点完全由 10 cm 位置判定。仅在上游可能异常断流时，才把它设为 VLN 发点周期的 2~3 倍作为兜底。

---

## 5. 拉取、编译与部署

### 5.1 仓库结构与文件位置

拉取后（元仓库 `<meta>/src/sru-local` 或独立 clone）所有文件保留在该位置，**无需同步到机载固定目录**（不再要求 `~/sru_ws`、`~/go2w_nav_ros2_ws`）：

| 仓库内路径 | 作用 |
|:---|:---|
| `go2w_nav_ros2_ws/src/rl_nav_controller/`（整包） | 控制器源码 + `deployment_policies/` 下随仓库提交的 ONNX 模型（`vae_encoder.onnx`、`nav_policy.onnx`） |
| `sru_ws/start_local_sru.sh`、`stop_local_sru.sh` | 单点跟随模式启动 / 停止脚本 |
| `sru_ws/start_global_sru.sh` | 全局路径结合模式启动脚本（只启动 SRU 控制器，其余组件由元仓库提供） |
| `sru_ws/realsense_nav_override.yaml` | 相机参数覆盖配置（供相机模块使用） |
| `sru_ws/setup_sru.bash` | 单条 `source` 配置 SRU 环境（自动编译/加载正确工作空间），供两种模式的 launch 使用 |

> 启动脚本会按自身位置推导仓库根目录（`<repo>/sru_ws/ → <repo>/`），自动找到控制器源码与本仓库编译出的 install 工作空间，**无需手动修改路径**。

> 模型说明：默认策略模型为 **`nav_policy.onnx`**（随仓库提交于 `deployment_policies/`），`colcon build` 时由 `setup.py` 拷入 install share，控制器启动时默认加载；`vae_encoder.onnx` 启动时无条件加载，缺失则节点起不来。

### 5.2 拉取代码

> 当前开发先推送到个人仓库 `git@github.com:Yichang-Feng/sru-local.git`；团队仓库 `git@github.com:agile-nav/sru-local.git` 可能滞后。元仓库 manifest 若使用团队地址，需同步后再切换。下文以个人仓库为例。

**方式 A：经团队元仓库（推荐）**。把元仓库目录（含 `agile_nav.repos`，如 `~/agile_nav_ws`）中的 `src/sru-local` 条目写成：

```yaml
  src/sru-local:
    type: git
    url: git@github.com:Yichang-Feng/sru-local.git
    version: main
```

然后拉取（首次用 import，之后 pull）：

```bash
cd ~/agile_nav_ws                # 元仓库目录，路径按实际调整
vcs import . < agile_nav.repos   # 首次全量拉取（已 import 过则跳过）
vcs pull src                     # 更新全部子仓库
```

拉取后本仓库位于 `<meta>/src/sru-local`。

**方式 B：独立 clone**（机载或开发机均可）：

```bash
git clone git@github.com:Yichang-Feng/sru-local.git
```

两种方式目录结构一致；`setup_sru.bash` 按脚本位置自动定位，无需手动改路径。

### 5.3 编译（无需同步）

日常启动只 `source sru_ws/setup_sru.bash` 加载环境，**不会检测或编译**；改完代码后显式重编一次：

```bash
SRU_BUILD=1 source sru_ws/setup_sru.bash   # 等价于在 build_ws 根目录执行下面的 colcon build
```

（仅在 install 产物完全缺失时，`setup_sru.bash` 会自动补建一次。）

`rl_nav_controller` 在本仓库内嵌套于 `go2w_nav_ros2_ws/src/`；也可手动编译：

```bash
WS=~/agile_nav_ws                 # 元仓库目录（含 agile_nav.repos；路径按实际调整）
cd $WS/src/sru-local/go2w_nav_ros2_ws    # 独立 clone 时：<clone 位置>/go2w_nav_ros2_ws
source /opt/ros/humble/setup.bash
colcon build --packages-select rl_nav_controller --symlink-install   # 模型随包装入 install share

# 元仓库里已有的其他包（unitree_bridge、Super-LIO-Maploc 等）在元仓库根目录编译，已编译过可跳过：
cd $WS && colcon build
```

> 元仓库布局下，`SRU_BUILD=1 source sru_ws/setup_sru.bash` 会在 `<meta>` 根目录执行同样的 `colcon build --packages-select rl_nav_controller --symlink-install`（colcon 能发现嵌套包），无需手动切到子工作空间。随后按“其他工作空间 → SRU 工作空间”的顺序 source，保证 `rl_nav_controller` 不被旧版本覆盖。

> 若车端是全新机器（尚无 `~/go2w_nav_ros2_ws`）：Super-LIO、`go2w_bridge` 与 livox 激光雷达驱动不在本仓库内（属于团队全局导航部署 / `sru-navigation` 仓库），需先在机载获得并编译，再执行上述第 3 步；另外 `realsense2_camera` 也不在本仓库内，需机载预装（`sudo apt install ros-humble-realsense2-camera`）。

## 6. 启动（机载端）

### 6.1 一键启动局部 SRU（默认即 VLN 模式）

```bash
cd ~/agile_nav_ws/src/sru-local/sru_ws   # 元仓库布局；独立 clone 时：<clone 位置>/sru_ws
./start_local_sru.sh          # 默认 = --vln：base 相对点 + 关 RViz + 10 cm 到点，RealSense D435i
```

> 脚本按自身位置推导仓库根目录（`<repo>/sru_ws/ → <repo>/`），自动找到 `<repo>/go2w_nav_ros2_ws/src/rl_nav_controller` 源码（最高优先）、本仓库 install 工作空间，以及元仓库顶层 install（`$WS/install/`，含 unitree_bridge / Super-LIO-Maploc 等），**无需手动改路径**。若把 `sru_ws/` 挪到其他位置，它会继续依次搜索 `$HOME/go2w_nav_ros2_ws/src/rl_nav_controller` 等常见位置；自定义路径时修改脚本内 `CANDIDATE_SCRIPTS`（源码查找）与顶部 source 块（工作空间加载）即可。

停止：启动终端 `Ctrl+C`（自动安全清理全部节点），或另开终端执行 `./stop_local_sru.sh`。

手动发一个测试点（表示“从当前位置向前走 1.5 m，进入 10 cm 内即停”）：

```bash
ros2 topic pub /goal_pose geometry_msgs/PoseStamped \
  "{header: {frame_id: 'world'}, pose: {position: {x: 1.5, y: 0.0, z: 0.0}, orientation: {w: 1.0}}}" --once
```

> VLN（base）模式下 `frame_id` 被忽略，任意值均可；VLN 判定到点后停止发点即可。

### 6.2 只启动 SRU 节点本身（sru_local.launch.py）

若定位 / 相机 / 底盘桥已在运行（例如由 VLN 上层或其他方式拉起），用该 launch 文件**只**启动 `rl_nav_controller` 策略节点。它**不**启动底盘桥（go2w_bridge / unitree_bridge）、Livox + Super-LIO 定位、RealSense 相机、静态 TF 与 RViz：

```bash
source <仓库>/sru_ws/setup_sru.bash                 # 唯一需要 source 的脚本
ros2 launch rl_nav_controller sru_local.launch.py  # 默认即 VLN 模式
ros2 launch rl_nav_controller sru_local.launch.py base_goal_arrive_threshold:=0.15 goal_stream_timeout:=1.5
```

`setup_sru.bash` 只负责 source ROS 2 与元仓库/依赖工作空间、加载 `rl_nav_controller` 的 install，**每次 source 都不做源码检测、不编译**（仅当 install 产物完全缺失时补建一次）。改完代码后执行 `SRU_BUILD=1 source <仓库>/sru_ws/setup_sru.bash` 重编这一个包，或按 §5.3 手动 `colcon build`；手动 `source <build_ws>/install/setup.bash` 再 launch 也等价。

> 前置条件：系统 Python（默认 `/usr/bin/python3`）需要 `onnxruntime`。若装在其他位置，用 `SRU_PYTHON_DEPS=/path/to/site-packages` 指定；`ROS_SETUP`、`SRU_BUILD_WS`、`SRU_PYTHON` 也可按需覆盖。策略输入（定位/深度/底盘桥）不由此 launch 启动，需另行运行。

> 需要自定义策略模型时，直接用 `ros2 run`（launch 文件不暴露 `--policy-path`）：
> `ros2 run rl_nav_controller rl_nav_controller --policy-path /path/to/model.onnx --ros-args -p goal_frame_mode:=base`

可调参数（默认即标准 VLN 部署值）：

| 参数 | 默认 | 说明 |
|:---|:---:|:---|
| `goal_frame_mode` | `base` | `base`=所有 `/goal_pose` 按相对 base 的点处理（VLN）；`auto`=按 frame_id 判别；`world`=全部按世界绝对点 |
| `goal_stream_timeout` | `0.0` | “无新点”看门狗（s），`0`=关闭，仅按位置到点 |
| `base_goal_arrive_threshold` | `0.10` | VLN 相对点的位置到点半径（m） |
| `depth_topic` | `/camera/camera/depth/image_rect_raw` | 深度图像话题（RealSense D435i） |
| `min_depth` / `max_depth` | `0.15` / `10.0` | 有效深度范围（m） |
| `odom_topic` | `/lio/robo/odom` | 里程计话题 |
| `cmd_vel_topic` | `/cmd_vel` | 速度指令输出话题 |
| `auto_unlock_bridge` | `true` | 启动时自动发布 `/motion_enabled`、`/startNavi`=True 解锁底盘门；退出时恢复 False |
| `segment_arrive_threshold` | `0.20` | 全局路径段到点阈值（m），仅使用 `/global_path` 时生效 |

#### SRU 节点话题清单

**SRU 需要的输入话题（订阅）：**

| 话题 | 类型 | 必需 | 说明 |
|:---|:---|:---:|:---|
| `/lio/robo/odom` | `nav_msgs/msg/Odometry` | **是** | 里程计（Super-LIO，`frame_id: world`）。相对点→世界点转换与 10 cm 到点判定均依赖它；未就绪时收到的相对点会被忽略（日志提示） |
| `/camera/camera/depth/image_rect_raw` | `sensor_msgs/msg/Image` | **是** | RealSense D435i rectified 深度图（640×480@15Hz），策略推理输入；深度流丢失 >2 s 会刹停并进入 `error`（msgs=`camera_lost`） |
| `/goal_pose` | `geometry_msgs/msg/PoseStamped` | **是**（VLN） | VLN 下点话题；`base` 模式下所有点均按相对 base 处理 |
| `/motion_enabled` | `std_msgs/msg/Bool` | 可选 | 底盘运动门：`False`→立即刹停并保持，`True`→恢复。节点启动时自动发 `True`（`auto_unlock_bridge=true`），该话题双向同语义 |
| `/rsl_joy` | `sensor_msgs/msg/Joy` | 可选 | 手柄 A/B 键（go2w_bridge 发布）：B=刹停，A=启动/恢复 |
| `/mission/control` | `std_msgs/msg/String` | 可选 | `"pause"`=刹停保持 / `"resume"`=恢复；可作 VLN 侧急停入口 |
| `/cur_goal`、`/goal_3d` | `geometry_msgs/msg/PoseStamped` | 可选 | 其他目标输入入口，与 `/goal_pose` 同一处理逻辑 |
| `/global_path` | `nav_msgs/msg/Path` | 可选 | 全局路径输入；纯 VLN 模式无需发布 |
| `/loc/robo/odom` | `nav_msgs/msg/Odometry` | 可选 | 地图定位里程计，仅用于 map 帧位姿查询 |

**SRU 发布的话题：**

| 话题 | 类型 | 说明 |
|:---|:---|:---|
| `/cmd_vel` | `geometry_msgs/msg/Twist` | 发往底盘的速度指令（由 go2w_bridge / unitree_bridge 消费）；停止/到点时为零速。这是底盘侧唯一需要关注的速度话题 |
| `/local_planner/status` | `std_msgs/msg/String` | 状态 JSON：`{"state":"...","msgs":[...]}`，1 Hz 心跳 + 状态变化即时发布；QoS reliable+transient_local（后加入的订阅者能收到最近一帧）。`state` ∈ `idle / running / stopped / goal_reached / error / failed`；VLN 到点后短暂经过 `goal_reached` 随即转回 `idle`，同时 `/cmd_vel`=0 |
| `/startNavi` | `std_msgs/msg/Bool` | 底盘导航门：启动自动 `True`（解锁），退出时 `False`（上锁） |
| `/motion_enabled` | `std_msgs/msg/Bool` | 底盘运动门，语义同上（与输入同话题名，双向） |
| `/goal_pose` | `geometry_msgs/msg/PoseStamped` | 当前生效目标的复发布（可视化/调试用；**不要**把它当作“到点”信号，到点请看 status 或零速） |
| `/walle_nav/robot_base_vel` | `geometry_msgs/msg/Twist` | base 速度备份副本，记录/调试用 |
| `/vis/lookahead_goal`、`/vis/twist_cmd_marker`、`/vis/goal_vector_marker`、`/vis/moving_goal_marker`、`/vis/recorded_waypoints_marker` | `visualization_msgs/msg/Marker` | RViz 可视化标记，仅开启 RViz 时有意义 |

### 6.3 start_local_sru.sh 命令行可调参数

| 参数 | 说明 | 默认 |
|:---|:---|:---|
| `--vln` | VLN 模式：所有 `/goal_pose` 一律按 base 相对点处理，并关闭 RViz。**默认行为已等价于该参数**，保留用于显式声明 | 默认开 |
| `--realsense` / `--d435` / `--d435i` | 使用 RealSense D435i 深度相机（本项目唯一相机） | 默认 |
| `--zed` / `--camera <type>` | 切换相机类型（本项目不涉及 ZED，仅兼容保留） | realsense |
| `--rviz` / `--no-rviz` | 手动打开/关闭 RViz 可视化 | 关 |
| `--goal-mode <auto\|base\|world>` | 目标帧模式：`auto`=按 frame_id 判别；`base`=全部按相对点（VLN 用法）；`world`=全部按世界绝对点（旧行为） | `base` |
| `--goal-timeout <秒>` | “无新点”看门狗：RUNNING 下超过该时长未收到新点 → 刹停；**0 = 关闭**（只靠 10 cm 位置到点） | `0.0`（关） |
| `--goal-arrive <米>` | VLN 相对点的位置到点半径 | `0.10` m |
| 透传参数 | 其余参数原样透传给 `rl_nav_controller`，如 `--policy-path <路径>`（自定义 ONNX 策略模型；不指定时用仓库自带 `nav_policy.onnx`）、`--odom-topic`、`--blocked-timeout` 等 | — |

常用组合：

```bash
./start_local_sru.sh                                   # 标准 VLN 部署（默认行为）
./start_local_sru.sh --goal-mode auto --rviz           # 恢复旧行为：RViz 2D Nav Goal 下点调试
./start_local_sru.sh --goal-timeout 1.5                 # 额外开启“停发即刹停”看门狗
./start_local_sru.sh --goal-arrive 0.15                 # 到点半径调为 15 cm
./start_local_sru.sh --policy-path /path/to/model.onnx  # 指定自定义策略模型
```

### 6.4 全局导航栈 / 其他启动方式

若使用自适应 launch 或 stairs 版本入口，直接给节点加参数：

```bash
ros2 run rl_nav_controller rl_nav_controller_adaptive ... \
  --ros-args -p goal_frame_mode:=base -p base_goal_arrive_threshold:=0.10
```

或持续向 `/goal_pose` 发布 `frame_id: base_link` 的消息（`auto` 模式会自动识别）。

---

## 7. VLN 侧发布示例（Python）

```python
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped

class VlnGoalPublisher(Node):
    def __init__(self):
        super().__init__('vln_goal_publisher')
        self.pub = self.create_publisher(PoseStamped, '/goal_pose', 1)
        self.timer = self.create_timer(0.2, self.tick)  # 5 Hz

    def tick(self):
        if self.arrived:          # VLN 判断到点后不再发布
            return
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'
        msg.pose.position.x = self.next_x   # 相对 base 的前向位移 (m)
        msg.pose.position.y = self.next_y   # 相对 base 的左向位移 (m)
        msg.pose.position.z = 0.0
        msg.pose.orientation.w = 0.0        # 不约束朝向
        self.pub.publish(msg)
```

要点：

- 按 VLN 的决策节奏发布即可；每条点都会按收到时位姿重新锁定目标；
- 到达后停止发布（或不发点），SRU 已在 10 cm 内自行刹停；
- 每次只发一个点，SRU 收到即覆盖上一目标，无需清空/取消接口；
- 如需紧急停止，直接向 `/mission/control` 发布 `std_msgs/String: "pause"`。

---

## 8. 调试

```bash
# 观察 SRU 是否收到相对点并转换
# 日志关键字：[VLN] base goal=... -> world=...
ros2 topic echo /local_planner/status
# running / stopped / idle / error

# 确认里程计就绪（未就绪时相对点会被忽略）
ros2 topic hz /lio/robo/odom
```

预期日志序列：

```
Goal input: /goal_pose | frame_mode=base | base_frames=[...] | base_arrive=0.10m | stream_timeout=0.00s | ...
[VLN] base goal=[1.20, 0.00, 0.00] (1.20m) -> world=[x, y, z], target_yaw: ... Arrival radius: 0.10m.
...
Arrived at the goal position and heading. Distance: 0.087m <= 0.100m
VLN point reached: waiting for the next base-frame goal.
```

（仅在手动开启 `goal_stream_timeout > 0` 时才会出现 `[VLN Watchdog] ... state -> STOPPED`。）

---

## 9. 注意事项

1. **里程计必须先就绪**：收到相对点前若 `/lio/robo/odom` 尚无数据，该点会被忽略（日志会提示）。
2. **超时参数要匹配 VLN 发点频率**，否则会出现“点间隔过长 → 误刹停”或“到点后停得太晚”。
3. **相对点不是全局规划**：只适合短时局部目标；长距离导航请使用全局路径模式。
4. **一次只看一个点**：后到的点覆盖先到的点；VLN 无需撤销旧点。
5. **到点判定完全交给 VLN**：SRU 不再因距离近而自行结束任务，避免 VLN 与 SRU 两套到点标准互相打架。

---
