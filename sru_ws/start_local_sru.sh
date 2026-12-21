#!/usr/bin/env bash
# ==============================================================================
# Unitree Go2W 单独启动局部 SRU 避障导航系统脚本 (start_local_sru.sh)
#
# 说明：用于不依赖全局路径规划、单独启动并测试机载 SRU 局部强化学习避障导航。
#       支持 RViz 2D Nav Goal 发送单点目标直接避障推进。
#       手柄按键统一对齐全局模式：[A] 启动/恢复运动，[B] 暂停刹停。
#       到点判定默认由本节点完成（VLN 相对点默认 0.10m）；--external-arrive 时改由上层 VLN 发布到点信号。
#
# 适用硬件：高层核心机 Jetson Orin DevKit (192.168.123.111, 用户: agile)
# 适用环境：Ubuntu 22.04 / ROS 2 Humble (通过 NoMachine 远程桌面或本地终端运行)
#
# 启动内容：
#   [1] go2w_bridge (底盘控制与手柄通信桥，按 B 停止，按 A 启动)
#   [2] super_lio relocation.py (Livox MID-360 雷达驱动 + SLAM 重定位 + 自动拉起 RViz)
#   [3] 深度相机 (默认: Intel RealSense D435/D435i 原生深度图；可选: --zed 使用 ZED 2i)
#   [4] static TF (base_link -> camera_link 水平相机外参标定)
#   [5] rl_nav_controller (SRU 强化学习端到端避障导航策略节点，单点到点判定 0.20m)
#
# 用法：
#   ./start_local_sru.sh                 # 默认即 VLN 模式（等价于 --vln）：base 相对点 + 关 RViz + 10cm 到点，RealSense 相机
#   ./start_local_sru.sh --vln           # 显式声明 VLN 模式（与默认行为相同）
#   ./start_local_sru.sh --goal-mode auto --rviz   # 恢复旧行为：按 frame_id 判别目标帧 + RViz 下点
#   ./start_local_sru.sh --goal-timeout 1.5        # 开启"无新点刹停"看门狗（默认关闭）
#   ./start_local_sru.sh --goal-arrive 0.15        # 指定 VLN 相对点的位置到点半径 (默认 10cm)
#   ./start_local_sru.sh --near-align-radius 0.18  # 进入原地朝向对齐的相对点半径 (默认 15cm)
#   ./start_local_sru.sh --no-near-align           # 关闭近距原地对齐，近点仍交给策略跟随
#   ./start_local_sru.sh --soft-start-accel 0.8    # 启动/加速纵向加速度上限 (默认 1.0 m/s²)
#   ./start_local_sru.sh --no-soft-start           # 关闭软启动限幅
#   ./start_local_sru.sh --external-arrive         # 不做本节点位置到点判断，由上层判定到点并通过 /motion_enabled 停止底盘
#   ./start_local_sru.sh --policy-path /path/to/model.onnx  # 指定自定义策略模型（默认用仓库自带 deployment_policies/nav_policy.onnx）
#
# 诊断实验（S 形绕行归因，详见 sru_ws/tools/README.md）：
#   ./start_local_sru.sh --record --debug-trace --record-note straight_3m
#       # 同时启动记录器，并让控制器发布每步策略输入/输出
#   ./start_local_sru.sh --odom-twist-frame base   # A/B：修正策略速度观测坐标系
#   ./start_local_sru.sh --odom-topic /loc/robo/odom  # A/B：改用地图定位里程计
#   ./start_local_sru.sh --record --record-dir ~/sru_diagnostics --record-note baseline
# 输出整形（单点默认 B6：vy_scale=0.2、wz_scale=0.3；抑制 S 形 / 航向摆动，
# 详见 sru_ws/tools/TEST_PLAN_S_WAVE.md）：
#   ./start_local_sru.sh --record --debug-trace --record-note straight_3m
#   ./start_local_sru.sh --lateral-velocity-scale 0.6 --angular-velocity-scale 1.0  # 复现历史基线
#   ./start_local_sru.sh --lateral-velocity-scale 0.0 --angular-velocity-scale 0.3  # 更强（转向更慢）
#   ./start_local_sru.sh --backward-velocity-limit 0.1   # 后退限速（vx >= -0.1 m/s，默认 0.1；0 关闭）
#
# 退出机制：按 Ctrl+C 自动安全关闭并终止所有后台进程，或在另一终端执行 ./stop_local_sru.sh
# ==============================================================================

set -e

# 颜色输出定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

# 命令行参数解析：默认使用 RealSense 相机
CAMERA_TYPE="realsense"
ENABLE_RVIZ="false"       # 默认关闭 RViz（VLN 部署不需要；--rviz 可打开）
FORWARD_ARGS=()

# VLN 相对 base 目标点模式 (见 docs/VLN_BASE_FRAME_GOALS.md)
# auto: frame_id 为 base_link 等 base 帧时按相对点处理
# base: 所有 /goal_pose 都按相对 base 点处理 (默认，等价于 --vln)
# world: 全部按世界绝对点处理 (旧行为)
GOAL_FRAME_MODE="base"
GOAL_STREAM_TIMEOUT="0.0"     # 0 = 关闭“无新点刹停”看门狗，按位置到点
BASE_GOAL_ARRIVE="0.10"       # VLN 相对点按位置到点的半径 (m)
# 相对点近距原地对齐：进入半径内只做朝向对齐、不平移（避免策略在近点前后抽动）
NEAR_GOAL_ALIGN_ENABLE="true"
NEAR_GOAL_ALIGN_RADIUS="0.15"
NEAR_GOAL_ALIGN_EXIT_RADIUS="0.20"
NEAR_ALIGN_EXIT_MARGIN="0.05"
NEAR_ALIGN_RADIUS_GIVEN="false"
NEAR_ALIGN_EXIT_GIVEN="false"
# 启动/加速软限幅（减速、刹停不经过）
SOFT_START_ENABLE="true"
SOFT_START_LINEAR_ACCEL="1.0"
SOFT_START_LATERAL_ACCEL="0.6"
# 策略输出整形（单点默认 B6，2026-12-14 实机 A/B 选定：vy 缩放 0.2、wz 缩放 0.3；
# 限幅 0=关闭。复现历史行为可传 --lateral-velocity-scale 0.6 --angular-velocity-scale 1.0）
LATERAL_VELOCITY_SCALE="0.2"
LATERAL_VELOCITY_LIMIT="0.0"
ANGULAR_VELOCITY_SCALE="0.3"
ANGULAR_VELOCITY_LIMIT="0.0"
# 后退速度限幅（正值幅值，m/s；0.1 即 vx >= -0.1 m/s；0=关闭）。
# 深度相机看不到身后/身侧，后退是盲动，限速以减轻狭窄空间盲退碰墙。
BACKWARD_VELOCITY_LIMIT="0.1"
# 到点判定:
#   internal = 本节点按 BASE_GOAL_ARRIVE 判断到点并刹停 (默认)
#   external = 不做本节点到点判断，由上层判定后通过 /motion_enabled 停止底盘
GOAL_ARRIVE_MODE="internal"

# 诊断记录与实验开关（详见 sru_ws/tools/README.md）
RECORD_ENABLE="false"
RECORD_DIR="sru_diagnostics"
RECORD_NOTE=""
RAW_DEPTH_HZ="0"
DEBUG_POLICY_TRACE="false"
# 策略速度观测的坐标系：world=历史行为（把 odom twist 当世界系再旋转一次），
# base=按 ROS 标准直接使用 child-frame twist（Super-LIO 自 2026-11-16 起如此）。
ODOM_TWIST_FRAME="world"
# 控制器使用的里程计话题；A/B 时可切到 /loc/robo/odom（地图定位）。
ODOM_TOPIC="/lio/robo/odom"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --realsense|--d435|--d435i)
            CAMERA_TYPE="realsense"
            shift
            ;;
        --zed|--zed2i|--zedx)
            CAMERA_TYPE="zed"
            shift
            ;;
        --camera)
            CAMERA_TYPE="$2"
            shift 2
            ;;
        --rviz)
            ENABLE_RVIZ="true"
            shift
            ;;
        --no-rviz)
            ENABLE_RVIZ="false"
            shift
            ;;
        --vln)
            # 上层 VLN 直接向 /goal_pose 下发相对 base 的点；VLN 模式不启动 RViz
            GOAL_FRAME_MODE="base"
            ENABLE_RVIZ="false"
            shift
            ;;
        --goal-mode)
            GOAL_FRAME_MODE="$2"
            shift 2
            ;;
        --goal-timeout)
            GOAL_STREAM_TIMEOUT="$2"
            shift 2
            ;;
        --goal-arrive)
            BASE_GOAL_ARRIVE="$2"
            shift 2
            ;;
        --no-near-align)
            # 关闭近距原地对齐：小于进入半径的相对点仍交给策略跟随
            NEAR_GOAL_ALIGN_ENABLE="false"
            shift
            ;;
        --near-align-radius)
            NEAR_GOAL_ALIGN_RADIUS="$2"
            NEAR_ALIGN_RADIUS_GIVEN="true"
            shift 2
            ;;
        --near-align-exit-radius)
            NEAR_GOAL_ALIGN_EXIT_RADIUS="$2"
            NEAR_ALIGN_EXIT_GIVEN="true"
            shift 2
            ;;
        --no-soft-start)
            SOFT_START_ENABLE="false"
            shift
            ;;
        --soft-start-accel)
            SOFT_START_LINEAR_ACCEL="$2"
            shift 2
            ;;
        --soft-start-lateral-accel)
            SOFT_START_LATERAL_ACCEL="$2"
            shift 2
            ;;
        --lateral-velocity-scale)
            LATERAL_VELOCITY_SCALE="$2"
            shift 2
            ;;
        --lateral-velocity-limit)
            LATERAL_VELOCITY_LIMIT="$2"
            shift 2
            ;;
        --angular-velocity-scale)
            ANGULAR_VELOCITY_SCALE="$2"
            shift 2
            ;;
        --angular-velocity-limit)
            ANGULAR_VELOCITY_LIMIT="$2"
            shift 2
            ;;
        --backward-velocity-limit)
            BACKWARD_VELOCITY_LIMIT="$2"
            shift 2
            ;;
        --external-arrive|--vln-arrive)
            # 到点由上层判定并停止底盘，本节点不做位置到点判断
            GOAL_ARRIVE_MODE="external"
            shift
            ;;
        --arrive-mode)
            GOAL_ARRIVE_MODE="$2"
            shift 2
            ;;
        --record)
            RECORD_ENABLE="true"
            shift
            ;;
        --record-dir)
            RECORD_DIR="$2"
            shift 2
            ;;
        --record-note)
            RECORD_NOTE="$2"
            shift 2
            ;;
        --raw-depth-hz)
            RAW_DEPTH_HZ="$2"
            shift 2
            ;;
        --debug-trace)
            DEBUG_POLICY_TRACE="true"
            shift
            ;;
        --odom-twist-frame)
            ODOM_TWIST_FRAME="$2"
            shift 2
            ;;
        --odom-topic)
            ODOM_TOPIC="$2"
            shift 2
            ;;
        *)
            FORWARD_ARGS+=("$1")
            shift
            ;;
    esac
done

# 只显式给了 --near-align-radius 时，退出半径收紧到 进入 + 0.05m，
# 否则缩小进入半径后，已锁存状态的退出判断仍会停在旧的 0.20m。
if [ "$NEAR_ALIGN_RADIUS_GIVEN" = "true" ] && [ "$NEAR_ALIGN_EXIT_GIVEN" = "false" ]; then
    NEAR_GOAL_ALIGN_EXIT_RADIUS=$(awk -v r="$NEAR_GOAL_ALIGN_RADIUS" -v m="$NEAR_ALIGN_EXIT_MARGIN" 'BEGIN { printf "%.2f", r + m }')
fi

echo -e "${CYAN}================================================================${NC}"
echo -e "${CYAN}   Unitree Go2W 单独启动局部 SRU 避障导航系统 (Standalone Local Launch) ${NC}"
echo -e "${CYAN}   感知相机: ${GREEN}${CAMERA_TYPE}${CYAN} (可通过 --zed 或 --realsense 切换)         ${NC}"
echo -e "${CYAN}   控制对齐: ${GREEN}按 [B] 停止刹停，按 [A] 启动/恢复运动${CYAN}                  ${NC}"
echo -e "${CYAN}   目标模式: ${GREEN}${GOAL_FRAME_MODE}${CYAN} (base=VLN 相对点，按位置 ${BASE_GOAL_ARRIVE}m 到点) ${NC}"
echo -e "${CYAN}   近距原地对齐: ${GREEN}${NEAR_GOAL_ALIGN_ENABLE}${CYAN} (进入 ${NEAR_GOAL_ALIGN_RADIUS}m / 退出 ${NEAR_GOAL_ALIGN_EXIT_RADIUS}m，只转向不平移) ${NC}"
echo -e "${CYAN}   软启动限幅: ${GREEN}${SOFT_START_ENABLE}${CYAN} (纵向 ${SOFT_START_LINEAR_ACCEL}m/s² / 横向 ${SOFT_START_LATERAL_ACCEL}m/s²，刹停不限) ${NC}"
echo -e "${CYAN}   速度观测坐标系: ${GREEN}${ODOM_TWIST_FRAME}${CYAN} (base=按 ROS 标准直用 odom child twist; world=历史行为) ${NC}"
echo -e "${CYAN}   输出整形: ${GREEN}vy_scale=${LATERAL_VELOCITY_SCALE} vy_limit=${LATERAL_VELOCITY_LIMIT}m/s wz_scale=${ANGULAR_VELOCITY_SCALE} wz_limit=${ANGULAR_VELOCITY_LIMIT}rad/s${CYAN} (limit=0 关闭) ${NC}"
echo -e "${CYAN}   控制器里程计: ${GREEN}${ODOM_TOPIC}${CYAN}  诊断记录: ${GREEN}${RECORD_ENABLE}${CYAN} (目录 ${RECORD_DIR} / debug_trace=${DEBUG_POLICY_TRACE}) ${NC}"
echo -e "${CYAN}   无新点看门狗: ${GREEN}${GOAL_STREAM_TIMEOUT}s${CYAN} (0=关闭)${NC}"
echo -e "${CYAN}   RViz 可视化: ${GREEN}${ENABLE_RVIZ}${CYAN} (--vln 模式默认关闭)${NC}"
echo -e "${CYAN}   到点判定: ${GREEN}${GOAL_ARRIVE_MODE}${CYAN} (internal=本节点按位置 ${BASE_GOAL_ARRIVE}m 到点; external=由上层判定后通过 /motion_enabled 停止底盘)${NC}"
echo -e "${CYAN}================================================================${NC}"

# 1. 加载 ROS 2 及机载工程环境
echo -e "${BLUE}[1/5] 加载 ROS 2 环境与工程工作空间...${NC}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# 本脚本位于仓库 <repo>/sru_ws/ 下，据此推导仓库根目录（clone 后无需手动改路径）
REPO_ROOT="$(cd "$SCRIPT_DIR/.." 2>/dev/null && pwd)" || REPO_ROOT=""
# 若本仓库是经 vcstool 元仓库拉取的（<meta>/src/sru-local），推导元仓库根，
# 用于加载其顶层 install（unitree_bridge / Super-LIO-Maploc 等）
META_WS=""
if [ -n "$REPO_ROOT" ]; then
    _ws="$(dirname "$(dirname "$REPO_ROOT")")"   # <meta>/src/sru-local -> <meta>
    if [ -f "$_ws/agile_nav.repos" ]; then
        META_WS="$_ws"
    fi
fi
if [ -z "$META_WS" ] && [ -d "$HOME/agile_nav_ws/install" ]; then
    META_WS="$HOME/agile_nav_ws"
fi

# 定位相机导航配置文件
if [ "$CAMERA_TYPE" = "realsense" ]; then
    DEPTH_TOPIC="/camera/depth/image_rect_raw"
    CAMERA_MIN_DEPTH="0.15"
    CAMERA_MAX_DEPTH="10.0"

    RS_CONFIG_OVERRIDE=""
    CANDIDATE_RS_CONFIGS=(
        "${SCRIPT_DIR}/realsense_nav_override.yaml"
        "${SCRIPT_DIR}/config/realsense_nav_override.yaml"
        "$HOME/sru_ws/realsense_nav_override.yaml"
        "$HOME/bridge_ws/realsense_nav_override.yaml"
        "$HOME/realsense_nav_override.yaml"
    )
    for cfg in "${CANDIDATE_RS_CONFIGS[@]}"; do
        if [ -f "$cfg" ]; then
            RS_CONFIG_OVERRIDE="$cfg"
            break
        fi
    done

    # 若未找到则生成临时的高性能配置
    if [ -z "$RS_CONFIG_OVERRIDE" ] || [ ! -f "$RS_CONFIG_OVERRIDE" ]; then
        RS_CONFIG_OVERRIDE="/tmp/realsense_nav_override.yaml"
        cat << 'EOF' > "$RS_CONFIG_OVERRIDE"
/**:
    ros__parameters:
        depth_module:
            emitter_enabled: 1
            laser_power: 360.0
            visual_preset: 4
            enable_auto_exposure: true
        spatial_filter:
            enable: true
            filter_magnitude: 2
            filter_smooth_alpha: 0.5
            filter_smooth_delta: 20
            holes_fill: 2
        temporal_filter:
            enable: true
            filter_smooth_alpha: 0.4
            filter_smooth_delta: 20
            holes_fill: 3
        hole_filling_filter:
            enable: true
            holes_fill: 2
        clip_distance: -1.0
EOF
    fi
else
    DEPTH_TOPIC="/zed/zed_node/depth/depth_registered"
    CAMERA_MIN_DEPTH="0.25"
    CAMERA_MAX_DEPTH="10.0"

    ZED_CONFIG_OVERRIDE=""
    CANDIDATE_CONFIGS=(
        "${SCRIPT_DIR}/zed_nav_override.yaml"
        "${SCRIPT_DIR}/config/zed_nav_override.yaml"
        "$HOME/sru_ws/zed_nav_override.yaml"
        "$HOME/bridge_ws/zed_nav_override.yaml"
        "$HOME/zed_nav_override.yaml"
    )
    for cfg in "${CANDIDATE_CONFIGS[@]}"; do
        if [ -f "$cfg" ]; then
            ZED_CONFIG_OVERRIDE="$cfg"
            break
        fi
    done

    if [ -z "$ZED_CONFIG_OVERRIDE" ] || [ ! -f "$ZED_CONFIG_OVERRIDE" ]; then
        ZED_CONFIG_OVERRIDE="/tmp/zed_nav_override.yaml"
        cat << 'EOF' > "$ZED_CONFIG_OVERRIDE"
/**:
    ros__parameters:
        general:
            grab_resolution: 'HD720'
            grab_frame_rate: 15
            pub_frame_rate: 15.0
            pub_resolution: 'CUSTOM'
            pub_downscale_factor: 2.0
        video:
            publish_rgb: false
            publish_left_right: false
            publish_raw: false
            publish_gray: false
            publish_stereo: false
        depth:
            depth_mode: 'NEURAL_PLUS'
            depth_stabilization: 0
            publish_depth_map: true
            publish_point_cloud: false
            publish_depth_info: false
            publish_depth_confidence: false
            publish_disparity: false
        pos_tracking:
            pos_tracking_enabled: false
            publish_tf: false
            publish_map_tf: false
            publish_odom_pose: false
            publish_cam_path: false
            area_memory: false
        sensors:
            publish_imu: false
            publish_imu_tf: false
EOF
    fi
fi

source /opt/ros/humble/setup.bash 2>/dev/null || true
if [ -f "$HOME/unitree_ros2/setup.sh" ]; then
    source "$HOME/unitree_ros2/setup.sh" 2>/dev/null || true
fi
if [ -f "$HOME/bridge_ws/install/setup.bash" ]; then
    source "$HOME/bridge_ws/install/setup.bash" 2>/dev/null || true
fi
if [ -f "$HOME/go2w_nav_ros2_ws/install/setup.bash" ]; then
    source "$HOME/go2w_nav_ros2_ws/install/setup.bash" 2>/dev/null || true
fi
if [ -f "$HOME/sru_ws/install/setup.bash" ]; then
    source "$HOME/sru_ws/install/setup.bash" 2>/dev/null || true
fi
# 加载元仓库顶层 install（agile_nav_ws 根目录 colcon build 的 unitree_bridge / Super-LIO-Maploc 等）
if [ -n "$META_WS" ] && [ -f "$META_WS/install/setup.bash" ]; then
    source "$META_WS/install/setup.bash" 2>/dev/null || true
fi
# 优先加载本仓库自身编译产物（clone 位置），保证模型/包版本与源码一致
if [ -n "$REPO_ROOT" ] && [ -f "$REPO_ROOT/go2w_nav_ros2_ws/install/setup.bash" ]; then
    source "$REPO_ROOT/go2w_nav_ros2_ws/install/setup.bash" 2>/dev/null || true
fi

# 记录所有后台进程 PID
PIDS=()
CLEANUP_DONE=0

# 退出清理函数
cleanup() {
    [ "${CLEANUP_DONE:-0}" -eq 1 ] && return
    CLEANUP_DONE=1
    trap - SIGINT SIGTERM EXIT
    echo -e "\n${YELLOW}[!] 接收到退出信号，正在快速安全停止所有后台节点...${NC}"
    # 非阻塞后台发布底盘制动锁与停止信号
    (ros2 topic pub /motion_enabled std_msgs/msg/Bool "{data: false}" --once >/dev/null 2>&1 &) || true
    (ros2 topic pub /startNavi std_msgs/msg/Bool "{data: false}" --once >/dev/null 2>&1 &) || true
    # 记录器先礼后兵：SIGINT 让它 flush 并写 summary，再进入下面的 -9 清理
    if [ -n "${RECORD_PID:-}" ] && kill -0 "$RECORD_PID" 2>/dev/null; then
        kill -INT "$RECORD_PID" 2>/dev/null || true
        for _ in 1 2 3 4 5 6 7 8 9 10; do
            kill -0 "$RECORD_PID" 2>/dev/null || break
            sleep 0.2
        done
    fi
    for pid in "${PIDS[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then
            kill -9 "$pid" 2>/dev/null || true
        fi
    done
    pkill -9 -f "rl_nav_controller" 2>/dev/null || true
    pkill -9 -f "sru_record.py" 2>/dev/null || true
    pkill -9 -f "cmd_vel_bridge" 2>/dev/null || true
    pkill -9 -f "wireless_controller" 2>/dev/null || true
    pkill -9 -f "unitree_bridge" 2>/dev/null || true
    pkill -9 -f "map_localization_node" 2>/dev/null || true
    pkill -9 -f "relocation_node" 2>/dev/null || true
    pkill -9 -f "livox_ros_driver2_node" 2>/dev/null || true
    pkill -9 -f "realsense2_camera" 2>/dev/null || true
    pkill -9 -f "zed_wrapper" 2>/dev/null || true
    pkill -9 -f "static_transform_publisher.*camera_link" 2>/dev/null || true
    pkill -9 -f "static_transform_publisher.*zed_camera_link" 2>/dev/null || true
    pkill -9 -f "static_transform_publisher.*map.*world" 2>/dev/null || true
    pkill -9 -f "rviz2" 2>/dev/null || true
    echo -e "${GREEN}[✓] 全系统所有节点已安全终止，终端已就绪。${NC}"
    exit 0
}

# 注册捕获信号
trap cleanup SIGINT SIGTERM EXIT

# 2. 启动底盘控制与手柄通信桥 (统一对齐全局启动: go2w_bridge，支持按 B 停止、按 A 启动)
echo -e "\n${BLUE}[2/5] 启动底盘控制与手柄桥 (按 B 停止，按 A 启动)...${NC}"
pkill -f "unitree_bridge" 2>/dev/null || true
pkill -f "cmd_vel_bridge" 2>/dev/null || true
pkill -f "wireless_controller" 2>/dev/null || true

if ros2 pkg prefix go2w_bridge >/dev/null 2>&1; then
    echo -e "${GREEN}[✓] 检测到 go2w_bridge 功能包，启动高层桥接 (cmd_vel_bridge + wireless_controller)...${NC}"
    ros2 launch go2w_bridge go2w_bridge.launch.py > /tmp/go2w_bridge.log 2>&1 &
    BRIDGE_PID=$!
    PIDS+=($BRIDGE_PID)
    sleep 1
    if kill -0 "$BRIDGE_PID" 2>/dev/null; then
        echo -e "${GREEN}[✓] go2w_bridge 启动成功 (PID: $BRIDGE_PID，已使能手柄 A/B 键控制)${NC}"
    else
        echo -e "${RED}[✗] go2w_bridge 启动失败，请检查 /tmp/go2w_bridge.log${NC}"
    fi
else
    echo -e "${YELLOW}[i] 未检测到 go2w_bridge 功能包，降级启动 unitree_bridge...${NC}"
    ros2 run unitree_bridge unitree_bridge > /tmp/unitree_bridge.log 2>&1 &
    BRIDGE_PID=$!
    PIDS+=($BRIDGE_PID)
    sleep 1
    if kill -0 "$BRIDGE_PID" 2>/dev/null; then
        echo -e "${GREEN}[✓] unitree_bridge 启动成功 (PID: $BRIDGE_PID)${NC}"
    else
        echo -e "${RED}[✗] unitree_bridge 启动失败，请检查 /tmp/unitree_bridge.log${NC}"
    fi
fi

# 3. 启动 Livox MID-360 雷达与 Super LIO 地图重定位 (100% 对齐全局 start_nav.sh)
echo -e "\n${BLUE}[3/5] 启动 Livox MID-360 激光雷达硬件驱动与 Super LIO 定位系统...${NC}"

# 3.1 启动 Livox MID-360 激光雷达硬件驱动
pkill -f "livox_ros_driver2_node" 2>/dev/null || true
echo -e "${GREEN}[✓] 启动 Livox MID-360 雷达驱动 (ros2 launch livox_ros_driver2 msg_MID360_launch.py)...${NC}"
ros2 launch livox_ros_driver2 msg_MID360_launch.py > /tmp/livox_lidar.log 2>&1 &
LIVOX_PID=$!
PIDS+=($LIVOX_PID)
sleep 2

# 3.2 启动 Super-LIO 定位 (使用与全局 start_nav.sh 完全一致的 map_localization.py 发布 /lio/robo/odom)
pkill -f "map_localization_node" 2>/dev/null || true
pkill -f "relocation_node" 2>/dev/null || true

if ros2 launch super_lio map_localization.py --show-args >/dev/null 2>&1; then
    echo -e "${GREEN}[✓] 启动 Super-LIO 地图定位节点 (ros2 launch super_lio map_localization.py)...${NC}"
    ros2 launch super_lio map_localization.py > /tmp/super_lio.log 2>&1 &
    SUPER_LIO_PID=$!
    PIDS+=($SUPER_LIO_PID)
else
    echo -e "${YELLOW}[i] 降级启动 super_lio relocation.py...${NC}"
    ros2 launch super_lio relocation.py > /tmp/super_lio.log 2>&1 &
    SUPER_LIO_PID=$!
    PIDS+=($SUPER_LIO_PID)
fi

# 3.3 广播 map -> world 基础静态变换 (打通全域坐标系，确保点云在 map/world 均能实时渲染)
pkill -f "static_transform_publisher.*map.*world" 2>/dev/null || true
nohup ros2 run tf2_ros static_transform_publisher 0.0 0.0 0.0 0.0 0.0 0.0 map world > /dev/null 2>&1 &
MAP_TF_PID=$!
PIDS+=($MAP_TF_PID)
echo -e "${GREEN}[✓] 已广播坐标基准静态 TF: map -> world (PID: $MAP_TF_PID)${NC}"

# 3.4 可选拉起 RViz 监控 (优先加载局部 SRU 专属预调界面 local_sru.rviz / relocation.rviz)
if [ "$ENABLE_RVIZ" = "true" ] && [ -n "${DISPLAY:-}" ]; then
    RVIZ_CFG=""
    CANDIDATE_RVIZS=(
        "${SCRIPT_DIR}/local_sru.rviz"
        "${SCRIPT_DIR}/../config/local_sru.rviz"
        "$HOME/sru_ws/local_sru.rviz"
        "$HOME/bridge_ws/src/super_lio/super_lio/rviz/relocation.rviz"
        "$HOME/bridge_ws/install/super_lio/share/super_lio/rviz/relocation.rviz"
        "$HOME/go2w_nav_ros2_ws/src/super_lio/super_lio/rviz/relocation.rviz"
        "$HOME/bridge_ws/src/super_lio/super_lio/rviz/lio.rviz"
        "$HOME/go2w_nav_ros2_ws/rviz.rviz"
    )
    for r in "${CANDIDATE_RVIZS[@]}"; do
        if [ -f "$r" ]; then
            RVIZ_CFG="$r"
            break
        fi
    done
    if [ -n "$RVIZ_CFG" ]; then
        echo -e "${GREEN}[✓] 后台拉起预调 RViz 可视化界面 (配置文件: $RVIZ_CFG)...${NC}"
        nohup ros2 run rviz2 rviz2 -d "$RVIZ_CFG" >/dev/null 2>&1 &
        RVIZ_PID=$!
        PIDS+=($RVIZ_PID)
    fi
fi

echo -e "${CYAN}    等待 4 秒等待激光雷达建流与先验地图匹配加载...${NC}"
sleep 4

# 4. 启动深度相机感知节点
if [ "$CAMERA_TYPE" = "realsense" ]; then
    echo -e "\n${BLUE}[4/5] 启动 Intel RealSense D435i 深度相机 (原生深度 640x480 + 滤波流水线)...${NC}"
    pkill -f "static_transform_publisher.*camera_link" 2>/dev/null || true
    nohup ros2 run tf2_ros static_transform_publisher 0.34 0.0 0.25 0.0 0.0 0.0 base_link camera_link > /dev/null 2>&1 &
    TF_PID=$!
    PIDS+=($TF_PID)
    echo -e "${GREEN}[✓] 已广播 RealSense 静态 TF: base_link -> camera_link (PID: $TF_PID)${NC}"

    if [ -n "$RS_CONFIG_OVERRIDE" ] && [ -f "$RS_CONFIG_OVERRIDE" ]; then
        echo -e "${GREEN}[✓] 已加载 RealSense 远距覆盖配置: ${RS_CONFIG_OVERRIDE}${NC}"
        ros2 launch realsense2_camera rs_launch.py \
            config_file:="$RS_CONFIG_OVERRIDE" \
            depth_module.depth_profile:=640x480x15 \
            rgb_camera.color_profile:=640x480x15 \
            align_depth.enable:=false \
            pointcloud.enable:=false \
            clip_distance:=-1.0 \
            spatial_filter.enable:=true temporal_filter.enable:=true hole_filling_filter.enable:=true > /tmp/realsense_camera.log 2>&1 &
    else
        ros2 launch realsense2_camera rs_launch.py \
            depth_module.depth_profile:=640x480x15 \
            rgb_camera.color_profile:=640x480x15 \
            align_depth.enable:=false \
            pointcloud.enable:=false \
            clip_distance:=-1.0 \
            spatial_filter.enable:=true temporal_filter.enable:=true hole_filling_filter.enable:=true > /tmp/realsense_camera.log 2>&1 &
    fi
    CAM_PID=$!
    PIDS+=($CAM_PID)
    echo -e "${GREEN}[✓] RealSense D435i 相机节点已在后台拉起 (PID: $CAM_PID)${NC}"
    echo -e "${CYAN}    等待 3 秒等待相机曝光与驱动流水线初始化...${NC}"
    sleep 3
else
    echo -e "\n${BLUE}[4/5] 启动 ZED 2i 双目深度相机感知 (纯深度图加速模式)...${NC}"
    pkill -f "static_transform_publisher.*zed_camera_link" 2>/dev/null || true
    nohup ros2 run tf2_ros static_transform_publisher 0.257 0.0 0.28 0.0 0.0 0.0 base_link zed_camera_link > /dev/null 2>&1 &
    TF_PID=$!
    PIDS+=($TF_PID)
    echo -e "${GREEN}[✓] 已广播 ZED 静态 TF: base_link -> zed_camera_link (PID: $TF_PID)${NC}"

    if [ -n "$ZED_CONFIG_OVERRIDE" ] && [ -f "$ZED_CONFIG_OVERRIDE" ]; then
        echo -e "${GREEN}[✓] 已加载轻量化覆盖配置: ${ZED_CONFIG_OVERRIDE}${NC}"
        ros2 launch zed_wrapper zed_camera.launch.py \
            camera_model:=zed2i \
            ros_params_override_path:="$ZED_CONFIG_OVERRIDE" > /tmp/zed_camera.log 2>&1 &
    else
        echo -e "${YELLOW}[!] 未指定覆盖配置，使用默认参数启动相机...${NC}"
        ros2 launch zed_wrapper zed_camera.launch.py \
            camera_model:=zed2i > /tmp/zed_camera.log 2>&1 &
    fi
    CAM_PID=$!
    PIDS+=($CAM_PID)
    echo -e "${GREEN}[✓] ZED 2i 相机节点已在后台拉起 (PID: $CAM_PID)${NC}"
    echo -e "${CYAN}    等待 4 秒等待相机曝光与立体匹配初始化...${NC}"
    sleep 4
fi

# 5. 前台启动 SRU 强化学习端到端避障导航策略
echo -e "\n${CYAN}================================================================${NC}"
echo -e "${GREEN}  前置系统组件已就绪，正在启动：SRU 强化学习导航策略！  ${NC}"
echo -e "${CYAN}  深度图像话题: ${GREEN}${DEPTH_TOPIC}${NC}"
echo -e "${CYAN}  深度量程范围: [${CAMERA_MIN_DEPTH}m, ${CAMERA_MAX_DEPTH}m]${NC}"
echo -e "${CYAN}================================================================${NC}"
echo -e "${YELLOW}[提示] 当看到 'First odometry message received, odom is ready' 时系统即全部就绪！${NC}"
echo -e "${GREEN}>>> 手柄操作: [A] 启动/恢复导航  |  [B] 暂停刹停${NC}"
echo -e "${CYAN}================================================================${NC}\n"

# --- onnxruntime / Python 环境预检 (策略节点依赖: rclpy + onnxruntime) ---
# 优先使用带 CUDA/TensorRT EP 的解释器；Jetson 上默认从 NVIDIA 索引安装 onnxruntime-gpu。
CTRL_PYTHON=""
_setup_log="/tmp/sru_onnx_setup.log"

ONNX_PIP_INDEX_URL="${ONNX_PIP_INDEX_URL:-}"
if [ -z "$ONNX_PIP_INDEX_URL" ] && [ "$(uname -m)" = "aarch64" ]; then
    ONNX_PIP_INDEX_URL="https://pypi.jetson-ai-lab.dev/jp6/cu126"
fi

python_env_ok() {
    "$1" -c "import rclpy, onnxruntime" >/dev/null 2>&1
}
python_has_gpu_ep() {
    "$1" -c "import onnxruntime as o,sys; p=o.get_available_providers(); sys.exit(0 if ('CUDAExecutionProvider' in p or 'TensorrtExecutionProvider' in p) else 1)" >/dev/null 2>&1
}
onnx_device() {
    "$1" -c "import onnxruntime as o; p=o.get_available_providers(); print('CUDA' if 'CUDAExecutionProvider' in p else ('TensorRT' if 'TensorrtExecutionProvider' in p else 'CPU'))" 2>/dev/null || echo '?'
}
_onnx_index_args() {
    if [ -n "$ONNX_PIP_INDEX_URL" ]; then
        printf '%s\n' "--extra-index-url" "$ONNX_PIP_INDEX_URL"
    fi
}

find_controller_python() {
    if python_env_ok python3 && python_has_gpu_ep python3; then
        CTRL_PYTHON="python3"
        return 0
    fi
    local venv
    for venv in "$HOME/ros2_onnx/bin/python" "${SCRIPT_DIR}/onnx_venv/bin/python" "$HOME/sru_onnx_venv/bin/python"; do
        if [ -x "$venv" ] && python_env_ok "$venv" && python_has_gpu_ep "$venv"; then
            CTRL_PYTHON="$venv"
            return 0
        fi
    done

    echo -e "${YELLOW}[i] 未检测到 CUDA/TensorRT 执行器，尝试安装 onnxruntime-gpu ...${NC}"
    python3 -m pip uninstall -y onnxruntime onnxruntime-gpu >"$_setup_log" 2>&1 || true
    # shellcheck disable=SC2046
    if python3 -m pip install --user onnxruntime-gpu $(_onnx_index_args) >>"$_setup_log" 2>&1 \
        && python_env_ok python3 && python_has_gpu_ep python3; then
        CTRL_PYTHON="python3"
        echo -e "${GREEN}[✓] onnxruntime-gpu 已安装到 ~/.local，系统 python3 可用。${NC}"
        return 0
    fi

    local venv_dir="${SCRIPT_DIR}/onnx_venv"
    # shellcheck disable=SC2046
    if python3 -m venv --system-site-packages "$venv_dir" >>"$_setup_log" 2>&1 \
        && "$venv_dir/bin/pip" install --upgrade pip setuptools wheel >>"$_setup_log" 2>&1 \
        && "$venv_dir/bin/pip" install onnxruntime-gpu $(_onnx_index_args) >>"$_setup_log" 2>&1 \
        && python_env_ok "$venv_dir/bin/python" && python_has_gpu_ep "$venv_dir/bin/python"; then
        CTRL_PYTHON="${venv_dir/bin/python}"
        echo -e "${GREEN}[✓] 专用 venv 创建完成: ${venv_dir}${NC}"
        return 0
    fi

    if python_env_ok python3; then
        CTRL_PYTHON="python3"
        echo -e "${YELLOW}[!] 只能使用 CPU 版 onnxruntime；GPU/TensorRT 未启用，控制回路 CPU 占用会更高。${NC}"
        return 0
    fi
    if python3 -m pip install --user onnxruntime >>"$_setup_log" 2>&1 && python_env_ok python3; then
        CTRL_PYTHON="python3"
        echo -e "${YELLOW}[!] 已安装 CPU 版 onnxruntime；GPU/TensorRT 未启用。${NC}"
        return 0
    fi

    echo -e "${RED}[✗] onnxruntime 自动安装失败，详见日志: ${_setup_log}${NC}"
    echo -e "${RED}    请手动安装 Jetson 对应的 onnxruntime-gpu:${NC}"
    echo -e "${RED}    python3 -m pip install --user onnxruntime-gpu --extra-index-url ${ONNX_PIP_INDEX_URL:-<索引地址>}${NC}"
    return 1
}

if ! find_controller_python; then
    exit 1
fi
echo -e "${GREEN}[✓] 策略推理 Python: ${CTRL_PYTHON} (onnxruntime $(${CTRL_PYTHON} -c 'import onnxruntime;print(onnxruntime.__version__)' 2>/dev/null || echo '?'), device: $(onnx_device "${CTRL_PYTHON}"))${NC}"

# --- 诊断记录器（可选）: 与控制器同时启动，Ctrl+C 时一并结束 ---
if [ "$RECORD_ENABLE" = "true" ]; then
    RECORD_SCRIPT="$REPO_ROOT/sru_ws/tools/sru_record.py"
    if [ -f "$RECORD_SCRIPT" ]; then
        mkdir -p "$RECORD_DIR"
        RECORD_EXTRA_ARGS=()
        if [ "$DEBUG_POLICY_TRACE" = "true" ]; then
            RECORD_EXTRA_ARGS+=(--enable-debug)
        fi
        "$CTRL_PYTHON" -u "$RECORD_SCRIPT" \
            --out "$RECORD_DIR" \
            --note "$RECORD_NOTE" \
            --depth-topic "$DEPTH_TOPIC" \
            --min-depth "$CAMERA_MIN_DEPTH" \
            --max-depth "$CAMERA_MAX_DEPTH" \
            --raw-depth-hz "$RAW_DEPTH_HZ" \
            "${RECORD_EXTRA_ARGS[@]}" > /tmp/sru_record.log 2>&1 &
        RECORD_PID=$!
        PIDS+=($RECORD_PID)
        echo -e "${GREEN}[✓] 诊断记录器已启动 (pid=${RECORD_PID}, 目录=${RECORD_DIR}, 日志=/tmp/sru_record.log)${NC}"
    else
        echo -e "${YELLOW}[!] 未找到记录器: ${RECORD_SCRIPT}，跳过记录。${NC}"
    fi
fi


# 前台运行 rl_nav_controller，保持用户能够实时观察策略推理输出
POLICY_MODEL_ARG=()
HAS_CUSTOM_POLICY=false
for arg in "${FORWARD_ARGS[@]}"; do
    if [ "$arg" = "--policy-path" ]; then
        HAS_CUSTOM_POLICY=true
        break
    fi
done

# 默认策略模型：仓库自带 deployment_policies/nav_policy.onnx（colcon build 时由 setup.py 装入 install share，控制器默认加载）。
# 需要其他模型时显式传 --policy-path <路径>（经 FORWARD_ARGS 透传给节点）。
if [ "$HAS_CUSTOM_POLICY" = "false" ]; then
    echo -e "${CYAN}[i] 未指定 --policy-path，使用默认策略模型: deployment_policies/nav_policy.onnx${NC}"
fi

# 优先直接使用源码执行，彻底规避 colcon build setuptools entry_points 缓存脱节
CANDIDATE_SCRIPTS=(
    # 同仓库克隆位置（脚本在 <repo>/sru_ws/，控制器源码为仓库内固定相对路径），最高优先
    "$REPO_ROOT/go2w_nav_ros2_ws/src/rl_nav_controller/rl_nav_controller/rl_nav_controller.py"
    # ~/go2w_nav_ros2_ws 是 sync_to_go2w_nav.sh 实际更新的工作空间，优先使用
    "$HOME/go2w_nav_ros2_ws/src/rl_nav_controller/rl_nav_controller/rl_nav_controller.py"
    "$HOME/sru_ws/src/sru-robot-deployment/rl_nav_controller/rl_nav_controller/rl_nav_controller.py"
    "$HOME/sru_ws/src/rl_nav_controller/rl_nav_controller/rl_nav_controller.py"
    "${SCRIPT_DIR}/../rl_nav_controller.py"
    "${SCRIPT_DIR}/rl_nav_controller.py"
)
SRC_SCRIPT=""
FALLBACK_SCRIPT=""
for s in "${CANDIDATE_SCRIPTS[@]}"; do
    if [ -f "$s" ]; then
        [ -z "$FALLBACK_SCRIPT" ] && FALLBACK_SCRIPT="$s"
        # 优先选择包含 VLN base 相对点支持的版本，避免误加载旧副本
        if grep -q "goal_frame_mode" "$s"; then
            SRC_SCRIPT="$s"
            break
        fi
    fi
done
if [ -z "$SRC_SCRIPT" ] && [ -n "$FALLBACK_SCRIPT" ]; then
    SRC_SCRIPT="$FALLBACK_SCRIPT"
    if [ "$GOAL_FRAME_MODE" != "world" ]; then
        echo -e "${RED}[!] 警告: 找到的控制器源码不包含 VLN base 目标支持: ${SRC_SCRIPT}${NC}"
        echo -e "${RED}    运行中的代码可能是旧版本，请在本仓库所在工作空间重新拉取/同步并 colcon build。${NC}"
    fi
fi

if [ -n "$SRC_SCRIPT" ]; then
    SRC_PKG_DIR="$(dirname "$(dirname "$SRC_SCRIPT")")"
    echo -e "${GREEN}[✓] 直接加载最新策略源码: ${SRC_SCRIPT}${NC}"
    export PYTHONPATH="${SRC_PKG_DIR}:${PYTHONPATH:-}"
    "$CTRL_PYTHON" -u "$SRC_SCRIPT" "${POLICY_MODEL_ARG[@]}" "${FORWARD_ARGS[@]}" \
      --ros-args \
      -p depth_topic:=${DEPTH_TOPIC} \
      -p min_depth:=${CAMERA_MIN_DEPTH} \
      -p max_depth:=${CAMERA_MAX_DEPTH} \
      -p segment_arrive_threshold:=0.45 \
      -p arrive_goal_threshold:=0.20 \
      -p goal_frame_mode:=${GOAL_FRAME_MODE} \
      -p goal_stream_timeout:=${GOAL_STREAM_TIMEOUT} \
      -p base_goal_arrive_threshold:=${BASE_GOAL_ARRIVE} \
      -p goal_arrive_mode:=${GOAL_ARRIVE_MODE} \
      -p near_goal_align_enable:=${NEAR_GOAL_ALIGN_ENABLE} \
      -p near_goal_align_radius:=${NEAR_GOAL_ALIGN_RADIUS} \
      -p near_goal_align_exit_radius:=${NEAR_GOAL_ALIGN_EXIT_RADIUS} \
      -p soft_start_enable:=${SOFT_START_ENABLE} \
      -p soft_start_linear_accel:=${SOFT_START_LINEAR_ACCEL} \
      -p soft_start_lateral_accel:=${SOFT_START_LATERAL_ACCEL} \
      -p lateral_velocity_scale:=${LATERAL_VELOCITY_SCALE} \
      -p lateral_velocity_limit:=${LATERAL_VELOCITY_LIMIT} \
      -p angular_velocity_scale:=${ANGULAR_VELOCITY_SCALE} \
      -p angular_velocity_limit:=${ANGULAR_VELOCITY_LIMIT} \
      -p backward_velocity_limit:=${BACKWARD_VELOCITY_LIMIT} \
      -p odom_twist_frame:=${ODOM_TWIST_FRAME} \
      -p debug_policy_trace:=${DEBUG_POLICY_TRACE} \
      -p odom_topic:=${ODOM_TOPIC} \
      -r /dlio/odom_node/odom:=/lio/robo/odom \
      -r /path_manager/path_manager_ros/nav_vel:=/cmd_vel
    RET_CODE=$?
else
    ros2 run rl_nav_controller rl_nav_controller "${POLICY_MODEL_ARG[@]}" "${FORWARD_ARGS[@]}" \
      --ros-args \
      -p depth_topic:=${DEPTH_TOPIC} \
      -p min_depth:=${CAMERA_MIN_DEPTH} \
      -p max_depth:=${CAMERA_MAX_DEPTH} \
      -p segment_arrive_threshold:=0.45 \
      -p arrive_goal_threshold:=0.20 \
      -p goal_frame_mode:=${GOAL_FRAME_MODE} \
      -p goal_stream_timeout:=${GOAL_STREAM_TIMEOUT} \
      -p base_goal_arrive_threshold:=${BASE_GOAL_ARRIVE} \
      -p goal_arrive_mode:=${GOAL_ARRIVE_MODE} \
      -p near_goal_align_enable:=${NEAR_GOAL_ALIGN_ENABLE} \
      -p near_goal_align_radius:=${NEAR_GOAL_ALIGN_RADIUS} \
      -p near_goal_align_exit_radius:=${NEAR_GOAL_ALIGN_EXIT_RADIUS} \
      -p soft_start_enable:=${SOFT_START_ENABLE} \
      -p soft_start_linear_accel:=${SOFT_START_LINEAR_ACCEL} \
      -p soft_start_lateral_accel:=${SOFT_START_LATERAL_ACCEL} \
      -p lateral_velocity_scale:=${LATERAL_VELOCITY_SCALE} \
      -p lateral_velocity_limit:=${LATERAL_VELOCITY_LIMIT} \
      -p angular_velocity_scale:=${ANGULAR_VELOCITY_SCALE} \
      -p angular_velocity_limit:=${ANGULAR_VELOCITY_LIMIT} \
      -p backward_velocity_limit:=${BACKWARD_VELOCITY_LIMIT} \
      -p odom_twist_frame:=${ODOM_TWIST_FRAME} \
      -p debug_policy_trace:=${DEBUG_POLICY_TRACE} \
      -p odom_topic:=${ODOM_TOPIC} \
      -r /dlio/odom_node/odom:=/lio/robo/odom \
      -r /path_manager/path_manager_ros/nav_vel:=/cmd_vel
    RET_CODE=$?
fi

cleanup
exit $RET_CODE
