#!/usr/bin/env bash
# ==============================================================================
# start_nav.sh —— 启动「除 path-aware SRU 之外」的全部机载节点
#
# 组件（tmux 分屏，各自一个 pane）：
#   [1] 底盘桥：go2w_bridge（存在时）或 unitree_bridge
#   [2] Livox MID-360 雷达驱动
#   [3] Super-LIO 定位（map_localization.py，缺失时回退 relocation.py）
#   [4] global_planner（发布 /global_path 与 /global_planner/raw_map；--no-global-planner 关闭）
#   [5] 深度相机：Intel RealSense（默认）或 ZED（--zed / --zed-model zedx）
#   [6] 相机静态 TF（可关）
#   [7] 可选 map -> world 静态 TF（--map-tf）
#
# 本脚本**不启动任何 rl_nav_controller**。启动完成后会打印 path-aware SRU 的单独启动命令。
#
# 用法：
#   ./start_nav.sh                     # 启动全部前置节点并 attach
#   ./start_nav.sh --dry-run           # 只打印将要执行的命令
#   ./start_nav.sh --stop              # 结束 tmux 会话
#   ./start_nav.sh --zed --zed-model zedx
#   ./start_nav.sh --rviz              # Super-LIO 自带 RViz（LIO_RVIZ=true）
#   ./start_nav.sh --no-bridge --no-camera
#   NO_ATTACH=true ./start_nav.sh      # 只建会话不 attach
#
# 环境变量覆盖（示例）：
#   NAV_WS=~/go2w_nav_ros2_ws       桥 + Super-LIO 所在工作空间（没有则退回 ~/agile_nav_ws）
#   DRIVER_WS=~/bridge_ws           livox / zed / realsense 驱动工作空间（没有则退回 NAV_WS）
#   STACK_WS=~/go2w_nav_ros2_ws     机载版 super_lio 工作空间（LIO_WS 可单独覆盖）
#   MAP_DIR=~/localization/loc_map  传给 map_localization.py 的地图目录
#   PCD_FILE=~/go2w_nav_ros2_ws/src/global_planner/map/trav_map.pcd   全局规划地图
#   CAMERA_TF_XYZ="0.34 0 0.25"     相机安装位置（默认按相机类型给）
#   SESSION=nav                     tmux 会话名
#
# 脚本可以放在 <repo>/sru_ws/ 下，也可以放在 <repo>/ 根目录；会自行推导仓库根。
# ==============================================================================
set -euo pipefail

# ============================ 配置 ============================
SESSION="${SESSION:-nav}"
ROS_SETUP="${ROS_SETUP:-/opt/ros/humble/setup.bash}"

# 工作空间自动选择：优先机器狗实际的 ~/go2w_nav_ros2_ws（完整 meta 工作空间，含
# go2w_bridge / Super-LIO-ros2 / global_planner / task_manager 等），没有时才退回 ~/agile_nav_ws。
# 显式给环境变量时一律以显式值为准。
_pick_ws() {
    local explicit="${1:-}"
    shift
    if [ -n "$explicit" ]; then
        printf '%s\n' "$explicit"
        return 0
    fi
    local ws
    for ws in "$@"; do
        if [ -f "$ws/install/setup.bash" ]; then
            printf '%s\n' "$ws"
            return 0
        fi
    done
    if [ $# -gt 0 ]; then
        printf '%s\n' "$1"
    fi
    return 0
}

NAV_WS="$(_pick_ws "${NAV_WS:-}" "$HOME/go2w_nav_ros2_ws" "$HOME/agile_nav_ws")"
STACK_WS="$(_pick_ws "${STACK_WS:-}" "$HOME/go2w_nav_ros2_ws" "$HOME/agile_nav_ws")"
# 驱动（livox / zed / realsense）常在 bridge_ws；没有就退回主工作空间（apt 驱动无需 source）。
DRIVER_WS="$(_pick_ws "${DRIVER_WS:-}" "$HOME/bridge_ws" "$NAV_WS")"
UNITREE_SETUP="${UNITREE_SETUP:-$HOME/unitree_ros2/setup.sh}"

LIO_WS="$(_pick_ws "${LIO_WS:-}" "$STACK_WS" "$HOME/go2w_nav_ros2_ws" "$HOME/agile_nav_ws")"
LIO_LAUNCH="${LIO_LAUNCH:-map_localization.py}"
MAP_DIR="${MAP_DIR:-}"
LIO_RVIZ="${LIO_RVIZ:-false}"

ENABLE_BRIDGE="${ENABLE_BRIDGE:-true}"
ENABLE_LOCALIZATION="${ENABLE_LOCALIZATION:-true}"
ENABLE_GLOBAL_PLANNER="${ENABLE_GLOBAL_PLANNER:-true}"
ENABLE_CAMERA="${ENABLE_CAMERA:-true}"
ENABLE_MAP_TF="${ENABLE_MAP_TF:-false}"

CAMERA_TYPE="${CAMERA_TYPE:-realsense}"
CAMERA_WS="${CAMERA_WS:-}"
CAMERA_TF="${CAMERA_TF:-true}"
CAMERA_TF_XYZ="${CAMERA_TF_XYZ:-}"
ZED_MODEL="${ZED_MODEL:-zed2i}"

DRY_RUN=false
STOP=false
NO_ATTACH="${NO_ATTACH:-false}"
# ==============================================================

usage() {
    awk 'NR > 1 { if ($0 !~ /^#/) exit; sub(/^# ?/, ""); print }' "$0"
}

while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run)         DRY_RUN=true ;;
        --stop)            STOP=true ;;
        --no-bridge)       ENABLE_BRIDGE=false ;;
        --no-localization) ENABLE_LOCALIZATION=false ;;
        --no-global-planner) ENABLE_GLOBAL_PLANNER=false ;;
        --no-camera)       ENABLE_CAMERA=false ;;
        --no-tf)           CAMERA_TF=false ;;
        --map-tf)          ENABLE_MAP_TF=true ;;
        --rviz)            LIO_RVIZ=true ;;
        --zed)             CAMERA_TYPE=zed ;;
        --zed2i)           CAMERA_TYPE=zed; ZED_MODEL=zed2i ;;
        --zedx)            CAMERA_TYPE=zed; ZED_MODEL=zedx ;;
        --realsense|--d435|--d435i) CAMERA_TYPE=realsense ;;
        --zed-model)       CAMERA_TYPE=zed; ZED_MODEL="$2"; shift ;;
        --camera-ws)       CAMERA_WS="$2"; shift ;;
        --session)         SESSION="$2"; shift ;;
        --no-attach)       NO_ATTACH=true ;;
        -h|--help)         usage; exit 0 ;;
        *) echo "未知参数：$1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done

# ============================ 路径推导 ============================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-}"
if [ -z "$REPO_ROOT" ]; then
    for candidate in "$SCRIPT_DIR" "$SCRIPT_DIR/.."; do
        if [ -d "$candidate/go2w_nav_ros2_ws" ]; then
            REPO_ROOT="$(cd "$candidate" && pwd)"
            break
        fi
    done
fi

q() { printf '%q' "$1"; }

is_true() {
    case "${1,,}" in
        1|true|yes|on) return 0 ;;
        *) return 1 ;;
    esac
}

source_if_exists() {
    printf 'if [ -f %s ]; then source %s; fi' "$(q "$1")" "$(q "$1")"
}

env_prefix() {
    local ws="$1" extra="${2:-}"
    local parts=("$(source_if_exists "$ROS_SETUP")")
    [ -n "$extra" ] && parts+=("$(source_if_exists "$extra")")
    parts+=("source $(q "$ws")/install/setup.bash")
    local out="" p
    for p in "${parts[@]}"; do
        out="${out:+$out; }$p"
    done
    echo "$out"
}

attach_session() {
    if is_true "$NO_ATTACH"; then
        return 0
    fi
    if [ -z "${TMUX:-}" ]; then
        exec tmux attach-session -t "$SESSION"
    else
        exec tmux switch-client -t "$SESSION"
    fi
}

# path-aware SRU 的单独启动提示：优先仓库里的 setup_sru.bash，其次已编译的主工作空间。
print_sru_hint() {
    echo "path-aware SRU 请另开终端单独启动："
    if [ -n "$REPO_ROOT" ] && [ -f "$REPO_ROOT/sru_ws/setup_sru.bash" ]; then
        echo "  source $REPO_ROOT/sru_ws/setup_sru.bash"
    elif [ -f "$NAV_WS/install/setup.bash" ]; then
        echo "  source $NAV_WS/install/setup.bash"
    else
        echo "  source <已编译 rl_nav_controller 的工作空间>/install/setup.bash"
    fi
    echo "  ros2 launch rl_nav_controller path_aware.launch.py depth_topic:=$DEPTH_TOPIC"
    echo "  深度话题：$DEPTH_TOPIC    里程计：/lio/robo/odom"
}

# ============================ --stop ============================
if $STOP; then
    if tmux has-session -t "=$SESSION" 2>/dev/null; then
        tmux kill-session -t "=$SESSION"
        echo "已结束 tmux 会话：$SESSION"
    else
        echo "没有运行中的会话：$SESSION"
    fi
    exit 0
fi

# ============================ 相机参数 ============================
case "$CAMERA_TYPE" in
    realsense)
        DEPTH_TOPIC="/camera/depth/image_rect_raw"
        CAMERA_TF_XYZ="${CAMERA_TF_XYZ:-0.34 0.0 0.25}"
        ;;
    zed)
        DEPTH_TOPIC="/zed/zed_node/depth/depth_registered"
        CAMERA_TF_XYZ="${CAMERA_TF_XYZ:-0.257 0.0 0.28}"
        ;;
    *)
        echo "未知相机类型：$CAMERA_TYPE（realsense | zed）" >&2
        exit 2
        ;;
esac

find_first() {
    local f
    for f in "$@"; do
        [ -f "$f" ] && { printf '%s\n' "$f"; return 0; }
    done
    return 1
}

# 相机覆盖配置：优先用仓库 sru_ws/ 或部署包 config/ 里的那份，找不到就生成到 /tmp
if [ "$CAMERA_TYPE" = "realsense" ]; then
    CAMERA_OVERRIDE="$(find_first \
        "$SCRIPT_DIR/realsense_nav_override.yaml" \
        "$SCRIPT_DIR/../config/realsense_nav_override.yaml" \
        "${REPO_ROOT:+$REPO_ROOT/sru_ws/realsense_nav_override.yaml}" \
        "$HOME/sru_ws/realsense_nav_override.yaml" \
        "$HOME/bridge_ws/realsense_nav_override.yaml" 2>/dev/null || true)"
    if [ -z "$CAMERA_OVERRIDE" ]; then
        CAMERA_OVERRIDE="/tmp/realsense_nav_override.yaml"
        cat <<'EOF' > "$CAMERA_OVERRIDE"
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
    CAMERA_OVERRIDE="$(find_first \
        "$SCRIPT_DIR/zed_nav_override.yaml" \
        "$SCRIPT_DIR/../config/zed_nav_override.yaml" \
        "${REPO_ROOT:+$REPO_ROOT/sru_ws/zed_nav_override.yaml}" \
        "$HOME/sru_ws/zed_nav_override.yaml" \
        "$HOME/bridge_ws/zed_nav_override.yaml" 2>/dev/null || true)"
    if [ -z "$CAMERA_OVERRIDE" ]; then
        CAMERA_OVERRIDE="/tmp/zed_nav_override.yaml"
        cat <<'EOF' > "$CAMERA_OVERRIDE"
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

# ============================ 前置检查 ============================
command -v tmux >/dev/null || { echo "错误：未安装 tmux" >&2; exit 1; }
[ -f "$ROS_SETUP" ] || { echo "错误：ROS 2 环境不存在：$ROS_SETUP" >&2; exit 1; }

declare -A CHECKED_WS=()
warn_ws() {
    local ws="$1"
    [ -n "${CHECKED_WS[$ws]:-}" ] && return 0
    CHECKED_WS[$ws]=1
    [ -f "$ws/install/setup.bash" ] || \
        echo "提示：$ws/install/setup.bash 不存在（工作空间未编译，或请用环境变量覆盖路径）" >&2
}

is_true "$ENABLE_BRIDGE" && warn_ws "$NAV_WS"
is_true "$ENABLE_LOCALIZATION" && { warn_ws "$DRIVER_WS"; warn_ws "$LIO_WS"; }
if is_true "$ENABLE_CAMERA" && [ -n "$CAMERA_WS" ]; then warn_ws "$CAMERA_WS"; fi

# ============================ 组装启动项 ============================
NAMES=()
CMDS=()
DELAYS=()

add_node() {
    NAMES+=("$1")
    CMDS+=("$2")
    DELAYS+=("$3")
}

if is_true "$ENABLE_BRIDGE"; then
    bridge_cmd='if ros2 pkg prefix go2w_bridge >/dev/null 2>&1; then ros2 launch go2w_bridge go2w_bridge.launch.py; else ros2 launch unitree_bridge unitree_bridge.launch.py; fi'
    add_node "bridge" "$(env_prefix "$NAV_WS" "$UNITREE_SETUP") && $bridge_cmd" 3
fi

if is_true "$ENABLE_LOCALIZATION"; then
    add_node "Livox MID-360" \
        "$(env_prefix "$DRIVER_WS") && ros2 launch livox_ros_driver2 msg_MID360_launch.py" 3

    lio_cmd="if ros2 launch super_lio $LIO_LAUNCH --show-args >/dev/null 2>&1; then ros2 launch super_lio $LIO_LAUNCH"
    [ -n "$MAP_DIR" ] && lio_cmd+=" map_dir:=$(q "$MAP_DIR")"
    is_true "$LIO_RVIZ" && lio_cmd+=" rviz:=true"
    lio_cmd+="; else ros2 launch super_lio relocation.py; fi"
    add_node "Super-LIO" "$(env_prefix "$LIO_WS") && $lio_cmd" 3
fi

if is_true "$ENABLE_GLOBAL_PLANNER"; then
    # 发布 /global_path（path-aware 节点的输入）和 /global_planner/raw_map（test.rviz 里的地图点云）。
    # 地图默认路径在 global_planner.launch.py 里是 ~/go2w_nav_ros2_ws/src/global_planner/map/trav_map.pcd；
    # 换地图用 PCD_FILE 覆盖。
    gp_cmd="ros2 launch global_planner global_planner.launch.py"
    [ -n "${PCD_FILE:-}" ] && gp_cmd+=" pcd_file:=$(q "$PCD_FILE")"
    add_node "global_planner" "$(env_prefix "$NAV_WS") && $gp_cmd" 2
fi

if is_true "$ENABLE_CAMERA"; then
    cam_prefix="$(source_if_exists "$ROS_SETUP")"
    [ -n "$CAMERA_WS" ] && cam_prefix+="; source $(q "$CAMERA_WS")/install/setup.bash"

    if [ "$CAMERA_TYPE" = "realsense" ]; then
        cam_cmd="ros2 launch realsense2_camera rs_launch.py"
        cam_cmd+=" config_file:=$(q "$CAMERA_OVERRIDE")"
        cam_cmd+=" depth_module.profile:=640x480x15 rgb_camera.profile:=640x480x15"
        cam_cmd+=" align_depth.enable:=false pointcloud.enable:=false clip_distance:=-1.0"
        cam_cmd+=" filters:=spatial,temporal,hole_filling"
        add_node "RealSense" "$cam_prefix && $cam_cmd" 5
    else
        cam_cmd="ros2 launch zed_wrapper zed_camera.launch.py camera_model:=$ZED_MODEL"
        cam_cmd+=" ros_params_override_path:=$(q "$CAMERA_OVERRIDE")"
        add_node "ZED ($ZED_MODEL)" "$cam_prefix && $cam_cmd" 5
    fi

    if is_true "$CAMERA_TF"; then
        tf_target="camera_link"
        [ "$CAMERA_TYPE" = "zed" ] && tf_target="zed_camera_link"
        add_node "camera TF" \
            "$(source_if_exists "$ROS_SETUP") && ros2 run tf2_ros static_transform_publisher $CAMERA_TF_XYZ 0.0 0.0 0.0 base_link $tf_target" 1
    fi
fi

if is_true "$ENABLE_MAP_TF"; then
    add_node "map->world TF" \
        "$(source_if_exists "$ROS_SETUP") && ros2 run tf2_ros static_transform_publisher 0.0 0.0 0.0 0.0 0.0 0.0 map world" 1
fi

if [ "${#NAMES[@]}" -eq 0 ]; then
    echo "没有启用任何节点（--no-* 全开了？）" >&2
    exit 1
fi

# ============================ 干跑 ============================
if $DRY_RUN; then
    echo "会话：$SESSION"
    for i in "${!NAMES[@]}"; do
        printf '[%d/%d] %-14s %s\n' "$((i + 1))" "${#NAMES[@]}" "${NAMES[$i]}" "${CMDS[$i]}"
    done
    echo
    print_sru_hint
    exit 0
fi

# ============================ 已存在会话 ============================
if tmux has-session -t "=$SESSION" 2>/dev/null; then
    echo "导航系统已经在运行：$SESSION"
    attach_session
    exit 0
fi

# ============================ 创建 tmux 会话 ============================
tmux new-session -d -s "$SESSION" -n nav -x 200 -y 50
tmux set-option -t "$SESSION" mouse on
tmux set-option -t "$SESSION" pane-border-status top
tmux set-option -t "$SESSION" pane-border-format ' #{pane_title} '
tmux set-option -t "$SESSION" remain-on-exit on

PANES=()
FIRST_PANE=$(tmux display-message -p -t "$SESSION:0.0" '#{pane_id}')
PANES+=("$FIRST_PANE")

for ((i = 1; i < ${#NAMES[@]}; i++)); do
    NEW_PANE=$(tmux split-window -t "$SESSION:0" -P -F '#{pane_id}')
    PANES+=("$NEW_PANE")
    tmux select-layout -t "$SESSION:0" tiled >/dev/null
done

if [ "${#NAMES[@]}" -gt 1 ]; then
    tmux select-layout -t "$SESSION:0" tiled >/dev/null
fi

for i in "${!NAMES[@]}"; do
    echo "[$((i + 1))/${#NAMES[@]}] 启动 ${NAMES[$i]}"
    tmux select-pane -t "${PANES[$i]}" -T "${NAMES[$i]}"
    tmux send-keys -t "${PANES[$i]}" "${CMDS[$i]}" C-m
    delay="${DELAYS[$i]}"
    if [ "$delay" -gt 0 ] && [ "$i" -lt $((${#NAMES[@]} - 1)) ]; then
        sleep "$delay"
    fi
done

tmux select-pane -t "${PANES[0]}"

echo
echo "========================================"
echo "已启动前置节点（不含 SRU）：$SESSION"
echo "  查看：tmux attach -t $SESSION"
echo "  停止：$0 --stop    （或同目录 ./stop_nav.sh；--with-sru 连 SRU 一起停）"
echo
print_sru_hint
echo "========================================"

attach_session
