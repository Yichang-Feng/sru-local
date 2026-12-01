#!/usr/bin/env bash
# ==============================================================================
# stop_nav.sh —— 停止 start_nav.sh 启动的前置节点（默认不含 path-aware SRU）
#
# 顺序：先发布 /motion_enabled=false、/startNavi=false 和零速度，再结束 tmux 会话，
#       最后按进程名清理残留（桥、雷达、Super-LIO、相机、TF、RViz）。
#
# 用法：
#   ./stop_nav.sh                 # 停前置节点；path-aware SRU 继续运行
#   ./stop_nav.sh --with-sru      # 连同 rl_nav_controller（含 path-aware）一起停
#   ./stop_nav.sh --dry-run       # 只打印将要执行的命令
#   ./stop_nav.sh --session nav   # 指定 tmux 会话名
# ==============================================================================

SESSION="${SESSION:-nav}"
ROS_SETUP="${ROS_SETUP:-/opt/ros/humble/setup.bash}"
WITH_SRU=false
DRY_RUN=false

usage() {
    awk 'NR > 1 { if ($0 !~ /^#/) exit; sub(/^# ?/, ""); print }' "$0"
}

while [ $# -gt 0 ]; do
    case "$1" in
        --with-sru|--all) WITH_SRU=true ;;
        --session)        SESSION="$2"; shift ;;
        --dry-run)        DRY_RUN=true ;;
        -h|--help)        usage; exit 0 ;;
        *) echo "未知参数：$1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done

run() {
    if $DRY_RUN; then
        printf '  %s\n' "$*"
    else
        eval "$@"
    fi
}

# 让 ros2 topic pub 可用；ROS 环境不存在时下面的发布会被 timeout 跳过。
if [ -f "$ROS_SETUP" ] && ! $DRY_RUN; then
    # shellcheck disable=SC1090
    source "$ROS_SETUP"
fi

echo "========================================"
echo "停止前置节点（tmux 会话：$SESSION）"
echo "  path-aware SRU：$($WITH_SRU && echo '一并停止' || echo '保持运行（用 --with-sru 一起停）')"
$DRY_RUN && echo "  （dry-run：只打印，不执行）"
echo "========================================"

# 1) 安全停车（尽力而为；桥在就生效，桥不在就跳过）
run "timeout 2 ros2 topic pub /motion_enabled std_msgs/msg/Bool '{data: false}' --once >/dev/null 2>&1 || true"
run "timeout 2 ros2 topic pub /startNavi std_msgs/msg/Bool '{data: false}' --once >/dev/null 2>&1 || true"
run "timeout 2 ros2 topic pub /cmd_vel geometry_msgs/msg/Twist '{linear: {x: 0.0, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.0}}' --once >/dev/null 2>&1 || true"

# 2) 结束 tmux 会话（start_nav.sh 的所有 pane 都在里面）
if command -v tmux >/dev/null 2>&1; then
    run "tmux has-session -t '=$SESSION' 2>/dev/null && tmux kill-session -t '=$SESSION' || true"
fi

# 3) 清理可能逃出 tmux 会话的残留进程（不含 SRU）
for pattern in \
    "go2w_bridge" \
    "unitree_bridge" \
    "cmd_vel_bridge" \
    "wireless_controller" \
    "livox_ros_driver2_node" \
    "map_localization_node" \
    "relocation_node" \
    "realsense2_camera" \
    "zed_wrapper" \
    "static_transform_publisher.*camera_link" \
    "static_transform_publisher.*zed_camera_link" \
    "static_transform_publisher.*map.*world" \
    "rviz2"
do
    run "pkill -9 -f '$pattern' 2>/dev/null || true"
done

# 4) 可选：连同 rl_nav_controller（旧节点与 path-aware 节点都匹配）
if $WITH_SRU; then
    run "pkill -9 -f 'rl_nav_controller' 2>/dev/null || true"
fi

if $DRY_RUN; then
    echo "dry-run 结束。"
else
    echo "[✓] 前置节点已停止。"
    if ! $WITH_SRU; then
        echo "    path-aware SRU 仍在运行；需要一起停请加 --with-sru。"
    fi
fi
