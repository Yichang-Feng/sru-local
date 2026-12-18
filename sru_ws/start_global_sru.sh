#!/usr/bin/env bash
# 启动 SRU “全局路径结合”模式（只启动 SRU 控制器节点）。
#
# 前置：全局规划器、Super-LIO 定位、深度相机与底盘桥由元仓库的其他模块拉起。
# 本脚本不负责启动那些组件，只保证 ROS 2 / 工作空间环境正确并启动控制器。
#
# 用法：
#   ./start_global_sru.sh
#   ./start_global_sru.sh report_failure:=true segment_arrive_threshold:=0.45
#   ./start_global_sru.sh backward_velocity_limit:=0.1   # 后退限速（vx >= -0.1 m/s，默认 0.1；0 关闭）
#   ./start_global_sru.sh --dry-run      # 只打印将要执行的命令

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

if [[ "${1:-}" == "--dry-run" ]]; then
    echo "source $SCRIPT_DIR/setup_sru.bash"
    echo "ros2 launch rl_nav_controller sru_global.launch.py ${*:2}"
    exit 0
fi

# shellcheck source=/dev/null
source "$SCRIPT_DIR/setup_sru.bash"

echo "SRU global mode: /global_path -> /cmd_vel, status -> /local_planner/status"
exec ros2 launch rl_nav_controller sru_global.launch.py "$@"
