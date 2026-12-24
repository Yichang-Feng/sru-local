#!/usr/bin/env bash
# 现场录制 path-aware 导航数据（含逐拍 policy trace、原始深度、轨迹、路径、参数、模型元信息）。
# 用法示例：
#   cd ~/sru-local
#   ./sru_ws/record_pathaware.sh test_run1 --duration 120 --note "blocker near wall"
# 结束后数据在 ~/nav_logs/session_<时间>_test_run1/（latest 符号链接指向同目录）。
set -eo pipefail  # ROS setup.bash is not nounset-safe
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

source /opt/ros/humble/setup.bash
if [ -f "$REPO_ROOT/go2w_nav_ros2_ws/install/setup.bash" ]; then
  source "$REPO_ROOT/go2w_nav_ros2_ws/install/setup.bash"
fi

# 默认每秒 15 帧原始深度（RealSense 15 Hz），这样 trace 的 depth_stamp 能和 raw 深度逐帧精确匹配；
# 5 分钟内约 1 GB。要省盘可传 --depth-hz 5，但回放脚本的深度重编码校验可能匹配不到每拍。
exec python3 "$SCRIPT_DIR/record_session.py" \
  --camera realsense \
  --depth-hz 15 \
  --depth-budget-gb 4 \
  "$@"
