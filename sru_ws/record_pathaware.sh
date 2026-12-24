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

# 直接录制原始 RealSense 深度，但限频到 1 Hz（~0.6 MB/s，原 15 Hz 为 ~9 MB/s）；
# 不订阅 /livox/imu（--no-imu）；策略逐拍 trace 仍为 5 Hz Float64（~145 KB/s，不依赖深度图像）。
# 想更省可加 --depth-hz 0.5；无订阅时节点不发布 trace。
exec python3 "$SCRIPT_DIR/record_session.py" \
  --camera realsense \
  --depth-hz 1 \
  --no-imu \
  --depth-budget-gb 4 \
  "$@"
