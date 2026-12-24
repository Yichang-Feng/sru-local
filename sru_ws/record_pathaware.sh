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

# 轻量默认：不订阅 15 Hz 全分辨率原始深度（--depth-hz 0），不订阅 /livox/imu（--no-imu）；
# 策略输入所需的 64x40 处理后深度由节点 /path_aware/depth64 以 5 Hz 随 trace 一起录制
# （约 100 KB/s，仍可完整复现策略并校验 VAE embedding）。
# 如果确实要保存全分辨率原始深度，可额外传： --depth-hz 1 （或 2/5/15）
exec python3 "$SCRIPT_DIR/record_session.py" \
  --camera realsense \
  --depth-hz 0 \
  --no-imu \
  --depth-budget-gb 4 \
  "$@"
