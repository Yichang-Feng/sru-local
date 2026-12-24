# path-aware 实机录制与离线复现

## 1. 机载录制（需先更新并重编 path-aware 节点）

```bash
cd ~/sru-local
git pull --rebase origin path-aware-deploy
source /opt/ros/humble/setup.bash
cd ~/sru-local/go2w_nav_ros2_ws
colcon build --packages-select rl_nav_controller --symlink-install
```

启动 `path_aware.launch.py`（默认已发布 `/path_aware/trace`；确认 `trace_topic:=/path_aware/trace`）。
**深度话题要和录制脚本一致**：机载 RealSense 当前实际话题通常是 `/camera/camera/depth/image_rect_raw`，
先 `ros2 topic list | grep depth` 确认；不一致时加 `depth_topic:=<实际深度话题>`。
然后另开终端录制：

```bash
cd ~/sru-local
./sru_ws/record_pathaware.sh blocker_left_wall_run1 --duration 120 --note "blocker near left wall"
# 默认轻量模式：不订阅 15Hz 全分辨率深度、不订阅 IMU，只录轨迹 + 5Hz policy trace + 64x40 depth64；
# 数据写到 ~/nav_logs/session_*_blocker_left_wall_run1/
```

录制内容（`session_meta.json` / `trace/trace_layout.json` 有完整 schema）：

- `trajectory.csv`：5 Hz 机器人位姿/里程计 twist/`/cmd_vel`/`/path_aware/policy_cmd`/状态/路径/深度指针
- `trace/trace.bin` + `trace_layout.json`：每个 5 Hz 策略步的 `obs(2596)`、`h_in/c_in`、`raw_action`、
  低通前/发布后的速度指令、`s_track`、`distance_to_path`、`dist_goal`、`depth_stamp`
- `trace/depth64.bin`：按策略步对齐的 64x40 处理后深度（`/path_aware/depth64`，约 100 KB/s，轻量）
- `depth_raw/*.raw` + `index.csv`：可选的全分辨率原始 RealSense 深度字节；默认关闭（`--depth-hz 0`），
  需要时加 `--depth-hz 1` 才订阅/录制
- `paths/path_XXX.json`：每条 `/global_path` 的点与 `world<-frame` 逆变换
- `controller_params.yaml` / `session_meta.json`：实机节点参数与部署 `policy_meta.json`

## 2. 离线复现（开发机或机载均可，不需要 ROS）

```bash
# 机载（系统 python 的 onnxruntime/cv2 在 ~/.local/lib/sru-local-python）：
source /opt/ros/humble/setup.bash
export PYTHONPATH="$PYTHONPATH:$HOME/.local/lib/sru-local-python"
/usr/bin/python3 ~/sru-local/sru_ws/replay_pathaware.py ~/nav_logs/latest --out /tmp/replay_run1

# 开发机：
~/miniforge3/envs/sru-pathaware/bin/python ~/sru-local/sru_ws/replay_pathaware.py \
  /path/to/session_dir --out /tmp/replay_run1

# 用同一批观测试不同前进限速：
python3 ~/sru-local/sru_ws/replay_pathaware.py ~/nav_logs/latest --max-forward-speed 0.6
```

输出：

- 终端摘要：ONNX 复算 `raw_action` 误差、控制器动作链复算 `cmd_pre_lowpass`/`published_cmd` 误差、
  hidden 连续性、原始深度重编码 embedding 误差；
- `replay/replay_steps.csv`：逐拍记录值/预测值（可画图/筛选失败段）；
- `replay/replay_summary.json`：误差统计、参数、深度校验结果。

若 `raw_action error ~1e-6..1e-4`、`published error ~1e-6..1e-4`，说明模型+观测+动作链已在离线精确复现；
之后可直接改观测/参数/动作整形做反事实对比（例如 `--max-forward-speed`、深度替换等）。
