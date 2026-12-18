# RL Navigation Controller

[![Paper](https://img.shields.io/badge/IJRR-2025-blue)](https://journals.sagepub.com/home/ijr)
[![Website](https://img.shields.io/badge/Project-Website-green)](https://michaelfyang.github.io/sru-project-website/)

> **📌 Important Note**: This repository contains the **high-level navigation controller** for autonomous robot navigation with learning-based vision policies. This is part of the [SRU Navigation Project](https://michaelfyang.github.io/sru-project-website/) for real robot deployment.

## About This Repository

This repository provides the **learned navigation policy controller** that enables autonomous navigation using depth perception and reinforcement learning. The controller integrates with the quadrupedal robot's locomotion system to provide goal-directed navigation with waypoint recording and smart joystick control.

**Scope of this repository:**

- ✅ ONNX Runtime-based navigation policy with depth preprocessing (VAE)
- ✅ ROS 2 integration with real-time inference at 5 Hz
- ✅ Multi-modal control: autonomous, smart joystick, waypoint playback
- ✅ Real-time visualization markers for debugging (RViz2)
- ✅ Hardware/simulation compatibility with unified interface
- ✅ Joystick integration for teleoperation and goal setting
- ✅ **No PyTorch dependency at runtime** - lightweight deployment

**Not included in this repository:**

- ❌ Low-level locomotion control (see b2w_sim repository)
- ❌ Policy training infrastructure (see project website)
- ❌ Depth perception training and VAE models (see sru-depth-pretraining)
- ❌ Hardware drivers for ZedX camera and localization

For the **complete navigation system** and **simulation environment**, please refer to the related repositories on the [project website](https://michaelfyang.github.io/sru-project-website/).

### Related Repositories

- [sru-pytorch-spatial-learning](https://github.com/michaelfyang/sru-pytorch-spatial-learning) - Core SRU architecture
- [sru-depth-pretraining](https://github.com/michaelfyang/sru-depth-pretraining) - Depth perception pretraining
- [b2w_sim](../b2w_sim/) - Quadrupedal robot locomotion simulation
- [SRU Project Website](https://michaelfyang.github.io/sru-project-website/) - Complete system overview

## Package Structure

```
rl_nav_controller/
├── rl_nav_controller/
│   ├── rl_nav_controller.py    # Main navigation node (ONNX Runtime)
│   ├── utils.py                # Geometric transforms (NumPy-based)
│   ├── constants.py            # Configuration parameters
│   ├── visualization.py        # RViz marker management
│   └── waypoint_manager.py     # Waypoint recording/playback
│
├── launch/
│   └── rl_nav_controller.launch.py  # Launch with sim/hardware modes
│
├── deployment_policies/
│   ├── vae_encoder.onnx        # Depth encoder (ONNX format)
│   └── nav_policy.onnx         # Navigation policy (ONNX format)
│
├── scripts/
│   └── test_onnx_inference.py  # Test script for verifying ONNX models
│
└── package.xml / setup.py      # ROS 2 package configuration
```

## Installation

### Prerequisites

- **ROS 2 Jazzy** (or compatible distribution)
- **Python 3.10+**
- **ZedX Camera** (for hardware deployment)
- **DLIO Localization** system (odometry provider)

### Step 1: Install Runtime Dependencies

Choose the appropriate ONNX Runtime package based on your hardware:

#### For CPU-only Deployment (Jetson, ARM, or no GPU)

```bash
pip install numpy scipy opencv-python onnxruntime
```

#### For GPU Deployment (NVIDIA CUDA)

```bash
pip install numpy scipy opencv-python onnxruntime-gpu
```

**Note:** ONNX Runtime automatically detects CUDA availability. If GPU is available, it will use CUDA; otherwise, it falls back to CPU.

#### Verify Installation

```bash
python -c "import onnxruntime as ort; print('Providers:', ort.get_available_providers())"
```

Expected output:
- **With GPU**: `['CUDAExecutionProvider', 'CPUExecutionProvider']`
- **CPU only**: `['CPUExecutionProvider']`

### Step 2: Build ROS 2 Package

```bash
# Navigate to workspace
cd ~/sru_ws

# Build package
colcon build --packages-select rl_nav_controller --cmake-args -DCMAKE_BUILD_TYPE=Release

# Source workspace
source install/setup.bash
```

## Quick Start

### Launch Navigation Controller

**For real hardware:**
```bash
source /opt/ros/jazzy/setup.bash
source ~/sru_ws/install/setup.bash
ros2 launch rl_nav_controller rl_nav_controller.launch.py
```

**For simulation:**
```bash
ros2 launch rl_nav_controller rl_nav_controller.launch.py sim:=true
```

**With ZED camera:**
```bash
ros2 launch rl_nav_controller rl_nav_controller.launch.py launch_zed:=true
```

### Verify Inference Device

When the node starts, you should see one of:
- `Using device: CUDA (ONNX Runtime)` - GPU acceleration active
- `Using device: CPU (ONNX Runtime)` - CPU inference (still fast enough for 5 Hz)

### Send Navigation Goal

```bash
ros2 topic pub /goal_pose geometry_msgs/PoseStamped "{
  header: {frame_id: 'odom'},
  pose: {position: {x: 5.0, y: 2.0, z: 0.0}}
}"
```

#### VLN base-frame goals (optional)

The same `/goal_pose` topic also accepts goals relative to the robot base frame,
intended for an upstream VLN module. Set `frame_id: 'base_link'` (or start the
node with `-p goal_frame_mode:=base`). Each point is transformed into the world
frame at receipt time and followed until the robot is within
`base_goal_arrive_threshold` (default 0.10 m); the next point restarts
navigation. There is no deduplication, so VLN may refine a point near the
previous one. An optional stale-stream watchdog (`goal_stream_timeout`, default
0 = off) can brake the robot if the upstream stops publishing unexpectedly.

When the upstream VLN performs the arrival check itself, start with
`goal_arrive_mode:=external`: the controller then skips its own
`base_goal_arrive_threshold` check and never declares arrival for base-frame
goals. It keeps following the latest published point; the upstream stops the
chassis through `/motion_enabled=false` when it decides the goal is reached.
Both the launch file and the standalone script expose the option:

```bash
ros2 launch rl_nav_controller sru_local.launch.py goal_arrive_mode:=external
./sru_ws/start_local_sru.sh --external-arrive   # run from the repository root
```

Base-frame points closer than `near_goal_align_radius` (default 0.15 m) are
handled as turn commands: the policy is bypassed and only yaw is published, so
the robot rotates in place and never translates. The heading comes from the
message orientation when present, otherwise from the direction of the point.
The same switch also happens from the current robot-to-target distance, so a
one-shot point published from 1 m away still turns in place once the robot
gets within the radius. Alignment leaves the mode only above
`near_goal_align_exit_radius` (default 0.20 m), providing hysteresis for the
2~5 Hz stream. After convergence the alignment is released: the node holds
zero velocity and stops correcting the heading, so a manual joystick rotation
is not fought; only a clearly different target heading (beyond
`near_goal_align_update_deadband`) re-arms it. The policy has no stop-at-goal
behaviour, so without this gate it oscillates back and forth around close
targets. All `near_goal_align_*` parameters can be changed live with
`ros2 param set`, which is useful when tuning the smallest workable entry
radius. When only the enter radius is changed, the exit radius is
automatically tightened to enter + 0.10 m (unless an explicit exit radius is
set in the same request), so an already latched alignment does not keep
holding beyond the new threshold. Disable the feature with
`near_goal_align_enable:=false`.

A soft-start limiter caps speed-up of the model command (default 1.0 m/s²
longitudinal, 0.6 m/s² lateral), so leaving an in-place turn or starting from
a stop does not jump to full speed in one 5 Hz cycle. Deceleration, reversing
and braking bypass the limiter and stay immediate. Tune it live with
`soft_start_linear_accel` / `soft_start_lateral_accel`, or disable it with
`soft_start_enable:=false`.

Policy output shaping (single-point defaults selected by the 2026-12-14
real-robot 3 m A/B tests, "B6"): `lateral_velocity_scale=0.2` scales the
policy `vy`, and `angular_velocity_scale=0.3` scales `wz` before the existing
low-pass. Relative to the historical 0.6 / 1.0 defaults this reduced lateral
RMS by ~42%, robot yaw range by ~41%, actual yaw-rate RMS by ~52%, peak by
~53% and yaw acceleration by ~46%, at the cost of ~0.3 s longer arrival and
slower turns (obstacle avoidance still works). Optional hard limits
`lateral_velocity_limit` (m/s) and `angular_velocity_limit` (rad/s) default
to 0 (disabled); they are applied after the low-pass/soft-start and before
joystick mixing. `backward_velocity_limit` (positive magnitude, m/s) defaults
to 0.1 and clamps reverse `vx` to `-0.1 m/s` (forward motion is not limited;
0 disables): the depth camera cannot see behind or sideways, so reverse motion
is blind and is kept slow to soften collisions in tight spaces. All five
parameters can be changed live with
`ros2 param set /navigation_policy_node <name> <value>`; pass
`--lateral-velocity-scale 0.6 --angular-velocity-scale 1.0` to
`start_local_sru.sh` to reproduce the historical baseline.

```bash
ros2 topic pub /goal_pose geometry_msgs/PoseStamped "{
  header: {frame_id: 'base_link'},
  pose: {position: {x: 1.2, y: 0.0, z: 0.0}}
}" --rate 5
```

Start the standalone SRU system from the repository root with
`./sru_ws/start_local_sru.sh --vln` (forces base-frame mode and disables RViz).
Full interface and tuning guide:
[VLN_BASE_FRAME_GOALS.md](../../../../docs/VLN_BASE_FRAME_GOALS.md).

## System Architecture

### Data Flow

```
Depth Camera (640×400) → VAE Encoder → Navigation Policy → Velocity Commands
    ↓                        ↓                  ↓                ↓
32FC1 Image            40×64 latent        3D output      /nav_vel topic
                                         [vx, vy, ωz]

Policy Input (2576-dim):
  ├─ State (16 dims):
  │   ├─ Linear velocity: 3 dims
  │   ├─ Angular velocity: 3 dims
  │   ├─ Gravity vector: 3 dims
  │   ├─ Last action: 3 dims
  │   └─ Target position: 4 dims (normalized + log distance)
  └─ Depth embedding: 2560 dims (VAE encoder output)
```

### Key Topics

**Subscribed:**
- `/dlio/odom_node/odom` (nav_msgs/Odometry) - Robot localization
- `/zed/zed_node/depth/depth_registered` (sensor_msgs/Image) - Depth input
- `/rsl_joy` (sensor_msgs/Joy) - Joystick commands
- `/goal_pose` (geometry_msgs/PoseStamped) - Navigation goals

**Published:**
- `/path_manager/path_manager_ros/nav_vel` (geometry_msgs/Twist) - Velocity commands
- `/walle_nav/robot_base_vel` (geometry_msgs/Twist) - Base frame velocity
- `/vis/*` (visualization_msgs/Marker) - Debug markers for RViz2

## Control Modes

### 1. Autonomous Navigation
Publish goal poses to `/goal_pose` for autonomous navigation.

### 2. Smart Joystick Mode
- **Enable**: Push axis 5 down (< -0.5)
- **Control**: Move joystick to set goal direction (5 m scale)
- **Update rate**: 5 Hz with low-pass filtering

### 3. Waypoint Recording & Playback
- **Button 6**: Record current position as waypoint
- **Button 4**: Remove last waypoint
- **Button 1**: Trigger waypoint sequence (forward → reverse)
- **Button 9**: Abort current goal

### 4. Direct Teleoperation
Manual control via joystick axes (axis 1/0/2 for linear/angular motion).

## Joystick Control Reference

This section provides detailed joystick control instructions for the RSL joystick (`/rsl_joy` topic).

### Joystick Axes

| Axis | Function | Description |
|------|----------|-------------|
| **Axis 0** | Linear Y | Left/right strafing (direct teleoperation mode) |
| **Axis 1** | Linear X | Forward/backward motion (direct teleoperation mode) |
| **Axis 2** | Angular Z | Rotation left/right (direct teleoperation mode) |
| **Axis 3** | Linear Z | Up/down for smart joystick goal height |
| **Axis 4** | Velocity Ratio | Controls navigation speed: `ratio = (1 + axis_value)`. Push forward for full speed |
| **Axis 5** | Smart Joystick Toggle | Push down (< -0.5) to enable smart joystick mode |

### Joystick Buttons

| Button | Function | Description |
|--------|----------|-------------|
| **Button 0** | Move Goal Down | Decrease moving goal Z position |
| **Button 1** | Trigger Waypoints | Start waypoint sequence playback (home → inversed) |
| **Button 2** | Reset Hidden State | Force reset of the policy's recurrent hidden state |
| **Button 3** | Move Goal Up | Increase moving goal Z position |
| **Button 4** | Clear Waypoint | Remove the last recorded waypoint |
| **Button 6** | Record Waypoint | Save current robot position as a waypoint |
| **Button 9** | **Abort Goal** | **Emergency stop** - Cancel current navigation goal immediately |
| **Button 10** | Send Moving Goal | Publish the accumulated moving goal delta as a navigation target |
| **Button 11** | Move Goal Forward | Increase moving goal X position (forward) |
| **Button 12** | Move Goal Backward | Decrease moving goal X position (backward) |
| **Button 13** | Move Goal Left | Increase moving goal Y position (left) |
| **Button 14** | Move Goal Right | Decrease moving goal Y position (right) |

### Control Mode Details

#### Direct Teleoperation (Default)
When smart joystick mode is disabled (axis 5 > -0.5), use the joystick axes for direct velocity control:
- **Left stick**: Forward/backward (axis 1) and left/right strafe (axis 0)
- **Right stick**: Rotation (axis 2)
- Joystick inputs are added directly to any policy commands

#### Smart Joystick Mode
When enabled (axis 5 < -0.5):
1. Current navigation goal is automatically aborted
2. Joystick axes set a goal position relative to the robot (5 m scale)
3. Goal is updated at 5 Hz with low-pass filtering for smooth control
4. Robot uses the learned policy to navigate toward the joystick-defined goal
5. Releasing axis 5 exits smart mode and aborts the smart joystick goal

#### Moving Goal System
Use buttons 0, 3, 11-14 to incrementally build a goal offset in robot frame:
- Press direction buttons to accumulate offsets (0.2 m per press)
- Press **Button 10** to send the accumulated goal as a navigation target
- Goal is automatically transformed to world frame and published

#### Waypoint Recording & Playback
1. **Record waypoints**: Navigate to desired positions and press **Button 6** at each location
2. **Remove mistakes**: Press **Button 4** to remove the last recorded waypoint
3. **Start playback**: Press **Button 1** to begin autonomous waypoint sequence
   - First plays "home" waypoints in recorded order
   - Then plays "inversed" waypoints in reverse order
4. **Abort anytime**: Press **Button 9** to stop and cancel current goal

### Safety Features

| Feature | Description |
|---------|-------------|
| **Emergency Stop (Button 9)** | Immediately cancels current navigation goal. Robot stops policy-based motion but joystick override still works |
| **Velocity Ratio (Axis 4)** | Scales policy output velocity. Set to 0 (axis at -1) for policy pause while maintaining joystick control |
| **Joystick Timeout** | If no joystick message received for 15 seconds, velocity ratio drops to 0 and robot stops |
| **Goal Abortion on Mode Switch** | Switching between smart joystick and direct mode automatically aborts current goal |

### Quick Reference Card

```
EMERGENCY STOP:     Button 9 (abort current goal)
VELOCITY CONTROL:   Axis 4 (push forward = faster)

WAYPOINT WORKFLOW:
  Record:           Button 6
  Remove Last:      Button 4
  Play Sequence:    Button 1
  Abort:            Button 9

SMART JOYSTICK:
  Enable:           Hold Axis 5 down
  Control:          Axes 0, 1, 3 set goal direction
  Disable:          Release Axis 5

MOVING GOAL:
  Adjust Position:  Buttons 0, 3, 11-14
  Send Goal:        Button 10

DIRECT CONTROL:
  Forward/Back:     Axis 1
  Left/Right:       Axis 0
  Rotate:           Axis 2
```

## Configuration

Key parameters in [rl_nav_controller/constants.py](rl_nav_controller/constants.py):

```python
DEFAULT_CONTROL_FREQUENCY = 5.0      # Policy execution rate (Hz)
ARRIVE_GOAL_THRESHOLD = 0.75         # Goal arrival distance (m)
JOYSTICK_TIMEOUT = 15.0              # Safety timeout (s)
LOW_PASS_FILTER_COEF = [0.9, 0.5, 0.5]  # Command smoothing
SMART_JOYSTICK_SCALE = 5.0           # Smart joystick, equiv. goal distance (m)
```

## Troubleshooting

### ONNX Models Not Found
```
Error: Model file not found: deployment_policies/vae_encoder.onnx
```
**Solution:** Ensure ONNX model files are present in `deployment_policies/`:
- `vae_encoder.onnx`
- `nav_policy.onnx`

These models should be included in the repository. If missing, contact the repository maintainers.

### Policy Runs Slowly
- Check if GPU is being used: Look for "Using device: CUDA (ONNX Runtime)" in console
- Verify ONNX Runtime GPU support:
  ```bash
  python -c "import onnxruntime as ort; print(ort.get_available_providers())"
  ```
- If `CUDAExecutionProvider` is not listed, install GPU version:
  ```bash
  pip uninstall onnxruntime
  pip install onnxruntime-gpu
  ```
- Monitor depth rate: `ros2 topic hz /zed/zed_node/depth/depth_registered`

### Robot Doesn't Move
- Check joystick velocity ratio (axis 4): `ros2 topic echo /rsl_joy`
- Verify path manager subscribes to `/path_manager/path_manager_ros/nav_vel`
- Check for joystick timeout warnings (15 second timeout)

### Goals Not Reached
- Verify frame IDs match (`odom` for both odometry and goals)
- Adjust `ARRIVE_GOAL_THRESHOLD` in constants.py
- Check visualization markers in RViz2

### ONNX Runtime Import Error
```
ImportError: No module named 'onnxruntime'
```
**Solution:** Install ONNX Runtime:
```bash
pip install onnxruntime        # CPU only
pip install onnxruntime-gpu    # With GPU support
```

## Development

### Main Components

1. **LearningModel** class: ONNX Runtime model inference (VAE + policy)
2. **NavigationPolicyNode** class: ROS 2 integration and control logic
3. **WaypointManager** class: Waypoint recording and sequential playback
4. **VisualizationManager** class: RViz marker publishing

### Key Methods

- `depth_callback()`: Triggers policy execution at 5 Hz
- `generate_cmd_vel()`: Computes and publishes velocity commands
- `joy_callback()`: Handles joystick input and mode switching

### Testing Without ROS

You can test ONNX model inference without ROS dependencies:
```bash
cd ~/sru_ws/src/sru-robot-deployment/rl_nav_controller
python scripts/test_onnx_inference.py --model-dir deployment_policies
```

This will:
- Test VAE encoder and policy models independently
- Run a full inference pipeline test
- Report inference timing (typical: <10ms total on CPU, <5ms on GPU)

## License

This package is licensed under the **MIT License**.

## Citation

If you use this navigation controller in your research, please cite:

```bibtex
@article{yang2025sru,
  author = {Yang, Fan and Frivik, Per and Hoeller, David and Wang, Chen and Cadena, Cesar and Hutter, Marco},
  title = {Spatially-enhanced recurrent memory for long-range mapless navigation via end-to-end reinforcement learning},
  journal = {The International Journal of Robotics Research},
  year = {2025},
  doi = {10.1177/02783649251401926},
  url = {https://doi.org/10.1177/02783649251401926}
}
```

## Contact

**Authors:**
- Fan Yang (fanyang1@ethz.ch)
- Per Frivik (pfrivik@ethz.ch)

**Affiliation:** Robotic Systems Lab, ETH Zurich

## Acknowledgments

This navigation controller is built with:
- ROS 2 for robot middleware
- ONNX Runtime for efficient deep learning inference
- ZedX stereo camera for depth perception
- DLIO for robust odometry estimation
