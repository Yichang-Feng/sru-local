#!/usr/bin/env python3
"""path_aware.launch.py -- path-aware SRU local planner (rl_nav_controller_pathaware).

Starts only the local controller: the global planner, the chassis bridge, localization and the
camera are provided by the rest of the stack, exactly like ``sru_global.launch.py``.

Inputs : /global_path (nav_msgs/Path), /goal_3d (PoseStamped, optional), /odom (nav_msgs/Odometry),
         depth (sensor_msgs/Image), /mission/control (std_msgs/String), /motion_enabled (Bool)
Outputs: /cmd_vel (geometry_msgs/Twist), /local_planner/status (std_msgs/String JSON)

Usage:
    ros2 launch rl_nav_controller path_aware.launch.py
    ros2 launch rl_nav_controller path_aware.launch.py use_cuda:=false report_failure:=true
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _arg(name, default, description):
    return DeclareLaunchArgument(name, default_value=str(default), description=description)


def generate_launch_description() -> LaunchDescription:
    arguments = [
        # global interface
        _arg("path_topic", "/global_path", "全局分段路径 (nav_msgs/Path)"),
        _arg("goal_topic", "/goal_3d", "目标点覆盖 (PoseStamped，可选；默认用路径终点)"),
        _arg("stop_topic", "/mission/control", "任务控制 (std_msgs/String: pause/stop/resume/continue)"),
        _arg("status_topic", "/local_planner/status", "状态上报 (std_msgs/String JSON)"),
        _arg("status_msgs_format", "list", "status.msgs 格式: list | string_brackets | empty_string | brackets_all"),
        _arg("report_failure", "false", "看门狗触发时是否上报 failed/error（默认只记录）"),
        # chassis / perception
        _arg("cmd_vel_topic", "/cmd_vel", "速度指令输出"),
        _arg("start_navi_topic", "/startNavi", "底盘安全总闸"),
        _arg("motion_enable_topic", "/motion_enabled", "手柄 A/B 运动门"),
        _arg("odom_topic", "/lio/robo/odom", "里程计 (nav_msgs/Odometry)"),
        _arg("odom_twist_frame", "world", "odom twist 所在坐标系: world（Super-LIO 实机约定）| body"),
        _arg("depth_topic", "/camera/depth/image_rect_raw", "深度图 (sensor_msgs/Image)"),
        _arg("map_frame", "world", "路径/目标的默认规划帧名（odom_frame 留空时的备选）"),
        _arg("odom_frame", "", "里程计位姿所在坐标系；留空则用 /odom 的 header.frame_id"),
        _arg("min_depth", "0.25", "最小有效深度 (m)"),
        _arg("max_depth", "10.0", "最大有效深度 (m)"),
        _arg("invalid_depth_value", "0.0", "无效/过近深度的填充值（训练用 0.0）"),
        # models
        _arg("policy_onnx", "", "policy.onnx；留空则在 ../models 与 deployment_policies 中查找"),
        _arg("depth_encoder_onnx", "", "vae_encoder.onnx；留空则同上"),
        _arg("use_cuda", "true", "ONNX Runtime 优先使用 CUDA provider"),
        # observation / path
        _arg("path_z_offset", "0.5", "观测中路径应有的抬高 (m)，训练值 0.5"),
        _arg("goal_z_offset", "0.5", "观测中目标应有的抬高 (m)，训练为 U(0.2,0.8) 的中值"),
        _arg(
            "planner_path_z_offset",
            "0.5",
            "全局规划已经加到 /global_path 上的抬高 (m)，节点只补差值（global_planner.yaml）",
        ),
        _arg("local_horizon_m", "4.5", "局部路径窗口长度 (m)，actor-local-only 6 点 0.4–4.5 m"),
        _arg("control_frequency", "5.0", "策略推理频率 (Hz)，训练为 5 Hz"),
        # safety / lifecycle
        _arg("camera_timeout", "0.5", "深度帧超时 (s)"),
        _arg("odom_timeout", "0.5", "里程计超时 (s)"),
        _arg("blocked_timeout", "4.0", "停滞判定窗口 (s)"),
        _arg("segment_arrive_threshold", "0.45", "到路径终点的距离阈值 (m)，与 sru-local 一致"),
        _arg("action_alpha_vx", "0.1", "指令低通系数 vx（训练 alpha∈[0.1,0.6]）"),
        _arg("action_alpha_vy", "0.5", "指令低通系数 vy"),
        _arg("action_alpha_wz", "0.5", "指令低通系数 wz"),
        _arg("min_forward_velocity", "0.0", "vx 下限 (m/s)；0 = 非倒车动作空间，负值恢复可倒车"),
        _arg("max_forward_speed", "0.8", "vx 上限 (m/s)；<=0 关闭（训练/默认上限 1.5）"),
        _arg("cmd_deadband_v", "0.08", "输出死区 vx/vy (m/s)，0 = 关闭"),
        _arg("cmd_deadband_w", "0.08", "输出死区 wz (rad/s)，0 = 关闭"),
        _arg("cmd_deadband_exit", "2.0", "死区滞环放行倍数（超过 阈值x它 才重新放行）"),
        _arg("cmd_deadband_radius", "1.0", "只在离目标这么近时启用死区 (m)；<=0 全程启用"),
        _arg("policy_cmd_topic", "/path_aware/policy_cmd", "低通前策略指令话题；空串 = 不发布"),
        _arg("trace_topic", "/path_aware/trace", "逐拍策略 trace 话题（离线复现用）；空串 = 不发布"),
        _arg("depth64_topic", "/path_aware/depth64", "逐拍 64x40 深度话题（轻量录制用）；空串 = 不发布"),
        _arg("auto_unlock_bridge", "true", "首次收到里程计后置 /startNavi=True；退出时置 False"),
        _arg("debug_log", "false", "每秒打印 cmd / 速度 / s_track / d_path"),
    ]

    node = Node(
        package="rl_nav_controller",
        executable="rl_nav_controller_pathaware",
        name="rl_nav_controller",
        output="screen",
        parameters=[
            {
                "path_topic": LaunchConfiguration("path_topic"),
                "goal_topic": LaunchConfiguration("goal_topic"),
                "stop_topic": LaunchConfiguration("stop_topic"),
                "status_topic": LaunchConfiguration("status_topic"),
                "status_msgs_format": LaunchConfiguration("status_msgs_format"),
                "report_failure": LaunchConfiguration("report_failure"),
                "cmd_vel_topic": LaunchConfiguration("cmd_vel_topic"),
                "start_navi_topic": LaunchConfiguration("start_navi_topic"),
                "motion_enable_topic": LaunchConfiguration("motion_enable_topic"),
                "odom_topic": LaunchConfiguration("odom_topic"),
                "odom_twist_frame": LaunchConfiguration("odom_twist_frame"),
                "depth_topic": LaunchConfiguration("depth_topic"),
                "map_frame": LaunchConfiguration("map_frame"),
                "odom_frame": LaunchConfiguration("odom_frame"),
                "min_depth": LaunchConfiguration("min_depth"),
                "max_depth": LaunchConfiguration("max_depth"),
                "invalid_depth_value": LaunchConfiguration("invalid_depth_value"),
                "policy_onnx": LaunchConfiguration("policy_onnx"),
                "depth_encoder_onnx": LaunchConfiguration("depth_encoder_onnx"),
                "use_cuda": LaunchConfiguration("use_cuda"),
                "path_z_offset": LaunchConfiguration("path_z_offset"),
                "goal_z_offset": LaunchConfiguration("goal_z_offset"),
                "planner_path_z_offset": LaunchConfiguration("planner_path_z_offset"),
                "local_horizon_m": LaunchConfiguration("local_horizon_m"),
                "control_frequency": LaunchConfiguration("control_frequency"),
                "camera_timeout": LaunchConfiguration("camera_timeout"),
                "odom_timeout": LaunchConfiguration("odom_timeout"),
                "blocked_timeout": LaunchConfiguration("blocked_timeout"),
                "segment_arrive_threshold": LaunchConfiguration("segment_arrive_threshold"),
                "action_alpha_vx": LaunchConfiguration("action_alpha_vx"),
                "action_alpha_vy": LaunchConfiguration("action_alpha_vy"),
                "action_alpha_wz": LaunchConfiguration("action_alpha_wz"),
                "min_forward_velocity": LaunchConfiguration("min_forward_velocity"),
                "max_forward_speed": LaunchConfiguration("max_forward_speed"),
                "cmd_deadband_v": LaunchConfiguration("cmd_deadband_v"),
                "cmd_deadband_w": LaunchConfiguration("cmd_deadband_w"),
                "cmd_deadband_exit": LaunchConfiguration("cmd_deadband_exit"),
                "cmd_deadband_radius": LaunchConfiguration("cmd_deadband_radius"),
                "policy_cmd_topic": LaunchConfiguration("policy_cmd_topic"),
                "trace_topic": LaunchConfiguration("trace_topic"),
                "depth64_topic": LaunchConfiguration("depth64_topic"),
                "auto_unlock_bridge": LaunchConfiguration("auto_unlock_bridge"),
                "debug_log": LaunchConfiguration("debug_log"),
            }
        ],
    )

    return LaunchDescription(arguments + [node])
