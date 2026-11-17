#!/usr/bin/env python3
"""sru_local.launch.py —— 仅启动局部 SRU 策略节点 (rl_nav_controller)。

本文件**只**启动 SRU 控制器节点本身，不包含任何其他组件：
底盘桥 (go2w_bridge / unitree_bridge)、Livox + Super-LIO 定位、RealSense 相机、
静态 TF、RViz 均不在此启动，需由用户或 VLN 上层自行拉起。

用法（先 source 本仓库工作空间及依赖工作空间）：

    ros2 launch rl_nav_controller sru_local.launch.py
    ros2 launch rl_nav_controller sru_local.launch.py goal_frame_mode:=base base_goal_arrive_threshold:=0.15

默认参数即标准 VLN 部署值：/goal_pose 一律按相对 base 的点处理、10 cm 位置到点、
RealSense D435i 深度话题、启动时自动解锁底盘门（/motion_enabled、/startNavi = True）。
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description():
    # ------------------------------------------------------------------
    # VLN 相对点参数（默认 = 标准 VLN 部署值）
    # ------------------------------------------------------------------
    goal_frame_mode_arg = DeclareLaunchArgument(
        'goal_frame_mode',
        default_value='base',
        description="目标帧模式: base=所有 /goal_pose 按相对 base 的点处理 (VLN); auto=按 frame_id 判别; world=全部按世界绝对点")
    goal_stream_timeout_arg = DeclareLaunchArgument(
        'goal_stream_timeout',
        default_value='0.0',
        description="“无新点”看门狗 (s): RUNNING 下超过该时长未收到新点则刹停; 0=关闭（仅按位置到点）")
    base_goal_arrive_threshold_arg = DeclareLaunchArgument(
        'base_goal_arrive_threshold',
        default_value='0.10',
        description='VLN 相对点的位置到点半径 (m)')

    # ------------------------------------------------------------------
    # 感知 / 里程计参数
    # ------------------------------------------------------------------
    depth_topic_arg = DeclareLaunchArgument(
        'depth_topic',
        default_value='/camera/camera/depth/image_rect_raw',
        description='深度图像话题（RealSense D435i 原生 rectified 深度）')
    min_depth_arg = DeclareLaunchArgument('min_depth', default_value='0.15', description='最小有效深度 (m)')
    max_depth_arg = DeclareLaunchArgument('max_depth', default_value='10.0', description='最大有效深度 (m)')
    odom_topic_arg = DeclareLaunchArgument(
        'odom_topic',
        default_value='/lio/robo/odom',
        description='里程计话题（Super-LIO，frame_id=world）')

    # ------------------------------------------------------------------
    # 输出 / 底盘门参数
    # ------------------------------------------------------------------
    cmd_vel_topic_arg = DeclareLaunchArgument(
        'cmd_vel_topic',
        default_value='/cmd_vel',
        description='速度指令输出话题（由底盘桥消费）')
    auto_unlock_bridge_arg = DeclareLaunchArgument(
        'auto_unlock_bridge',
        default_value='true',
        description='启动时自动发布 /motion_enabled 与 /startNavi = True 解锁底盘门；退出时恢复 False')
    segment_arrive_threshold_arg = DeclareLaunchArgument(
        'segment_arrive_threshold',
        default_value='0.20',
        description='全局路径段到点阈值 (m)，仅在使用 /global_path 时生效')

    # ------------------------------------------------------------------
    # SRU 策略节点（本文件唯一启动的节点）
    # ------------------------------------------------------------------
    rl_nav_node = Node(
        package='rl_nav_controller',
        executable='rl_nav_controller',
        output='screen',
        parameters=[{
            'use_sim_time': False,
            # VLN 相对点
            'goal_frame_mode': LaunchConfiguration('goal_frame_mode'),
            'goal_stream_timeout': PythonExpression(["float('", LaunchConfiguration('goal_stream_timeout'), "')"]),
            'base_goal_arrive_threshold': PythonExpression(["float('", LaunchConfiguration('base_goal_arrive_threshold'), "')"]),
            # 感知 / 里程计
            'depth_topic': LaunchConfiguration('depth_topic'),
            'min_depth': PythonExpression(["float('", LaunchConfiguration('min_depth'), "')"]),
            'max_depth': PythonExpression(["float('", LaunchConfiguration('max_depth'), "')"]),
            'odom_topic': LaunchConfiguration('odom_topic'),
            # 输出 / 底盘门
            'cmd_vel_topic': LaunchConfiguration('cmd_vel_topic'),
            'auto_unlock_bridge': PythonExpression(["'true' == '", LaunchConfiguration('auto_unlock_bridge'), "'"]),
            'segment_arrive_threshold': PythonExpression(["float('", LaunchConfiguration('segment_arrive_threshold'), "')"]),
        }],
        remappings=[
            # 节点内部固定发布 /path_manager/path_manager_ros/nav_vel，统一重映射到 cmd_vel_topic
            ('/path_manager/path_manager_ros/nav_vel', LaunchConfiguration('cmd_vel_topic')),
        ],
    )

    return LaunchDescription([
        goal_frame_mode_arg,
        goal_stream_timeout_arg,
        base_goal_arrive_threshold_arg,
        depth_topic_arg,
        min_depth_arg,
        max_depth_arg,
        odom_topic_arg,
        cmd_vel_topic_arg,
        auto_unlock_bridge_arg,
        segment_arrive_threshold_arg,
        rl_nav_node,
    ])
