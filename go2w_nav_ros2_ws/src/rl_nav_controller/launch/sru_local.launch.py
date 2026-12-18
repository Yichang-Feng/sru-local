#!/usr/bin/env python3
"""sru_local.launch.py —— 仅启动局部 SRU 策略节点 (rl_nav_controller)。

本文件**只**启动 SRU 控制器节点本身，不包含任何其他组件：
底盘桥 (go2w_bridge / unitree_bridge)、Livox + Super-LIO 定位、RealSense 相机、
静态 TF、RViz 均不在此启动，需由用户或 VLN 上层自行拉起。

用法（先 source 本仓库工作空间及依赖工作空间）：

    ros2 launch rl_nav_controller sru_local.launch.py
    ros2 launch rl_nav_controller sru_local.launch.py goal_frame_mode:=base base_goal_arrive_threshold:=0.15
    ros2 launch rl_nav_controller sru_local.launch.py goal_arrive_mode:=external

默认参数即标准 VLN 部署值：/goal_pose 一律按相对 base 的点处理、10 cm 位置到点、
RealSense D435i 深度话题、启动时只置 /startNavi（不自动打开 /motion_enabled）。
策略输出整形默认采用 B6（lateral_velocity_scale=0.2、angular_velocity_scale=0.3），
用于抑制单点模式的 S 形与航向摆动；需要复现历史行为可显式传 0.6 / 1.0。
goal_arrive_mode:=external 时本节点不再做位置到点判断，持续跟随最新相对点，
由上层判定到点后通过 /motion_enabled 停止底盘。
相对点小于 near_goal_align_radius（默认 0.15 m）时只做原地朝向对齐、不平移：
策略在近距没有到点/停止行为，继续跟随会在目标附近前后抽动。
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
    goal_arrive_mode_arg = DeclareLaunchArgument(
        'goal_arrive_mode',
        default_value='internal',
        description="到点判定: internal=本节点按 base_goal_arrive_threshold 判定并刹停; external=不做到点判断，由上层自行判定并通过 /motion_enabled 停止底盘")
    near_goal_align_enable_arg = DeclareLaunchArgument(
        'near_goal_align_enable',
        default_value='true',
        description='VLN 相对点小于 near_goal_align_radius 时只做原地朝向对齐，不平移')
    near_goal_align_radius_arg = DeclareLaunchArgument(
        'near_goal_align_radius',
        default_value='0.15',
        description='进入原地朝向对齐的相对点距离 (m)')
    near_goal_align_exit_radius_arg = DeclareLaunchArgument(
        'near_goal_align_exit_radius',
        default_value='0.20',
        description='退出原地朝向对齐的相对点距离 (m，需大于进入半径)')
    near_goal_align_tol_arg = DeclareLaunchArgument(
        'near_goal_align_tol',
        default_value='0.15',
        description='原地朝向对齐的收敛容差 (rad)')
    near_goal_align_update_deadband_arg = DeclareLaunchArgument(
        'near_goal_align_update_deadband',
        default_value='0.10',
        description='原地对齐目标朝向的更新死区 (rad)')
    near_goal_align_timeout_arg = DeclareLaunchArgument(
        'near_goal_align_timeout',
        default_value='10.0',
        description='原地对齐超时 (s)，超时后保持零速等待上层停止')
    soft_start_enable_arg = DeclareLaunchArgument(
        'soft_start_enable',
        default_value='true',
        description='启动/加速时限制线加速度，减速与刹停不受限')
    soft_start_linear_accel_arg = DeclareLaunchArgument(
        'soft_start_linear_accel',
        default_value='1.0',
        description='纵向加速度上限 (m/s²)')
    soft_start_lateral_accel_arg = DeclareLaunchArgument(
        'soft_start_lateral_accel',
        default_value='0.6',
        description='横向加速度上限 (m/s²)')
    lateral_velocity_scale_arg = DeclareLaunchArgument(
        'lateral_velocity_scale',
        default_value='0.2',
        description='策略输出 vy 缩放（单点默认 B6=0.2；历史默认 0.6）')
    lateral_velocity_limit_arg = DeclareLaunchArgument(
        'lateral_velocity_limit',
        default_value='0.0',
        description='策略输出 |vy| 限幅 (m/s)，<=0 关闭')
    angular_velocity_scale_arg = DeclareLaunchArgument(
        'angular_velocity_scale',
        default_value='0.3',
        description='策略输出 wz 缩放（单点默认 B6=0.3；历史默认 1.0）')
    angular_velocity_limit_arg = DeclareLaunchArgument(
        'angular_velocity_limit',
        default_value='0.0',
        description='策略输出 |wz| 限幅 (rad/s)，<=0 关闭')
    backward_velocity_limit_arg = DeclareLaunchArgument(
        'backward_velocity_limit',
        default_value='0.1',
        description='策略输出后退速度限幅（正值幅值，m/s；默认 0.1 即 vx >= -0.1 m/s，0 关闭）')

    # ------------------------------------------------------------------
    # 感知 / 里程计参数
    # ------------------------------------------------------------------
    depth_topic_arg = DeclareLaunchArgument(
        'depth_topic',
        default_value='/camera/depth/image_rect_raw',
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
        description='启动时置 /startNavi=True（不自动打开 /motion_enabled，需 START/A 放行）；退出时恢复 False')
    segment_arrive_threshold_arg = DeclareLaunchArgument(
        'segment_arrive_threshold',
        default_value='0.45',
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
            'goal_arrive_mode': LaunchConfiguration('goal_arrive_mode'),
            'near_goal_align_enable': PythonExpression(["'true' == '", LaunchConfiguration('near_goal_align_enable'), "'"]),
            'near_goal_align_radius': PythonExpression(["float('", LaunchConfiguration('near_goal_align_radius'), "')"]),
            'near_goal_align_exit_radius': PythonExpression(["float('", LaunchConfiguration('near_goal_align_exit_radius'), "')"]),
            'near_goal_align_tol': PythonExpression(["float('", LaunchConfiguration('near_goal_align_tol'), "')"]),
            'near_goal_align_update_deadband': PythonExpression(["float('", LaunchConfiguration('near_goal_align_update_deadband'), "')"]),
            'near_goal_align_timeout': PythonExpression(["float('", LaunchConfiguration('near_goal_align_timeout'), "')"]),
            'soft_start_enable': PythonExpression(["'true' == '", LaunchConfiguration('soft_start_enable'), "'"]),
            'soft_start_linear_accel': PythonExpression(["float('", LaunchConfiguration('soft_start_linear_accel'), "')"]),
            'soft_start_lateral_accel': PythonExpression(["float('", LaunchConfiguration('soft_start_lateral_accel'), "')"]),
            'lateral_velocity_scale': PythonExpression(["float('", LaunchConfiguration('lateral_velocity_scale'), "')"]),
            'lateral_velocity_limit': PythonExpression(["float('", LaunchConfiguration('lateral_velocity_limit'), "')"]),
            'angular_velocity_scale': PythonExpression(["float('", LaunchConfiguration('angular_velocity_scale'), "')"]),
            'angular_velocity_limit': PythonExpression(["float('", LaunchConfiguration('angular_velocity_limit'), "')"]),
            'backward_velocity_limit': PythonExpression(["float('", LaunchConfiguration('backward_velocity_limit'), "')"]),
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
        goal_arrive_mode_arg,
        near_goal_align_enable_arg,
        near_goal_align_radius_arg,
        near_goal_align_exit_radius_arg,
        near_goal_align_tol_arg,
        near_goal_align_update_deadband_arg,
        near_goal_align_timeout_arg,
        soft_start_enable_arg,
        soft_start_linear_accel_arg,
        soft_start_lateral_accel_arg,
        lateral_velocity_scale_arg,
        lateral_velocity_limit_arg,
        angular_velocity_scale_arg,
        angular_velocity_limit_arg,
        backward_velocity_limit_arg,
        depth_topic_arg,
        min_depth_arg,
        max_depth_arg,
        odom_topic_arg,
        cmd_vel_topic_arg,
        auto_unlock_bridge_arg,
        segment_arrive_threshold_arg,
        rl_nav_node,
    ])
