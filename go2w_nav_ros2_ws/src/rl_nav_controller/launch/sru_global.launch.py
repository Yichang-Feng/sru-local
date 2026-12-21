#!/usr/bin/env python3
"""sru_global.launch.py —— SRU 控制器“全局路径结合”模式。

只启动 SRU 控制器节点本身（rl_nav_controller_stairs），不启动全局规划器、
底盘桥、定位或相机：那些组件由团队元仓库的其他模块提供。

输入：/global_path (nav_msgs/Path) 与 /mission/control (std_msgs/String)
输出：/cmd_vel 与 /local_planner/status

用法（先 source 本仓库工作空间及依赖工作空间）：

    ros2 launch rl_nav_controller sru_global.launch.py
    ros2 launch rl_nav_controller sru_global.launch.py path_topic:=/global_path report_failure:=false
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description():
    # ------------------------------------------------------------------
    # 上层全局规划 / 调度接口
    # ------------------------------------------------------------------
    path_topic_arg = DeclareLaunchArgument(
        'path_topic', default_value='/global_path',
        description='全局分段路径输入话题 (nav_msgs/Path)')
    stop_topic_arg = DeclareLaunchArgument(
        'stop_topic', default_value='/mission/control',
        description='任务控制话题 (std_msgs/String: stop/continue/pause/resume)')
    status_topic_arg = DeclareLaunchArgument(
        'status_topic', default_value='/local_planner/status',
        description='局部规划状态上报话题 (std_msgs/String)')
    status_msgs_format_arg = DeclareLaunchArgument(
        'status_msgs_format', default_value='list',
        description='状态 msgs 字段格式: list | string_brackets | empty_string')
    report_failure_arg = DeclareLaunchArgument(
        'report_failure', default_value='true',
        description='停滞时是否把状态置为 failed；默认 true（等价旧部署最佳参数 report_failure=true）')

    # ------------------------------------------------------------------
    # 底盘门 / 里程计 / 深度
    # ------------------------------------------------------------------
    cmd_vel_topic_arg = DeclareLaunchArgument(
        'cmd_vel_topic', default_value='/cmd_vel',
        description='速度指令输出话题（由底盘桥消费）')
    start_navi_topic_arg = DeclareLaunchArgument(
        'start_navi_topic', default_value='/startNavi',
        description='底盘安全总闸话题')
    motion_enable_topic_arg = DeclareLaunchArgument(
        'motion_enable_topic', default_value='/motion_enabled',
        description='手柄 A/B 运动门话题（VOLATILE 订阅）')
    odom_topic_arg = DeclareLaunchArgument(
        'odom_topic', default_value='/lio/robo/odom',
        description='里程计话题（Super-LIO，frame_id=world）')
    depth_topic_arg = DeclareLaunchArgument(
        'depth_topic', default_value='/camera/camera/depth/image_rect_raw',
        description='深度图话题（RealSense D435i rectified；ZED 可覆盖为 /zed/zed_node/depth/depth_registered）')
    min_depth_arg = DeclareLaunchArgument('min_depth', default_value='0.15', description='最小有效深度 (m)')
    max_depth_arg = DeclareLaunchArgument('max_depth', default_value='10.0', description='最大有效深度 (m)')
    auto_unlock_bridge_arg = DeclareLaunchArgument(
        'auto_unlock_bridge', default_value='true',
        description='首次收到里程计后置 /startNavi=True（不自动打开 /motion_enabled，需 START/A 放行）；退出时恢复 False')

    # ------------------------------------------------------------------
    # 前瞻 / 跟踪 / 楼梯
    # ------------------------------------------------------------------
    lookahead_distance_arg = DeclareLaunchArgument(
        'lookahead_distance', default_value='2.0', description='固定前瞻距离 (m)')
    enable_adaptive_lookahead_arg = DeclareLaunchArgument(
        'enable_adaptive_lookahead', default_value='true', description='启用动态前瞻')
    adaptive_mode_arg = DeclareLaunchArgument(
        'adaptive_mode', default_value='curvature_only', description='both | curvature_only | clearance_only | none')
    switch_mode_arg = DeclareLaunchArgument(
        'switch_mode', default_value='corner_dist', description='前瞻切换规则: curvature | corner_dist | hybrid')
    corner_switch_thresh_deg_arg = DeclareLaunchArgument(
        'corner_switch_thresh_deg', default_value='25.0', description='弯道检测角度阈值 (deg)')
    corner_switch_margin_arg = DeclareLaunchArgument(
        'corner_switch_margin', default_value='0.25', description='弯道前瞻距离余量 (m)')
    segment_arrive_threshold_arg = DeclareLaunchArgument(
        'segment_arrive_threshold', default_value='0.45', description='路径段终点到点阈值 (m)')
    blocked_timeout_arg = DeclareLaunchArgument(
        'blocked_timeout', default_value='4.0', description='停滞判定超时 (s)')
    goal_reached_timeout_arg = DeclareLaunchArgument(
        'goal_reached_timeout', default_value='1.0', description='到点后转 idle 的延时 (s)')
    enable_stairs_mode_arg = DeclareLaunchArgument(
        'enable_stairs_mode', default_value='true', description='启用上下楼梯坡度门控')
    stair_lookahead_dist_arg = DeclareLaunchArgument(
        'stair_lookahead_dist', default_value='0.40', description='下楼梯前瞻距离 (m)')
    stair_up_lookahead_dist_arg = DeclareLaunchArgument(
        'stair_up_lookahead_dist', default_value='0.45', description='上楼梯前瞻距离 (m)')
    terminal_align_enter_dist_arg = DeclareLaunchArgument(
        'terminal_align_enter_dist', default_value='0.50', description='允许进入终点转向对齐的距离 (m)')
    door_speed_boost_arg = DeclareLaunchArgument(
        'door_speed_boost', default_value='0.0', description='窄门内保底前向速度 (m/s；默认 0.0 关闭)')
    backward_velocity_limit_arg = DeclareLaunchArgument(
        'backward_velocity_limit', default_value='0.1',
        description='策略输出后退速度限幅（正值幅值，m/s；默认 0.1 即 vx >= -0.1 m/s，0 关闭）')

    global_node = Node(
        package='rl_nav_controller',
        executable='rl_nav_controller_stairs',
        name='rl_nav_controller',
        output='screen',
        parameters=[{
            'use_sim_time': False,
            # 全局接口
            'path_topic': LaunchConfiguration('path_topic'),
            'stop_topic': LaunchConfiguration('stop_topic'),
            'status_topic': LaunchConfiguration('status_topic'),
            'status_msgs_format': LaunchConfiguration('status_msgs_format'),
            'report_failure': PythonExpression(
                ["'true' == '", LaunchConfiguration('report_failure'), "'"]),
            # 底盘 / 感知
            'cmd_vel_topic': LaunchConfiguration('cmd_vel_topic'),
            'start_navi_topic': LaunchConfiguration('start_navi_topic'),
            'motion_enable_topic': LaunchConfiguration('motion_enable_topic'),
            'odom_topic': LaunchConfiguration('odom_topic'),
            'depth_topic': LaunchConfiguration('depth_topic'),
            'min_depth': PythonExpression(["float('", LaunchConfiguration('min_depth'), "')"]),
            'max_depth': PythonExpression(["float('", LaunchConfiguration('max_depth'), "')"]),
            'auto_unlock_bridge': PythonExpression(
                ["'true' == '", LaunchConfiguration('auto_unlock_bridge'), "'"]),
            # 前瞻 / 跟踪 / 楼梯
            'lookahead_distance': PythonExpression(
                ["float('", LaunchConfiguration('lookahead_distance'), "')"]),
            'enable_adaptive_lookahead': PythonExpression(
                ["'true' == '", LaunchConfiguration('enable_adaptive_lookahead'), "'"]),
            'adaptive_mode': LaunchConfiguration('adaptive_mode'),
            'switch_mode': LaunchConfiguration('switch_mode'),
            'corner_switch_thresh_deg': PythonExpression(
                ["float('", LaunchConfiguration('corner_switch_thresh_deg'), "')"]),
            'corner_switch_margin': PythonExpression(
                ["float('", LaunchConfiguration('corner_switch_margin'), "')"]),
            'door_speed_boost': PythonExpression(
                ["float('", LaunchConfiguration('door_speed_boost'), "')"]),
            'segment_arrive_threshold': PythonExpression(
                ["float('", LaunchConfiguration('segment_arrive_threshold'), "')"]),
            'blocked_timeout': PythonExpression(["float('", LaunchConfiguration('blocked_timeout'), "')"]),
            'goal_reached_timeout': PythonExpression(
                ["float('", LaunchConfiguration('goal_reached_timeout'), "')"]),
            'enable_stairs_mode': PythonExpression(
                ["'true' == '", LaunchConfiguration('enable_stairs_mode'), "'"]),
            'stair_lookahead_dist': PythonExpression(
                ["float('", LaunchConfiguration('stair_lookahead_dist'), "')"]),
            'stair_up_lookahead_dist': PythonExpression(
                ["float('", LaunchConfiguration('stair_up_lookahead_dist'), "')"]),
            'terminal_align_enter_dist': PythonExpression(
                ["float('", LaunchConfiguration('terminal_align_enter_dist'), "')"]),
            'backward_velocity_limit': PythonExpression(
                ["float('", LaunchConfiguration('backward_velocity_limit'), "')"]),
        }],
        remappings=[
            ('/path_manager/path_manager_ros/nav_vel', LaunchConfiguration('cmd_vel_topic')),
            ('/dlio/odom_node/odom', LaunchConfiguration('odom_topic')),
        ],
    )

    return LaunchDescription([
        path_topic_arg,
        stop_topic_arg,
        status_topic_arg,
        status_msgs_format_arg,
        report_failure_arg,
        cmd_vel_topic_arg,
        start_navi_topic_arg,
        motion_enable_topic_arg,
        odom_topic_arg,
        depth_topic_arg,
        min_depth_arg,
        max_depth_arg,
        auto_unlock_bridge_arg,
        lookahead_distance_arg,
        enable_adaptive_lookahead_arg,
        adaptive_mode_arg,
        switch_mode_arg,
        corner_switch_thresh_deg_arg,
        corner_switch_margin_arg,
        segment_arrive_threshold_arg,
        blocked_timeout_arg,
        goal_reached_timeout_arg,
        enable_stairs_mode_arg,
        stair_lookahead_dist_arg,
        stair_up_lookahead_dist_arg,
        terminal_align_enter_dist_arg,
        door_speed_boost_arg,
        backward_velocity_limit_arg,
        global_node,
    ])
