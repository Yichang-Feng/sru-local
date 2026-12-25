#!/usr/bin/env python3
"""sru_global.launch.py —— SRU 控制器“全局路径结合”模式。

默认同时启动：SRU 控制器（rl_nav_controller_stairs）、RealSense 深度相机节点
（/camera/camera/depth/image_rect_raw，848x480@15 + 滤波）以及相机静态 TF
（base_link -> camera_link）。全局规划器、底盘桥、定位由团队元仓库的其他模块提供。
相机和 TF 可分别用 enable_camera:=false / enable_camera_tf:=false 关闭。
默认相机先启动，SRU 控制器延迟 camera_startup_delay（默认 4.0s）后再拉起；
启动后 startup_depth_timeout（默认 5.0s）内没有深度帧会直接上报 ERROR(camera_lost)。

输入：/global_path (nav_msgs/Path) 与 /mission/control (std_msgs/String)
输出：/cmd_vel 与 /local_planner/status

用法（先 source 本仓库工作空间及依赖工作空间）：

    ros2 launch rl_nav_controller sru_global.launch.py
    ros2 launch rl_nav_controller sru_global.launch.py path_topic:=/global_path report_failure:=false
"""

import os

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, TimerAction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def _default_camera_config_path():
    try:
        share = get_package_share_directory('rl_nav_controller')
    except Exception:
        share = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    return os.path.join(share, 'config', 'realsense_nav_override.yaml')


CAMERA_DEFAULT_PARAMS = {
    'depth_module.depth_profile': '848x480x15',
    'rgb_camera.color_profile': '848x480x15',
    'align_depth.enable': False,
    'pointcloud.enable': False,
    'clip_distance': -1.0,
    'spatial_filter.enable': True,
    'temporal_filter.enable': True,
    'hole_filling_filter.enable': True,
}


def _camera_node(context):
    enabled = str(LaunchConfiguration('enable_camera').perform(context)).strip().lower()
    if enabled not in ('true', '1', 'yes', 'on'):
        return []
    cfg_path = os.path.expanduser(LaunchConfiguration('camera_config').perform(context))
    params = dict(CAMERA_DEFAULT_PARAMS)
    try:
        with open(cfg_path, 'r', encoding='utf-8') as f:
            loaded = yaml.safe_load(f) or {}
        if isinstance(loaded, dict):
            params.update(loaded)
    except Exception as exc:
        print(f'[sru_global.launch] failed to load camera config {cfg_path!r}: {exc}; using defaults')
    return [Node(
        package='realsense2_camera',
        executable='realsense2_camera_node',
        name='camera',
        namespace='camera',
        output='screen',
        parameters=[params],
    )]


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
    odom_twist_frame_arg = DeclareLaunchArgument(
        'odom_twist_frame', default_value='base',
        description='里程计 twist 坐标系：base=ROS child 系（Super-LIO 实际发布 base 轴，直接透传）| world=旧行为（额外旋转一次）')
    depth_topic_arg = DeclareLaunchArgument(
        'depth_topic', default_value='/camera/camera/depth/image_rect_raw',
        description='深度图话题（RealSense D435i rectified；ZED 可覆盖为 /zed/zed_node/depth/depth_registered）')
    enable_camera_arg = DeclareLaunchArgument(
        'enable_camera', default_value='true',
        description='同时启动 RealSense 深度相机节点（默认 true；已单独启动相机时设 false）')
    camera_config_arg = DeclareLaunchArgument(
        'camera_config', default_value=_default_camera_config_path(),
        description='RealSense 相机参数文件（扁平键 yaml，适配 realsense2_camera >= 4.59）')
    enable_camera_tf_arg = DeclareLaunchArgument(
        'enable_camera_tf', default_value='true',
        description='同时发布 base_link -> camera_link 静态 TF（默认 true）')
    camera_startup_delay_arg = DeclareLaunchArgument(
        'camera_startup_delay', default_value='4.0',
        description='相机节点先启动，SRU 控制器延迟多久再拉起（秒；enable_camera=false 时不延迟）')
    startup_depth_timeout_arg = DeclareLaunchArgument(
        'startup_depth_timeout', default_value='5.0',
        description='SRU 启动后多久仍未收到任何深度帧即上报 ERROR (s)')
    min_depth_arg = DeclareLaunchArgument('min_depth', default_value='0.15', description='最小有效深度 (m)')
    max_depth_arg = DeclareLaunchArgument('max_depth', default_value='10.0', description='最大有效深度 (m)')
    vae_encoder_arg = DeclareLaunchArgument(
        'vae_encoder', default_value='vae_realsense_3.onnx',
        description='深度 VAE 编码器 ONNX（deployment_policies 下文件名或绝对路径；默认 vae_realsense_3.onnx，回退旧版设 vae_encoder.onnx）')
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
    lateral_velocity_scale_arg = DeclareLaunchArgument(
        'lateral_velocity_scale', default_value='0.6',
        description='策略横向速度 vy 缩放系数（默认 0.6=全局历史行为；单点 B6 为 0.2）')
    lateral_velocity_limit_arg = DeclareLaunchArgument(
        'lateral_velocity_limit', default_value='0.0',
        description='策略横向速度 |vy| 限幅（m/s；低通后生效，0 关闭）')
    angular_velocity_scale_arg = DeclareLaunchArgument(
        'angular_velocity_scale', default_value='1.0',
        description='策略角速度 wz 缩放系数（默认 1.0=全局历史行为；单点 B6 为 0.3）')
    angular_velocity_limit_arg = DeclareLaunchArgument(
        'angular_velocity_limit', default_value='0.0',
        description='策略角速度 |wz| 限幅（rad/s；低通后生效，0 关闭）')
    use_fixed_hidden_state_arg = DeclareLaunchArgument(
        'use_fixed_hidden_state', default_value='true',
        description='新任务是否用固定初始 LSTM 隐状态（deployment_policies/fixed_hidden_state.npz）替代全零 h/c；false 回退全零')
    fixed_hidden_state_path_arg = DeclareLaunchArgument(
        'fixed_hidden_state_path', default_value='',
        description='固定初始隐状态 .npz 路径（留空自动使用模型同目录 fixed_hidden_state.npz）')
    use_cloud_door_detector_arg = DeclareLaunchArgument(
        'use_cloud_door_detector', default_value='true',
        description='启用点云门口检测并在门口缩短前瞻点（默认开启；设 false 关闭）')
    cloud_door_topic_arg = DeclareLaunchArgument(
        'cloud_door_topic', default_value='/lio/cloud_world',
        description='点云话题（sensor_msgs/PointCloud2，world 系，会经 TF 转到 map 系）')
    cloud_door_lookahead_arg = DeclareLaunchArgument(
        'cloud_door_lookahead', default_value='0.5',
        description='检测到门口时使用的前瞻距离 (m)')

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
            'odom_twist_frame': LaunchConfiguration('odom_twist_frame'),
            'depth_topic': LaunchConfiguration('depth_topic'),
            'min_depth': PythonExpression(["float('", LaunchConfiguration('min_depth'), "')"]),
            'startup_depth_timeout': PythonExpression(
                ["float('", LaunchConfiguration('startup_depth_timeout'), "')"]),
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
            'lateral_velocity_scale': PythonExpression(
                ["float('", LaunchConfiguration('lateral_velocity_scale'), "')"]),
            'lateral_velocity_limit': PythonExpression(
                ["float('", LaunchConfiguration('lateral_velocity_limit'), "')"]),
            'angular_velocity_scale': PythonExpression(
                ["float('", LaunchConfiguration('angular_velocity_scale'), "')"]),
            'angular_velocity_limit': PythonExpression(
                ["float('", LaunchConfiguration('angular_velocity_limit'), "')"]),
            'use_fixed_hidden_state': PythonExpression(
                ["'true' == '", LaunchConfiguration('use_fixed_hidden_state'), "'"]),
            'fixed_hidden_state_path': LaunchConfiguration('fixed_hidden_state_path'),
            'use_cloud_door_detector': PythonExpression(
                ["'true' == '", LaunchConfiguration('use_cloud_door_detector'), "'"]),
            'cloud_door_topic': LaunchConfiguration('cloud_door_topic'),
            'cloud_door_lookahead': PythonExpression(
                ["float('", LaunchConfiguration('cloud_door_lookahead'), "')"]),
        }],
        arguments=['--vae-path', LaunchConfiguration('vae_encoder')],
        remappings=[
            ('/path_manager/path_manager_ros/nav_vel', LaunchConfiguration('cmd_vel_topic')),
            ('/dlio/odom_node/odom', LaunchConfiguration('odom_topic')),
        ],
    )

    camera_tf_node = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='sru_camera_link_tf',
        output='screen',
        arguments=['0.34', '0.0', '0.25', '0.0', '0.0', '0.0', 'base_link', 'camera_link'],
        condition=IfCondition(LaunchConfiguration('enable_camera_tf')),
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
        odom_twist_frame_arg,
        depth_topic_arg,
        enable_camera_arg,
        camera_config_arg,
        enable_camera_tf_arg,
        camera_startup_delay_arg,
        startup_depth_timeout_arg,
        min_depth_arg,
        max_depth_arg,
        vae_encoder_arg,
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
        lateral_velocity_scale_arg,
        lateral_velocity_limit_arg,
        angular_velocity_scale_arg,
        angular_velocity_limit_arg,
        use_fixed_hidden_state_arg,
        fixed_hidden_state_path_arg,
        use_cloud_door_detector_arg,
        cloud_door_topic_arg,
        cloud_door_lookahead_arg,
        # RealSense starts first; the SRU controller starts after camera_startup_delay
        # (skipped when enable_camera:=false) so startup health checks see depth frames.
        TimerAction(
            period=PythonExpression([
                "0.0 if '", LaunchConfiguration('enable_camera'),
                "'.strip().lower() in ('false', '0', 'no', 'off') else float('",
                LaunchConfiguration('camera_startup_delay'), "')"]),
            actions=[global_node],
        ),
        OpaqueFunction(function=_camera_node),
        camera_tf_node,
    ])
