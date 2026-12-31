# Copyright (c) 2026 Ethical Robotics — NAMAN HARSHWAL. All Rights Reserved.
"""Update gazebo_lab.launch.py to display /lab_robot_description in RViz2."""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, RegisterEventHandler
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg = get_package_share_directory('cr5_lab_description')
    world_path = os.path.join(pkg, 'worlds', 'assembly_lab.sdf')
    gz_urdf_path = os.path.join(pkg, 'urdf', 'cr5_lab_gz.urdf')
    rviz_urdf_path = os.path.join(pkg, 'urdf', 'cr5_lab_rviz.urdf')
    rviz_cfg = os.path.join(pkg, 'rviz', 'cr5_lab_gz.rviz')

    with open(gz_urdf_path, 'r', encoding='utf-8') as f:
        gz_robot_desc = f.read()
    with open(rviz_urdf_path, 'r', encoding='utf-8') as f:
        rviz_robot_desc = f.read()

    launch_rviz = LaunchConfiguration('rviz', default='true')

    gz_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py')
        ),
        launch_arguments={'gz_args': f'-r {world_path}'}.items(),
    )

    rsp_gz = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        parameters=[{'robot_description': gz_robot_desc, 'use_sim_time': True}],
        output='screen',
    )

    rsp_rviz = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='rviz_lab_state_publisher',
        parameters=[{'robot_description': rviz_robot_desc, 'use_sim_time': True}],
        remappings=[('robot_description', '/lab_robot_description')],
        output='screen',
    )

    spawn = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=['-topic', '/robot_description', '-name', 'cr5_lab', '-allow_renaming', 'true'],
        output='screen',
    )

    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        arguments=['/clock@rosgraph_msgs/msg/Clock[ignition.msgs.Clock'],
        output='screen',
    )

    jsb_spawner = Node(
        package='controller_manager',
        executable='spawner',
        arguments=['joint_state_broadcaster', '--controller-manager', '/controller_manager'],
        output='screen',
    )

    arm_spawner = Node(
        package='controller_manager',
        executable='spawner',
        arguments=['cr5_group_controller', '--controller-manager', '/controller_manager'],
        output='screen',
    )

    rviz = Node(
        package='rviz2',
        executable='rviz2',
        arguments=['-d', rviz_cfg],
        parameters=[{'use_sim_time': True}],
        condition=IfCondition(launch_rviz),
        output='screen',
    )

    return LaunchDescription([
        DeclareLaunchArgument('rviz', default_value='true', description='Also launch RViz2 synced with Gazebo'),
        gz_sim,
        bridge,
        rsp_gz,
        spawn,
        RegisterEventHandler(OnProcessExit(target_action=spawn, on_exit=[jsb_spawner])),
        RegisterEventHandler(OnProcessExit(target_action=jsb_spawner, on_exit=[arm_spawner])),
        rsp_rviz,
        rviz,
    ])
