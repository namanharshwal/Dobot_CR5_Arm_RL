# Copyright (c) 2026 Ethical Robotics — NAMAN HARSHWAL. All Rights Reserved.
"""Launch RViz2 showing the calibrated NIMS University Dobot CR5 Assembly Station."""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg = get_package_share_directory('cr5_lab_description')
    urdf_path = os.path.join(pkg, 'urdf', 'cr5_lab_rviz.urdf')
    rviz_cfg = os.path.join(pkg, 'rviz', 'cr5_lab.rviz')
    with open(urdf_path, 'r', encoding='utf-8') as f:
        robot_description = f.read()

    use_gui = LaunchConfiguration('gui', default='true')

    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true', description='Launch joint_state_publisher_gui'),
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            parameters=[{'robot_description': robot_description}],
            output='screen',
        ),
        Node(
            package='joint_state_publisher_gui',
            executable='joint_state_publisher_gui',
            condition=IfCondition(use_gui),
            output='screen',
        ),
        Node(
            package='rviz2',
            executable='rviz2',
            arguments=['-d', rviz_cfg],
            output='screen',
        ),
    ])
