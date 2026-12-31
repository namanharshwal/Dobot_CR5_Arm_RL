# Copyright (c) 2026 Ethical Robotics — NAMAN HARSHWAL. All Rights Reserved.
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from moveit_configs_utils import MoveItConfigsBuilder


def generate_launch_description():
    sim_mode_arg = DeclareLaunchArgument(
        'sim_mode',
        default_value='false',
        description='Run without calling hardware-only dobot_bringup_ros2 services',
    )

    moveit_config = MoveItConfigsBuilder('cr5_robot', package_name='cr5_moveit').to_moveit_configs()

    node = Node(
        package='cr5_cpp_tasks',
        executable='safe_multi_task_cpp',
        name='safe_multi_task_cpp',
        output='screen',
        parameters=[
            moveit_config.robot_description,
            moveit_config.robot_description_semantic,
            moveit_config.robot_description_kinematics,
            moveit_config.joint_limits,
            {'sim_mode': ParameterValue(LaunchConfiguration('sim_mode'), value_type=bool)},
        ],
    )

    return LaunchDescription([sim_mode_arg, node])
