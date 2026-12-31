# Copyright (c) 2026 Ethical Robotics — NAMAN HARSHWAL. All Rights Reserved.
cmake_minimum_required(VERSION 3.8)
project(cr5_cpp_tasks)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(moveit_ros_planning_interface REQUIRED)
find_package(moveit_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(shape_msgs REQUIRED)
find_package(dobot_msgs_v4 REQUIRED)

add_executable(safe_multi_task_cpp src/safe_multi_task_cpp.cpp)
ament_target_dependencies(safe_multi_task_cpp
  rclcpp
  moveit_ros_planning_interface
  moveit_msgs
  geometry_msgs
  shape_msgs
  dobot_msgs_v4
)

install(TARGETS safe_multi_task_cpp
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY launch
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
