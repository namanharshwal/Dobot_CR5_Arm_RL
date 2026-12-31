#!/usr/bin/env python3
# Copyright (c) 2026 Ethical Robotics — NAMAN HARSHWAL. All Rights Reserved.
"""Safe autonomous multi-task Python runner for Dobot CR5 (works in MoveIt2 sim and live hardware)."""

import copy
import math
import sys
import time

import rclpy
from dobot_msgs_v4.msg import RobotStatus
from dobot_msgs_v4.srv import AccJ, ClearError, EnableRobot, SpeedFactor, VelJ
from geometry_msgs.msg import Pose
from moveit_msgs.action import ExecuteTrajectory, MoveGroup
from moveit_msgs.msg import (
    CollisionObject,
    Constraints,
    JointConstraint,
    MotionPlanRequest,
    PlanningOptions,
)
from moveit_msgs.srv import GetCartesianPath, GetPositionFK
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive

JOINT_NAMES = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6']


class CR5TaskRunner(Node):
    """Coordinates MoveIt2 planning/execution with Dobot CR5 speed and safety services."""

    def __init__(self):
        super().__init__('safe_multi_task_py')
        self.declare_parameter('sim_mode', False)
        self.sim_mode = bool(self.get_parameter('sim_mode').value)

        self.joints_rad = None
        self.status = None

        self.create_subscription(JointState, '/joint_states', self._joint_cb, 10)
        self.create_subscription(RobotStatus, '/dobot_msgs_v4/msg/RobotStatus', self._status_cb, 10)

        self.move_ac = ActionClient(self, MoveGroup, '/move_action')
        self.exec_ac = ActionClient(self, ExecuteTrajectory, '/execute_trajectory')
        self.fk_cli = self.create_client(GetPositionFK, '/compute_fk')
        self.cart_cli = self.create_client(GetCartesianPath, '/compute_cartesian_path')
        self.collision_pub = self.create_publisher(CollisionObject, '/collision_object', 10)

        self.clear_cli = self.create_client(ClearError, '/dobot_bringup_ros2/srv/ClearError')
        self.enable_cli = self.create_client(EnableRobot, '/dobot_bringup_ros2/srv/EnableRobot')
        self.speed_cli = self.create_client(SpeedFactor, '/dobot_bringup_ros2/srv/SpeedFactor')
        self.velj_cli = self.create_client(VelJ, '/dobot_bringup_ros2/srv/VelJ')
        self.accj_cli = self.create_client(AccJ, '/dobot_bringup_ros2/srv/AccJ')

    def _joint_cb(self, msg: JointState):
        if len(msg.position) >= 6:
            self.joints_rad = list(msg.position[:6])

    def _status_cb(self, msg: RobotStatus):
        self.status = msg

    def spin_until(self, predicate, timeout_sec: float = 15.0) -> bool:
        deadline = time.monotonic() + timeout_sec
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
            if predicate():
                return True
        return False

    def call_service(self, client, req, timeout_sec: float = 5.0):
        if not client.wait_for_service(timeout_sec=3.0):
            raise RuntimeError(f'Service unavailable: {client.srv_name}')
        fut = client.call_async(req)
        if not self.spin_until(fut.done, timeout_sec=timeout_sec):
            raise RuntimeError(f'Service timed out: {client.srv_name}')
        return fut.result()

    def ensure_ready(self):
        mode_str = 'SIMULATION' if self.sim_mode else 'LIVE HARDWARE'
        self.get_logger().info(f'Starting CR5 Python multi-task runner in {mode_str} mode')

        if not self.spin_until(lambda: self.joints_rad is not None, timeout_sec=15.0):
            raise RuntimeError('Timed out waiting for /joint_states')
        if not self.move_ac.wait_for_server(timeout_sec=15.0):
            raise RuntimeError('/move_action server not ready')
        if not self.exec_ac.wait_for_server(timeout_sec=15.0):
            raise RuntimeError('/execute_trajectory server not ready')

        if self.sim_mode:
            return

        if not self.spin_until(lambda: self.status is not None, timeout_sec=10.0):
            raise RuntimeError('Timed out waiting for /dobot_msgs_v4/msg/RobotStatus')
        if not self.status.is_connected:
            raise RuntimeError('CR5 hardware is disconnected')
        if not self.status.is_enable:
            self.call_service(self.clear_cli, ClearError.Request())
            self.call_service(self.enable_cli, EnableRobot.Request())
            time.sleep(0.5)

    def publish_ground_plane(self):
        obj = CollisionObject()
        obj.header.frame_id = 'base_link'
        obj.header.stamp = self.get_clock().now().to_msg()
        obj.id = 'ground_plane'
        box = SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[2.0, 2.0, 0.05])
        pose = Pose()
        pose.position.z = -0.025
        pose.orientation.w = 1.0
        obj.primitives.append(box)
        obj.primitive_poses.append(pose)
        obj.operation = CollisionObject.ADD
        self.collision_pub.publish(obj)
        rclpy.spin_once(self, timeout_sec=0.1)

    def set_speed(self, speed_factor: int, vel_j: int, acc_j: int, moveit_scale: float):
        """Apply both hardware speed settings (SpeedFactor/VelJ/AccJ) and MoveIt scaling."""
        self.current_vel_scale = max(0.05, min(1.0, float(moveit_scale)))
        if self.sim_mode:
            self.get_logger().info(f'[SIM] MoveIt scaling set to {self.current_vel_scale:.2f}')
            return

        r1 = self.call_service(self.speed_cli, SpeedFactor.Request(ratio=int(speed_factor)))
        r2 = self.call_service(self.velj_cli, VelJ.Request(r=int(vel_j)))
        r3 = self.call_service(self.accj_cli, AccJ.Request(r=int(acc_j)))
        self.get_logger().info(
            f'Speed set -> SpeedFactor({speed_factor})={r1.res}, '
            f'SpeedJ({vel_j})={r2.res}, AccJ({acc_j})={r3.res}, MoveIt={self.current_vel_scale:.2f}'
        )

    def _send_action_and_wait(self, action_client, goal, label: str, timeout_sec: float = 45.0):
        t0 = time.monotonic()
        send_fut = action_client.send_goal_async(goal)
        if not self.spin_until(send_fut.done, timeout_sec=10.0):
            raise RuntimeError(f'[{label}] send_goal timed out')
        gh = send_fut.result()
        if not gh or not gh.accepted:
            raise RuntimeError(f'[{label}] goal rejected')
        res_fut = gh.get_result_async()
        if not self.spin_until(res_fut.done, timeout_sec=timeout_sec):
            raise RuntimeError(f'[{label}] execution timed out')
        dt = time.monotonic() - t0
        result = res_fut.result().result
        if result.error_code.val != 1:
            raise RuntimeError(f'[{label}] failed with MoveIt error_code={result.error_code.val}')
        for _ in range(8):
            rclpy.spin_once(self, timeout_sec=0.05)
        return dt

    def move_joints_rad(self, target_rad, label: str) -> float:
        req = MotionPlanRequest()
        req.group_name = 'cr5_group'
        req.allowed_planning_time = 5.0
        req.num_planning_attempts = 3
        req.max_velocity_scaling_factor = self.current_vel_scale
        req.max_acceleration_scaling_factor = self.current_vel_scale

        constraints = Constraints()
        for name, pos in zip(JOINT_NAMES, target_rad):
            jc = JointConstraint(
                joint_name=name,
                position=float(pos),
                tolerance_above=0.005,
                tolerance_below=0.005,
                weight=1.0,
            )
            constraints.joint_constraints.append(jc)
        req.goal_constraints.append(constraints)

        goal = MoveGroup.Goal(request=req, planning_options=PlanningOptions(plan_only=False))
        dt = self._send_action_and_wait(self.move_ac, goal, label)

        live_deg = [round(math.degrees(r), 2) for r in self.joints_rad]
        tgt_deg = [round(math.degrees(r), 2) for r in target_rad]
        err = max(abs(a - b) for a, b in zip(live_deg, tgt_deg))
        self.get_logger().info(
            f'[{label}] DONE in {dt:.2f}s | joints_deg={live_deg} | max_err={err:.2f} deg'
        )
        return dt

    def get_link6_pose(self) -> Pose:
        req = GetPositionFK.Request()
        req.header.frame_id = 'base_link'
        req.fk_link_names = ['Link6']
        req.robot_state.joint_state.name = JOINT_NAMES
        req.robot_state.joint_state.position = list(self.joints_rad)
        resp = self.call_service(self.fk_cli, req)
        if resp.error_code.val != 1 or not resp.pose_stamped:
            raise RuntimeError(f'/compute_fk failed: error_code={resp.error_code.val}')
        return resp.pose_stamped[0].pose

    def move_cartesian(self, waypoints, label: str) -> float:
        req = GetCartesianPath.Request()
        req.header.frame_id = 'base_link'
        req.start_state.joint_state.name = JOINT_NAMES
        req.start_state.joint_state.position = list(self.joints_rad)
        req.group_name = 'cr5_group'
        req.link_name = 'Link6'
        req.waypoints = waypoints
        req.max_step = 0.01
        req.jump_threshold = 0.0
        req.avoid_collisions = True

        resp = self.call_service(self.cart_cli, req)
        self.get_logger().info(
            f'[{label}] Cartesian path fraction={resp.fraction:.2f}, '
            f'points={len(resp.solution.joint_trajectory.points)}'
        )
        if resp.error_code.val != 1 or resp.fraction < 0.99:
            raise RuntimeError(
                f'[{label}] incomplete Cartesian path: err={resp.error_code.val}, fraction={resp.fraction:.2f}'
            )

        dt = self._send_action_and_wait(
            self.exec_ac, ExecuteTrajectory.Goal(trajectory=resp.solution), label
        )
        self.get_logger().info(f'[{label}] Cartesian execution DONE in {dt:.2f}s')
        return dt


def main(args=None):
    rclpy.init(args=args)
    runner = CR5TaskRunner()
    try:
        runner.ensure_ready()
        runner.publish_ground_plane()

        start_rad = list(runner.joints_rad)
        start_deg = [round(math.degrees(r), 2) for r in start_rad]
        runner.get_logger().info(f'Recorded safe start pose (deg): {start_deg}')

        # Task 1: Slow move (+10 deg J1, +12 deg J6) at 15% speed
        offset_rad = list(start_rad)
        offset_rad[0] += math.radians(10.0)
        offset_rad[5] += math.radians(12.0)
        runner.set_speed(speed_factor=15, vel_j=25, acc_j=25, moveit_scale=0.15)
        dt_slow = runner.move_joints_rad(offset_rad, 'TASK1_SLOW_15PCT')
        time.sleep(0.4)

        # Task 2: Faster return over the exact same distance at 50% speed
        runner.set_speed(speed_factor=50, vel_j=80, acc_j=80, moveit_scale=0.50)
        dt_fast = runner.move_joints_rad(start_rad, 'TASK2_FAST_50PCT')
        time.sleep(0.4)

        # Task 3: Cartesian Z lift (+3.5 cm) and lower back at 25% speed
        runner.set_speed(speed_factor=25, vel_j=40, acc_j=40, moveit_scale=0.25)
        base_pose = runner.get_link6_pose()
        up_pose = copy.deepcopy(base_pose)
        up_pose.position.z += 0.035
        dt_cart = runner.move_cartesian([up_pose, base_pose], 'TASK3_CARTESIAN_LIFT_25PCT')

        # Ensure exact return to start pose at safe 20% speed
        runner.set_speed(speed_factor=20, vel_j=30, acc_j=30, moveit_scale=0.20)
        end_err = max(abs(math.degrees(a - b)) for a, b in zip(runner.joints_rad, start_rad))
        if end_err > 0.6:
            runner.move_joints_rad(start_rad, 'FINAL_ALIGN_HOME')

        runner.get_logger().info(
            f'PYTHON MULTI-TASK SUMMARY: Task1(15%)={dt_slow:.2f}s, '
            f'Task2(50%)={dt_fast:.2f}s, Task3(Cartesian)={dt_cart:.2f}s'
        )
        return 0
    except Exception as exc:
        runner.get_logger().error(f'Python multi-task failed: {exc}')
        return 1
    finally:
        runner.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    sys.exit(main())
