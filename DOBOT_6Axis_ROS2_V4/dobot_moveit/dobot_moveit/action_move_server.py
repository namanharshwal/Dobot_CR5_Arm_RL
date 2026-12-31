#!/usr/bin/env python3
# Modifications Copyright (c) 2026 Ethical Robotics — NAMAN HARSHWAL. Upstream notices preserved.
# -*- coding: utf-8 -*-
"""ROS 2 FollowJointTrajectory action server bridging MoveIt2 to Dobot CR5 MovJ."""

import math
import os
import threading
import time

import rclpy
from control_msgs.action import FollowJointTrajectory
from dobot_msgs_v4.msg import RobotStatus
from dobot_msgs_v4.srv import EnableRobot, MovJ, RobotMode, Stop
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory

EXPECTED_JOINTS = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6']


class FollowJointTrajectoryServer(Node):
    """Bridges MoveIt2 FollowJointTrajectory goals to Dobot CR5 joint-mode MovJ calls."""

    def __init__(self):
        super().__init__('dobot_group_controller')
        name = os.getenv('DOBOT_TYPE') or 'cr5'
        self._cb_group = ReentrantCallbackGroup()

        self._state_lock = threading.Lock()
        self._current_joints_rad = None
        self._last_joint_time = 0.0
        self._robot_status = None

        self._joint_sub = self.create_subscription(
            JointState,
            '/joint_states_robot',
            self._joint_state_cb,
            10,
            callback_group=self._cb_group,
        )
        self._status_sub = self.create_subscription(
            RobotStatus,
            '/dobot_msgs_v4/msg/RobotStatus',
            self._status_cb,
            10,
            callback_group=self._cb_group,
        )

        self.EnableRobot_l = self.create_client(
            EnableRobot, '/dobot_bringup_ros2/srv/EnableRobot', callback_group=self._cb_group
        )
        self.MovJ_l = self.create_client(
            MovJ, '/dobot_bringup_ros2/srv/MovJ', callback_group=self._cb_group
        )
        self.Stop_l = self.create_client(
            Stop, '/dobot_bringup_ros2/srv/Stop', callback_group=self._cb_group
        )
        self.RobotMode_l = self.create_client(
            RobotMode, '/dobot_bringup_ros2/srv/RobotMode', callback_group=self._cb_group
        )

        while rclpy.ok() and not self.MovJ_l.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('Waiting for /dobot_bringup_ros2/srv/MovJ service...')

        self._action_server = ActionServer(
            self,
            FollowJointTrajectory,
            f'/{name}_group_controller/follow_joint_trajectory',
            execute_callback=self.execute_callback,
            goal_callback=self.goal_callback,
            cancel_callback=self.cancel_callback,
            callback_group=self._cb_group,
        )
        self.get_logger().info(
            f'FollowJointTrajectory Action Server (MovJ joint=True mode) ready on '
            f'/{name}_group_controller/follow_joint_trajectory'
        )

    def _joint_state_cb(self, msg: JointState):
        if len(msg.position) >= 6:
            with self._state_lock:
                self._current_joints_rad = list(msg.position[:6])
                self._last_joint_time = time.monotonic()

    def _status_cb(self, msg: RobotStatus):
        with self._state_lock:
            self._robot_status = msg

    def _get_current_joints_deg(self):
        with self._state_lock:
            if self._current_joints_rad is None:
                return None, None
            return [math.degrees(r) for r in self._current_joints_rad], list(self._current_joints_rad)

    def _call_service_sync(self, client, req, timeout_sec: float = 5.0):
        if not client.wait_for_service(timeout_sec=2.0):
            return False, None
        future = client.call_async(req)
        done = threading.Event()
        future.add_done_callback(lambda _: done.set())
        if not done.wait(timeout=timeout_sec):
            return False, None
        try:
            return True, future.result()
        except Exception as exc:
            self.get_logger().error(f'Service call exception: {exc}')
            return False, None

    def _stop_robot(self):
        ok, resp = self._call_service_sync(self.Stop_l, Stop.Request(), timeout_sec=2.0)
        if not ok or resp is None or resp.res != 0:
            self.get_logger().warn('Stop service call failed or returned non-zero')

    def goal_callback(self, goal_request):
        if not goal_request.trajectory.points:
            self.get_logger().warn('Rejected empty trajectory goal')
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def cancel_callback(self, goal_handle):
        self.get_logger().info('Cancel request received; stopping robot')
        return CancelResponse.ACCEPT

    def _extract_ordered_waypoints(self, trajectory: JointTrajectory):
        names = list(trajectory.joint_names)
        if names:
            try:
                index_map = [names.index(j) for j in EXPECTED_JOINTS]
            except ValueError as exc:
                raise ValueError(f'Missing expected joint in trajectory.joint_names={names}: {exc}')
        else:
            index_map = list(range(6))

        waypoints = []
        for pt in trajectory.points:
            if len(pt.positions) < 6:
                raise ValueError(f'Trajectory point has fewer than 6 positions: {pt.positions}')
            t_sec = pt.time_from_start.sec + pt.time_from_start.nanosec * 1e-9
            deg = [math.degrees(pt.positions[idx]) for idx in index_map]
            waypoints.append((t_sec, deg))
        return waypoints

    def _sample_keyframes(self, waypoints, curr_deg):
        # Skip initial waypoint if robot is already there (MoveIt includes current state at t=0)
        if len(waypoints) > 1 and curr_deg is not None:
            start_err = max(abs(a - b) for a, b in zip(curr_deg, waypoints[0][1]))
            if start_err < 1.0:
                waypoints = waypoints[1:]

        if len(waypoints) <= 1:
            return waypoints

        # Keep spaced intermediate keyframes (>= 5 deg apart, >= 2.5 deg before target)
        # so short Cartesian moves don't stall V3's CP=50 lookahead on micro-steps.
        target_deg = waypoints[-1][1]
        selected = []
        last_kept_deg = curr_deg if curr_deg is not None else waypoints[0][1]

        step = max(1, len(waypoints) // 6)
        for idx in range(0, len(waypoints) - 1, step):
            cand_deg = waypoints[idx][1]
            dist_prev = max(abs(a - b) for a, b in zip(cand_deg, last_kept_deg))
            dist_end = max(abs(a - b) for a, b in zip(cand_deg, target_deg))
            if dist_prev >= 5.0 and dist_end >= 2.5:
                selected.append(waypoints[idx])
                last_kept_deg = cand_deg

        selected.append(waypoints[-1])
        return selected

    def _abort(self, goal_handle, code: int, msg: str):
        self.get_logger().error(msg)
        goal_handle.abort()
        res = FollowJointTrajectory.Result()
        res.error_code = code
        res.error_string = msg
        return res

    def execute_callback(self, goal_handle):
        self.get_logger().info('Received a new trajectory goal!')
        with self._state_lock:
            status = self._robot_status

        if status is not None and status.is_connected and not status.is_enable:
            deadline = time.monotonic() + 0.5
            while rclpy.ok() and time.monotonic() < deadline:
                time.sleep(0.02)
                with self._state_lock:
                    status = self._robot_status
                if status is not None and status.is_enable:
                    break

        if status is not None:
            if not status.is_connected:
                return self._abort(
                    goal_handle,
                    FollowJointTrajectory.Result.INVALID_GOAL,
                    'CR5 hardware is not connected (check IP / Ethernet cable).',
                )
            if not status.is_enable:
                ok_m, resp_m = self._call_service_sync(self.RobotMode_l, RobotMode.Request(), timeout_sec=1.5)
                mode_info = (
                    f'RobotMode={resp_m.robot_return} (res={resp_m.res})'
                    if ok_m and resp_m is not None
                    else 'RobotMode unavailable'
                )
                return self._abort(
                    goal_handle,
                    FollowJointTrajectory.Result.INVALID_GOAL,
                    f'CR5 is not enabled ({mode_info})! Call /dobot_bringup_ros2/srv/EnableRobot first.',
                )

        try:
            waypoints = self._extract_ordered_waypoints(goal_handle.request.trajectory)
        except ValueError as exc:
            return self._abort(goal_handle, FollowJointTrajectory.Result.INVALID_JOINTS, str(exc))

        curr_deg, _ = self._get_current_joints_deg()
        keyframes = self._sample_keyframes(waypoints, curr_deg)
        self.get_logger().info(
            f'Trajectory points: {len(waypoints)}, executing {len(keyframes)} MovJ keyframes'
        )

        prev_time = 0.0
        for idx, (t_sec, joints_deg) in enumerate(keyframes):
            if goal_handle.is_cancel_requested:
                self._stop_robot()
                goal_handle.canceled()
                return FollowJointTrajectory.Result(error_code=0)

            is_last = idx == len(keyframes) - 1
            req = MovJ.Request()
            req.mode = True  # True = joint mode (joint={j1..j6} in degrees)
            req.a = float(joints_deg[0])
            req.b = float(joints_deg[1])
            req.c = float(joints_deg[2])
            req.d = float(joints_deg[3])
            req.e = float(joints_deg[4])
            req.f = float(joints_deg[5])
            req.param_value = [] if is_last else ['CP=50']

            self.get_logger().info(
                f'Keyframe {idx + 1}/{len(keyframes)}: {[round(j, 2) for j in joints_deg]}'
            )
            ok, resp = self._call_service_sync(self.MovJ_l, req, timeout_sec=5.0)
            if not ok or resp is None:
                self._stop_robot()
                return self._abort(
                    goal_handle,
                    FollowJointTrajectory.Result.PATH_TOLERANCE_VIOLATED,
                    f'MovJ service timed out at keyframe {idx + 1}',
                )
            if resp.res != 0:
                self._stop_robot()
                return self._abort(
                    goal_handle,
                    FollowJointTrajectory.Result.PATH_TOLERANCE_VIOLATED,
                    f'Dobot CR5 rejected MovJ at keyframe {idx + 1}: '
                    f'ErrorID={resp.res}, robot_return={resp.robot_return} '
                    '(verify TCP Remote Mode and ClearError/EnableRobot)',
                )

            if not is_last:
                seg_dt = max(0.0, t_sec - prev_time)
                prev_time = t_sec
                step_wait = min(0.25, max(0.05, seg_dt * 0.4))
                end_wait = time.monotonic() + step_wait
                while time.monotonic() < end_wait:
                    if goal_handle.is_cancel_requested:
                        self._stop_robot()
                        goal_handle.canceled()
                        return FollowJointTrajectory.Result(error_code=0)
                    time.sleep(0.025)

        # Wait for the physical CR5 to reach the final waypoint
        target_deg = keyframes[-1][1]
        target_rad = [math.radians(d) for d in target_deg]
        expected_dur = max(1.0, keyframes[-1][0])
        max_wait = max(expected_dur * 4.0 + 5.0, 20.0)

        start_wait = time.monotonic()
        settled_ticks = 0
        last_motion_time = start_wait
        last_sample_deg = curr_deg

        feedback_msg = FollowJointTrajectory.Feedback()
        feedback_msg.joint_names = EXPECTED_JOINTS
        feedback_msg.desired.positions = target_rad

        while rclpy.ok():
            if goal_handle.is_cancel_requested:
                self._stop_robot()
                goal_handle.canceled()
                return FollowJointTrajectory.Result(error_code=0)

            now = time.monotonic()
            elapsed = now - start_wait
            live_deg, live_rad = self._get_current_joints_deg()

            if live_deg is not None:
                feedback_msg.actual.positions = live_rad
                feedback_msg.error.positions = [t - a for t, a in zip(target_rad, live_rad)]
                goal_handle.publish_feedback(feedback_msg)

                max_err = max(abs(a - t) for a, t in zip(live_deg, target_deg))
                if max_err <= 0.6:
                    settled_ticks += 1
                    if settled_ticks >= 2:
                        break
                else:
                    settled_ticks = 0

                if last_sample_deg is not None:
                    delta = max(abs(a - b) for a, b in zip(live_deg, last_sample_deg))
                    if delta > 0.15:
                        last_motion_time = now
                        last_sample_deg = live_deg
                else:
                    last_sample_deg = live_deg

                # Abort cleanly if robot stalls away from target (e.g. local mode / E-stop)
                if max_err > 1.2 and (now - last_motion_time) > 8.0:
                    return self._abort(
                        goal_handle,
                        FollowJointTrajectory.Result.GOAL_TOLERANCE_VIOLATED,
                        f'CR5 stopped moving before reaching target (max_err={max_err:.2f} deg). '
                        'Check TCP Remote Mode, SpeedFactor, or controller alarms.',
                    )
            else:
                if elapsed >= expected_dur:
                    break

            if elapsed > max_wait:
                self._stop_robot()
                return self._abort(
                    goal_handle,
                    FollowJointTrajectory.Result.GOAL_TOLERANCE_VIOLATED,
                    f'Timed out waiting {max_wait:.1f}s for CR5 to reach target.',
                )

            time.sleep(0.05)

        self.get_logger().info('Trajectory execution completed successfully!')
        goal_handle.succeed()
        result = FollowJointTrajectory.Result()
        result.error_code = FollowJointTrajectory.Result.SUCCESSFUL
        return result


def main(args=None):
    rclpy.init(args=args)
    server = FollowJointTrajectoryServer()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(server)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        server.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
