#!/usr/bin/env python3
# Copyright (c) 2026 Ethical Robotics — NAMAN HARSHWAL. All Rights Reserved.
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from control_msgs.action import FollowJointTrajectory
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration
import math

class CustomTrajectoryController(Node):
    def __init__(self):
        super().__init__('custom_trajectory_controller')
        self.get_logger().info('🤖 Custom Trajectory Controller Node Started')
        
        # Action client for the Dobot CR5 Controller
        self._action_client = ActionClient(
            self, 
            FollowJointTrajectory, 
            '/cr5_group_controller/follow_joint_trajectory'
        )

    def send_goal(self, target_joints_deg, duration_sec=5.0):
        """
        Sends a joint trajectory goal to the robot.
        target_joints_deg: list of 6 joint angles in degrees
        duration_sec: how long the movement should take (for safety, default is slow)
        """
        self.get_logger().info(f'⏳ Waiting for Action Server...')
        self._action_client.wait_for_server()
        
        goal_msg = FollowJointTrajectory.Goal()
        trajectory = JointTrajectory()
        trajectory.joint_names = [
            'joint1', 'joint2', 'joint3', 
            'joint4', 'joint5', 'joint6'
        ]
        
        # Create a single target waypoint
        point = JointTrajectoryPoint()
        # Convert degrees to radians for standard ROS 2 messaging
        point.positions = [math.radians(j) for j in target_joints_deg]
        
        # Calculate time from start based on safety duration
        sec = int(duration_sec)
        nanosec = int((duration_sec - sec) * 1e9)
        point.time_from_start = Duration(sec=sec, nanosec=nanosec)
        
        trajectory.points.append(point)
        goal_msg.trajectory = trajectory
        
        self.get_logger().info(f'🚀 Sending trajectory goal: {target_joints_deg} degrees')
        self.get_logger().info(f'⏱️  Target duration: {duration_sec} seconds (Velocity scaled)')
        
        self._send_goal_future = self._action_client.send_goal_async(
            goal_msg, 
            feedback_callback=self.feedback_callback
        )
        self._send_goal_future.add_done_callback(self.goal_response_callback)

    def feedback_callback(self, feedback_msg):
        # We can add feedback processing here if the server supports it
        pass

    def goal_response_callback(self, future):
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().error('❌ Goal rejected by action server')
            return

        self.get_logger().info('✅ Goal accepted, executing...')
        self._get_result_future = goal_handle.get_result_async()
        self._get_result_future.add_done_callback(self.get_result_callback)

    def get_result_callback(self, future):
        result = future.result().result
        if result.error_code == FollowJointTrajectory.Result.SUCCESSFUL:
            self.get_logger().info('🎉 Movement executed successfully!')
        else:
            self.get_logger().error(f'⚠️ Movement failed with error code: {result.error_code}')
        
        # Shutdown after completing the task
        rclpy.shutdown()

def main(args=None):
    rclpy.init(args=args)
    node = CustomTrajectoryController()
    
    # ---------------------------------------------------------
    # 🎯 DEFINE YOUR CUSTOM TARGET POSITION HERE
    # Joint limits reminder:
    # J1: [-180, 180] | J2: [-120, 90] | J3: [-160, 160]
    # J4: [-180, 180] | J5: [-180, 180] | J6: [-180, 180]
    # ---------------------------------------------------------
    target_position_degrees = [0.0, 10.0, 20.0, 0.0, 0.0, 0.0]
    
    # Duration of 5.0 seconds forces the arm to move slowly (approx 10-20% speed)
    # This acts as our programmatic velocity limit for safety.
    safety_duration_seconds = 5.0 
    
    try:
        node.send_goal(target_position_degrees, safety_duration_seconds)
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('Script interrupted by user.')
    except rclpy.executors.ExternalShutdownException:
        pass
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()

if __name__ == '__main__':
    main()
