#!/usr/bin/env python3
# Copyright (c) 2026 Ethical Robotics — NAMAN HARSHWAL. All Rights Reserved.
"""Publish the safety table collision object into MoveIt's planning scene and exit cleanly."""

import time

import rclpy
from geometry_msgs.msg import Pose
from moveit_msgs.msg import CollisionObject
from rclpy.node import Node
from shape_msgs.msg import SolidPrimitive


class CollisionObjectPublisher(Node):
    """Publishes a ground_plane table box to /collision_object once MoveIt subscribes."""

    def __init__(self):
        super().__init__('add_collision_objects')
        self.publisher_ = self.create_publisher(CollisionObject, '/collision_object', 10)
        self.get_logger().info('Collision objects publisher started')

    def publish_table(self):
        obj = CollisionObject()
        obj.header.frame_id = 'base_link'
        obj.header.stamp = self.get_clock().now().to_msg()
        obj.id = 'ground_plane'

        primitive = SolidPrimitive()
        primitive.type = SolidPrimitive.BOX
        primitive.dimensions = [2.0, 2.0, 0.05]

        pose = Pose()
        pose.position.x = 0.0
        pose.position.y = 0.0
        pose.position.z = -0.025
        pose.orientation.w = 1.0

        obj.primitives.append(primitive)
        obj.primitive_poses.append(pose)
        obj.operation = CollisionObject.ADD

        self.publisher_.publish(obj)
        self.get_logger().info('Collision object added: ground_plane')


def main(args=None):
    rclpy.init(args=args)
    node = CollisionObjectPublisher()
    try:
        # Wait up to 5s for move_group / RViz to subscribe on /collision_object
        deadline = time.monotonic() + 5.0
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
            if node.publisher_.get_subscription_count() > 0:
                break

        # Publish twice briefly so late DDS matching still catches it cleanly
        for _ in range(2):
            node.publish_table()
            rclpy.spin_once(node, timeout_sec=0.1)
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
