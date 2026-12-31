#!/usr/bin/env python3
# Copyright (c) 2026 Ethical Robotics — NAMAN HARSHWAL. All Rights Reserved.
"""Publish the calibrated NIMS Assembly Station fixtures as MoveIt2 CollisionObjects (base_link frame)."""

import math
from pathlib import Path

import rclpy
import yaml
from geometry_msgs.msg import Pose
from moveit_msgs.msg import CollisionObject
from rclpy.node import Node
from shape_msgs.msg import SolidPrimitive


LAYOUT = Path(__file__).resolve().parent.parent / 'config' / 'lab_layout.yaml'


def _box_co(frame_id, cid, size, xyz):
    co = CollisionObject()
    co.header.frame_id = frame_id
    co.id = cid
    co.primitives.append(SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[float(v) for v in size]))
    p = Pose()
    p.position.x, p.position.y, p.position.z = [float(v) for v in xyz]
    p.orientation.w = 1.0
    co.primitive_poses.append(p)
    co.operation = CollisionObject.ADD
    return co


def _cyl_co(frame_id, cid, radius, height, xyz):
    co = CollisionObject()
    co.header.frame_id = frame_id
    co.id = cid
    co.primitives.append(SolidPrimitive(type=SolidPrimitive.CYLINDER, dimensions=[float(height), float(radius)]))
    p = Pose()
    p.position.x, p.position.y, p.position.z = [float(v) for v in xyz]
    p.orientation.w = 1.0
    co.primitive_poses.append(p)
    co.operation = CollisionObject.ADD
    return co


def main():
    cfg = yaml.safe_load(LAYOUT.read_text(encoding='utf-8'))
    zt = cfg['cabinet']['z_top']  # CR5 base_link Z offset relative to floor
    cab = cfg['cabinet']
    fx = cfg['fixtures']
    cv = cfg['conveyor']

    objects = []
    # Tabletop (top surface at z = 0.0 in base_link frame)
    cw, cd = cab['x_max'] - cab['x_min'], cab['y_max'] - cab['y_min']
    xc, yc = 0.5 * (cab['x_min'] + cab['x_max']), 0.5 * (cab['y_min'] + cab['y_max'])
    objects.append(_box_co('base_link', 'nims_tabletop', [cw, cd, cab['top_thickness']],
                           [xc, yc, -cab['top_thickness'] * 0.5]))
    for nm in ('tappe_jig', 'screw_jig'):
        j = fx[nm]
        objects.append(_cyl_co('base_link', f'nims_{nm}', j['radius'], j['height'],
                               [j['center_xy'][0], j['center_xy'][1], j['height'] * 0.5]))
    sf = fx['screw_feeder']
    objects.append(_box_co('base_link', 'nims_screw_feeder', sf['body_size'],
                           [sf['base_center_xy'][0], sf['base_center_xy'][1] + 0.01,
                            sf['base_size'][2] + sf['body_size'][2] * 0.5]))
    sb = fx['sensor_box']
    objects.append(_box_co('base_link', 'nims_sensor_box', sb['body_size'],
                           [sb['center_xy'][0], sb['center_xy'][1], sb['base_size'][2] + sb['body_size'][2] * 0.5]))
    sl = fx['stack_light']
    sl_h = sl['base_height'] + sl['pole_height'] + 3 * sl['tier_height'] + 0.014
    objects.append(_cyl_co('base_link', 'nims_stack_light', sl['base_radius'], sl_h,
                           [sl['center_xy'][0], sl['center_xy'][1], sl_h * 0.5]))
    es = fx['estop_box']
    objects.append(_box_co('base_link', 'nims_estop_box', es['box_size'],
                           [es['center_xy'][0], es['center_xy'][1], es['box_size'][2] * 0.5]))
    # Conveyor bed
    cvw, cvd = cv['x_max'] - cv['x_min'], cv['y_max'] - cv['y_min']
    cxc, cyc = 0.5 * (cv['x_min'] + cv['x_max']), 0.5 * (cv['y_min'] + cv['y_max'])
    bed_h = cv['bed_top_z'] - cv['frame_top_z'] + 0.04
    objects.append(_box_co('base_link', 'nims_conveyor_bed', [cvw, cvd, bed_h],
                           [cxc, cyc, cv['bed_top_z'] - zt - bed_h * 0.5]))

    rclpy.init()
    node = Node('publish_lab_scene')
    pub = node.create_publisher(CollisionObject, '/collision_object', 10)
    import time
    time.sleep(0.5)
    for _ in range(3):
        now = node.get_clock().now().to_msg()
        for co in objects:
            co.header.stamp = now
            pub.publish(co)
        rclpy.spin_once(node, timeout_sec=0.1)
        time.sleep(0.25)
    node.get_logger().info(f'Published {len(objects)} NIMS lab collision objects to /collision_object')
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
