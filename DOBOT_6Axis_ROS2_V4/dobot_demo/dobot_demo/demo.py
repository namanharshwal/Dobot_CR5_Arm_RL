#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Modifications Copyright (c) 2026 Ethical Robotics — NAMAN HARSHWAL. Upstream notices preserved.

import sys
import rclpy
from rclpy.node   import Node
from dobot_msgs_v4.srv import *
import time

class adderClient(Node):
    def __init__(self, name):
        super().__init__(name)
        self.EnableRobot_l = self.create_client(EnableRobot,'/dobot_bringup_ros2/srv/EnableRobot')
        self.MovJ_l = self.create_client(MovJ,'/dobot_bringup_ros2/srv/MovJ')
        self.SpeedFactor_l = self.create_client(SpeedFactor,'/dobot_bringup_ros2/srv/SpeedFactor')
        self.MovL_l = self.create_client(MovL,'/dobot_bringup_ros2/srv/MovL')
        self.DO_l = self.create_client(DO,'/dobot_bringup_ros2/srv/DO' )
        while not self.EnableRobot_l.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('service not available, waiting again...') 
                    
    def initialization(self):  # Initialize: speed, coordinate frames, payload, tool offsets, etc.
        response = self.EnableRobot_l.call_async(EnableRobot.Request())
        self.spin_until_future_complete(response)  # Wait for service response
        self.get_logger().info(f"{response.result()}")
        spe = SpeedFactor.Request()
        spe.ratio = 10
        response = self.SpeedFactor_l.call_async(spe)
        self.spin_until_future_complete(response) 
        self.get_logger().info(f"{response.result()}")

    def point(self, Move, X_j1, Y_j2, Z_j3, RX_j4, RY_j5, RZ_j6):  # Motion command
        if Move == "MovJ":
            P1 = MovJ.Request()
            P1.mode = True
            P1.a = float(X_j1)
            P1.b = float(Y_j2)
            P1.c = float(Z_j3)
            P1.d = float(RX_j4)
            P1.e = float(RY_j5)
            P1.f = float(RZ_j6)
            response = self.MovJ_l.call_async(P1)
            self.spin_until_future_complete(response)  
            self.get_logger().info(f"{response.result()}")
        elif Move == "MovL":
            P1 = MovL.Request()
            P1.mode = True
            P1.a = float(X_j1)
            P1.b = float(Y_j2)
            P1.c = float(Z_j3)
            P1.d = float(RX_j4)
            P1.e = float(RY_j5)
            P1.f = float(RZ_j6)
            response = self.MovL_l.call_async(P1)
            self.spin_until_future_complete(response) 
            self.get_logger().info(f"{response.result()}")
        else:
            print("Unknown command")

    def DO(self, index, status):  # Digital I/O control for gripper / pneumatic pump
        DO_V = DO.Request()
        DO_V.index = index
        DO_V.status = status
        response = self.DO_l.call_async(DO_V)
        self.spin_until_future_complete(response)  # Wait for service response
        self.get_logger().info(f"{response.result()}")


def main(args=None):
    rclpy.init(args=args)
    node = adderClient("dobot_demo")
    #node.send_request()
    node.point("MovJ", 50, -8, 0, 0, 0, 0)
    node.point("MovJ", 0, -8, 0, 0, 0, 0)  
    time.sleep(3)  
    node.destroy_node()
    rclpy.shutdown()
