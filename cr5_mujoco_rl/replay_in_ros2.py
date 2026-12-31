#!/usr/bin/env python3
# Copyright (c) 2026 Ethical Robotics — NAMAN HARSHWAL. All Rights Reserved.
"""Replay a trained MuJoCo PPO policy live into RViz2 (/joint_states) and optionally Gazebo."""

import argparse
import sys
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from visualization_msgs.msg import Marker, MarkerArray
from builtin_interfaces.msg import Duration

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env import CR5AssemblyEnv  # noqa: E402

JOINT_NAMES = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6']


class PolicyReplayNode(Node):
    def __init__(self, send_gazebo: bool = False):
        super().__init__('cr5_mujoco_policy_replay')
        self.js_pub = self.create_publisher(JointState, '/joint_states', 10)
        self.mk_pub = self.create_publisher(MarkerArray, '/rl_target_markers', 10)
        self.send_gazebo = send_gazebo
        self.gz_pub = (
            self.create_publisher(JointTrajectory, '/cr5_group_controller/joint_trajectory', 10)
            if send_gazebo
            else None
        )

    def publish_state(self, q, target_pos, tool_mode: int):
        now = self.get_clock().now().to_msg()
        if not self.send_gazebo:
            js = JointState()
            js.header.stamp = now
            js.name = JOINT_NAMES
            js.position = [float(x) for x in q]
            self.js_pub.publish(js)

        mk = Marker()
        mk.header.frame_id = 'world'
        mk.header.stamp = now
        mk.ns = 'rl_target'
        mk.id = 0
        mk.type = Marker.SPHERE
        mk.action = Marker.ADD
        mk.pose.position.x, mk.pose.position.y, mk.pose.position.z = [float(v) for v in target_pos]
        mk.pose.orientation.w = 1.0
        mk.scale.x = mk.scale.y = mk.scale.z = 0.045
        mk.color.a = 0.9
        mk.color.r = 0.15 if tool_mode == 0 else 1.0
        mk.color.g = 0.90 if tool_mode == 0 else 0.25
        mk.color.b = 0.35 if tool_mode == 0 else 0.15
        self.mk_pub.publish(MarkerArray(markers=[mk]))

        if self.gz_pub is not None:
            jt = JointTrajectory()
            jt.joint_names = JOINT_NAMES
            pt = JointTrajectoryPoint(positions=[float(x) for x in q], time_from_start=Duration(sec=0, nanosec=80_000_000))
            jt.points = [pt]
            self.gz_pub.publish(jt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', default='assembly_reach')
    ap.add_argument('--episodes', type=int, default=6)
    ap.add_argument('--send-gazebo', action='store_true')
    args = ap.parse_args()

    run_dir = Path(__file__).resolve().parent / 'runs' / args.task
    model_path = run_dir / 'best_model.zip'
    if not model_path.exists():
        model_path = run_dir / 'final_model.zip'
    vn_path = run_dir / 'vec_normalize.pkl'

    raw_env = CR5AssemblyEnv(task=args.task, randomize_target=False, success_tol=0.030)
    venv = DummyVecEnv([lambda: raw_env])
    if vn_path.exists():
        venv = VecNormalize.load(str(vn_path), venv)
        venv.training = False
        venv.norm_reward = False
    model = PPO.load(str(model_path), env=venv, device='cpu')

    rclpy.init()
    node = PolicyReplayNode(send_gazebo=args.send_gazebo)
    try:
        for ep in range(args.episodes):
            obs, info = raw_env.reset(seed=ep, options={'station_idx': ep})
            node.get_logger().info(f"Replaying station {info['station']} (tool={info['tool_mode']})")
            done = False
            while rclpy.ok() and not done:
                norm_obs = venv.normalize_obs(obs[None, :]) if vn_path.exists() else obs[None, :]
                action, _ = model.predict(norm_obs, deterministic=True)
                obs, _, term, trunc, info = raw_env.step(action[0])
                q = raw_env.data.qpos[raw_env.qpos_adr]
                node.publish_state(q, raw_env.target_pos, raw_env.tool_mode)
                rclpy.spin_once(node, timeout_sec=0.01)
                time.sleep(0.04)
                done = bool(term or trunc)
            node.get_logger().info(
                f"  -> done: success={info['is_success']}, err={info['dist_m']*1000:.1f} mm"
            )
            time.sleep(0.8)
    finally:
        node.destroy_node()
        rclpy.shutdown()
        raw_env.close()


if __name__ == '__main__':
    main()
