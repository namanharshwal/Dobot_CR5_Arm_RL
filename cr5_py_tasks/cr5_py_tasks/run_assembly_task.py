#!/usr/bin/env python3
# Copyright (c) 2026 Ethical Robotics — NAMAN HARSHWAL. All Rights Reserved.
"""Parse and execute DobotStudio Pro (point.json + src0.lua) via MoveIt2 + CR5 ROS 2 at <=50% speed."""

import argparse
import copy
import json
import math
import re
import sys
import time
from pathlib import Path

import rclpy
from dobot_msgs_v4.msg import RobotStatus
from dobot_msgs_v4.srv import AccJ, AccL, ClearError, DI, DOInstant, EnableRobot, SpeedFactor, Stop, VelJ, VelL
from moveit_msgs.action import ExecuteTrajectory, MoveGroup
from moveit_msgs.msg import Constraints, JointConstraint, MotionPlanRequest, PlanningOptions
from moveit_msgs.srv import GetCartesianPath, GetPositionFK
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import String

JOINT_NAMES = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6']
DEFAULT_PROJECT_DIR = str(Path.home() / 'dobot_cr5_ws/projects/dobot/Assembly')


def _parse_params(param_str: str):
    """Extract Speed/Accel/SpeedS/AccelS/CP integers from DobotStudio param strings."""
    out = {}
    for key in ('Speed', 'Accel', 'SpeedS', 'AccelS', 'CP'):
        m = re.search(rf'\b{key}\s*=\s*(\d+)', param_str or '')
        if m:
            out[key] = int(m.group(1))
    return out


def parse_dobot_lua(lua_path: str):
    """Parse DobotStudio Pro src0.lua lines into structured instructions and label map."""
    with open(lua_path, 'r', encoding='utf-8') as f:
        lines = [ln.strip() for ln in f.readlines()]

    instructions = []
    labels = {}
    i = 0
    while i < len(lines):
        ln = lines[i]
        lineno = i + 1
        if not ln:
            i += 1
            continue

        # Label :: NAME ::
        m_lbl = re.match(r'^::\s*([A-Za-z0-9_]+)\s*::$', ln)
        if m_lbl:
            labels[m_lbl.group(1)] = len(instructions)
            i += 1
            continue

        # Multi-line: while true do / Sleep(50) / if DI(x) == v then / break / end / end
        if ln == 'while true do':
            block = '\n'.join(lines[i:i + 6])
            m_wait = re.search(r'if\s+DI\((\d+)\)\s*==\s*(\w+)\s+then\s+break', block, re.S)
            if not m_wait:
                raise ValueError(f'Line {lineno}: unrecognized while block:\n{block}')
            val_str = m_wait.group(2)
            target = 1 if val_str in ('1', 'ON', 'true') else 0
            instructions.append({'op': 'WAIT_DI', 'index': int(m_wait.group(1)), 'target': target, 'line': lineno})
            i += 6
            continue

        # Multi-line: if DI(x) == ON then / MoveJR({...}) / goto L1 / else / goto L2 / end
        m_if = re.match(r'^if\s+DI\((\d+)\)\s*==\s*(\w+)\s+then$', ln)
        if m_if:
            block_lines = lines[i:i + 6]
            m_jr = re.match(r'^MoveJR\(\{([^}]+)\}\)$', block_lines[1])
            m_g1 = re.match(r'^goto\s+([A-Za-z0-9_]+)$', block_lines[2])
            m_g2 = re.match(r'^goto\s+([A-Za-z0-9_]+)$', block_lines[4])
            if not (m_jr and m_g1 and block_lines[3] == 'else' and m_g2 and block_lines[5] == 'end'):
                raise ValueError(f'Line {lineno}: unrecognized if DI block: {block_lines}')
            val_str = m_if.group(2)
            target = 1 if val_str in ('1', 'ON', 'true') else 0
            delta = [float(x.strip()) for x in m_jr.group(1).split(',')]
            instructions.append({
                'op': 'IF_DI_MOVEJR_GOTO',
                'index': int(m_if.group(1)),
                'target': target,
                'delta': delta,
                'true_label': m_g1.group(1),
                'false_label': m_g2.group(1),
                'line': lineno,
            })
            i += 6
            continue

        # MoveJ((P1), "...") or MoveJ(P1, "...")
        m_mj = re.match(r'^MoveJ\(\(?([A-Za-z0-9_]+)\)?(?:\s*,\s*"([^"]*)")?\)$', ln)
        if m_mj:
            instructions.append({
                'op': 'MOVEJ',
                'point': m_mj.group(1),
                'params': _parse_params(m_mj.group(2)),
                'line': lineno,
            })
            i += 1
            continue

        # Move((P3), "...") or Move(P3, "...")
        m_ml = re.match(r'^Move\(\(?([A-Za-z0-9_]+)\)?(?:\s*,\s*"([^"]*)")?\)$', ln)
        if m_ml:
            instructions.append({
                'op': 'MOVEL',
                'point': m_ml.group(1),
                'params': _parse_params(m_ml.group(2)),
                'line': lineno,
            })
            i += 1
            continue

        # MoveJR({0,0,0,0,0,-8})
        m_mjr = re.match(r'^MoveJR\(\{([^}]+)\}\)$', ln)
        if m_mjr:
            delta = [float(x.strip()) for x in m_mjr.group(1).split(',')]
            instructions.append({'op': 'MOVEJR', 'delta': delta, 'line': lineno})
            i += 1
            continue

        # MoveR({0,0,30})
        m_mr = re.match(r'^MoveR\(\{([^}]+)\}\)$', ln)
        if m_mr:
            delta = [float(x.strip()) for x in m_mr.group(1).split(',')]
            instructions.append({'op': 'MOVER', 'delta': delta, 'line': lineno})
            i += 1
            continue

        # DO(1,1) / DO(1,ON)
        m_do = re.match(r'^DO\((\d+)\s*,\s*(\w+)\)$', ln)
        if m_do:
            val_str = m_do.group(2)
            val = 1 if val_str in ('1', 'ON', 'true') else 0
            instructions.append({'op': 'DO', 'index': int(m_do.group(1)), 'status': val, 'line': lineno})
            i += 1
            continue

        # Wait(500) or Wait( math.ceil(2 * 1000) )
        if ln.startswith('Wait('):
            m_ceil = re.match(r'^Wait\(\s*math\.ceil\(\s*([0-9.]+)\s*\*\s*1000\s*\)\s*\)$', ln)
            m_num = re.match(r'^Wait\(\s*([0-9.]+)\s*\)$', ln)
            if m_ceil:
                sec = float(m_ceil.group(1))
            elif m_num:
                sec = float(m_num.group(1)) / 1000.0
            else:
                raise ValueError(f'Line {lineno}: unrecognized Wait: {ln}')
            instructions.append({'op': 'WAIT', 'sec': sec, 'line': lineno})
            i += 1
            continue

        # SpeedS(70)
        m_spds = re.match(r'^SpeedS\((\d+)\)$', ln)
        if m_spds:
            instructions.append({'op': 'SPEEDS', 'val': int(m_spds.group(1)), 'line': lineno})
            i += 1
            continue

        # Sync()
        if ln == 'Sync()':
            instructions.append({'op': 'SYNC', 'line': lineno})
            i += 1
            continue

        raise ValueError(f'Line {lineno}: unsupported statement: {ln}')

    return instructions, labels


class AssemblyExecutor(Node):
    """Executes parsed DobotStudio Pro tasks safely via MoveIt2 + V3 CR5 services."""

    def __init__(
        self,
        project_dir: str,
        speed_cap: int,
        di_timeout: float,
        dry_run: bool,
        max_jr_steps: int,
        continue_on_di_timeout: bool = False,
    ):
        super().__init__('cr5_assembly_runner')
        self.project_dir = project_dir
        self.speed_cap = max(5, min(100, int(speed_cap)))
        self.di_timeout = float(di_timeout)
        self.dry_run = bool(dry_run)
        self.max_jr_steps = int(max_jr_steps)
        self.continue_on_di_timeout = bool(continue_on_di_timeout)
        self.di_timeout_warnings = 0

        with open(f'{project_dir}/point.json', 'r', encoding='utf-8') as f:
            self.points = {p['name']: p for p in json.load(f)}
        self.instructions, self.labels = parse_dobot_lua(f'{project_dir}/src0.lua')

        self.joints_rad = None
        self.status = None
        self.feed_info = None
        self.default_speeds = int(self.speed_cap)

        self.create_subscription(JointState, '/joint_states', self._js_cb, 10)
        self.create_subscription(RobotStatus, '/dobot_msgs_v4/msg/RobotStatus', self._st_cb, 10)
        self.create_subscription(String, '/dobot_bringup_ros2/msg/FeedInfo', self._feed_cb, 10)

        self.move_ac = ActionClient(self, MoveGroup, '/move_action')
        self.exec_ac = ActionClient(self, ExecuteTrajectory, '/execute_trajectory')
        self.fk_cli = self.create_client(GetPositionFK, '/compute_fk')
        self.cart_cli = self.create_client(GetCartesianPath, '/compute_cartesian_path')

        self.clear_cli = self.create_client(ClearError, '/dobot_bringup_ros2/srv/ClearError')
        self.enable_cli = self.create_client(EnableRobot, '/dobot_bringup_ros2/srv/EnableRobot')
        self.speed_cli = self.create_client(SpeedFactor, '/dobot_bringup_ros2/srv/SpeedFactor')
        self.velj_cli = self.create_client(VelJ, '/dobot_bringup_ros2/srv/VelJ')
        self.accj_cli = self.create_client(AccJ, '/dobot_bringup_ros2/srv/AccJ')
        self.vell_cli = self.create_client(VelL, '/dobot_bringup_ros2/srv/VelL')
        self.accl_cli = self.create_client(AccL, '/dobot_bringup_ros2/srv/AccL')
        self.do_cli = self.create_client(DOInstant, '/dobot_bringup_ros2/srv/DOInstant')
        self.di_cli = self.create_client(DI, '/dobot_bringup_ros2/srv/DI')
        self.stop_cli = self.create_client(Stop, '/dobot_bringup_ros2/srv/Stop')

        self._last_speed_tuple = None

    def _js_cb(self, msg: JointState):
        if len(msg.position) >= 6:
            self.joints_rad = list(msg.position[:6])

    def _st_cb(self, msg: RobotStatus):
        self.status = msg

    def _feed_cb(self, msg: String):
        try:
            self.feed_info = json.loads(msg.data)
        except Exception:
            pass

    def spin_until(self, pred, timeout_sec: float = 15.0) -> bool:
        dl = time.monotonic() + timeout_sec
        while rclpy.ok() and time.monotonic() < dl:
            rclpy.spin_once(self, timeout_sec=0.05)
            if pred():
                return True
        return False

    def call_srv(self, client, req, timeout_sec: float = 5.0):
        if not client.wait_for_service(timeout_sec=3.0):
            raise RuntimeError(f'Service unavailable: {client.srv_name}')
        fut = client.call_async(req)
        if not self.spin_until(fut.done, timeout_sec=timeout_sec):
            raise RuntimeError(f'Service timed out: {client.srv_name}')
        return fut.result()

    def ensure_ready(self):
        if not self.spin_until(lambda: self.joints_rad is not None, timeout_sec=15.0):
            raise RuntimeError('Timed out waiting for /joint_states')
        if not self.move_ac.wait_for_server(timeout_sec=15.0):
            raise RuntimeError('/move_action not ready')
        if not self.exec_ac.wait_for_server(timeout_sec=15.0):
            raise RuntimeError('/execute_trajectory not ready')
        if not self.fk_cli.wait_for_service(timeout_sec=5.0) or not self.cart_cli.wait_for_service(timeout_sec=5.0):
            raise RuntimeError('/compute_fk or /compute_cartesian_path not ready')

        if self.dry_run:
            self.get_logger().info(
                f'DRY-RUN mode: planning all {len(self.instructions)} instructions with MoveIt2 (speed cap={self.speed_cap}%)'
            )
            return

        if not self.spin_until(lambda: self.status is not None, timeout_sec=10.0):
            raise RuntimeError('Timed out waiting for RobotStatus')
        if not self.status.is_connected:
            raise RuntimeError('CR5 controller not connected')
        if not self.status.is_enable:
            self.call_srv(self.clear_cli, ClearError.Request())
            self.call_srv(self.enable_cli, EnableRobot.Request())
            time.sleep(0.5)

        r = self.call_srv(self.speed_cli, SpeedFactor.Request(ratio=self.speed_cap))
        self.get_logger().info(f'Controller SpeedFactor({self.speed_cap}) -> res={r.res}')

    def _apply_step_speed(self, vel_pct: int, acc_pct: int):
        # Floor Vel/Acc at 12%/15% because controller SpeedFactor(50) halves overall speed
        v = max(12, min(self.speed_cap, int(vel_pct)))
        a = max(15, min(self.speed_cap, int(acc_pct)))
        if self.dry_run:
            return v / 100.0, a / 100.0
        tup = (v, a)
        if tup != self._last_speed_tuple:
            self.call_srv(self.velj_cli, VelJ.Request(r=v))
            self.call_srv(self.accj_cli, AccJ.Request(r=a))
            self.call_srv(self.vell_cli, VelL.Request(r=v))
            self.call_srv(self.accl_cli, AccL.Request(r=a))
            self._last_speed_tuple = tup
        return v / 100.0, a / 100.0

    def _compute_fk_pose(self, joints_rad):
        req = GetPositionFK.Request()
        req.header.frame_id = 'base_link'
        req.fk_link_names = ['Link6']
        req.robot_state.joint_state.name = JOINT_NAMES
        req.robot_state.joint_state.position = list(joints_rad)
        resp = self.call_srv(self.fk_cli, req)
        if resp.error_code.val != 1 or not resp.pose_stamped:
            raise RuntimeError(f'/compute_fk failed: err={resp.error_code.val}')
        return resp.pose_stamped[0].pose

    def _plan_or_execute_joints(self, target_rad, start_rad, vel_pct: int, acc_pct: int, label: str):
        v_scale, a_scale = self._apply_step_speed(vel_pct, acc_pct)
        req = MotionPlanRequest()
        req.group_name = 'cr5_group'
        req.allowed_planning_time = 5.0
        req.num_planning_attempts = 3
        req.max_velocity_scaling_factor = v_scale
        req.max_acceleration_scaling_factor = a_scale
        if self.dry_run:
            req.start_state.joint_state.name = JOINT_NAMES
            req.start_state.joint_state.position = list(start_rad)
            req.start_state.is_diff = False

        c = Constraints()
        for name, pos in zip(JOINT_NAMES, target_rad):
            c.joint_constraints.append(
                JointConstraint(
                    joint_name=name, position=float(pos),
                    tolerance_above=0.005, tolerance_below=0.005, weight=1.0,
                )
            )
        req.goal_constraints.append(c)

        goal = MoveGroup.Goal(
            request=req,
            planning_options=PlanningOptions(plan_only=self.dry_run),
        )
        send_fut = self.move_ac.send_goal_async(goal)
        if not self.spin_until(send_fut.done, timeout_sec=10.0):
            raise RuntimeError(f'[{label}] send_goal timed out')
        gh = send_fut.result()
        if not gh or not gh.accepted:
            raise RuntimeError(f'[{label}] goal rejected')
        res_fut = gh.get_result_async()
        if not self.spin_until(res_fut.done, timeout_sec=45.0):
            raise RuntimeError(f'[{label}] result timed out')
        res = res_fut.result().result
        if res.error_code.val != 1:
            raise RuntimeError(f'[{label}] MoveGroup error_code={res.error_code.val}')

        if not self.dry_run:
            time.sleep(0.15)
            for _ in range(5):
                rclpy.spin_once(self, timeout_sec=0.03)
            return list(self.joints_rad)
        return list(target_rad)

    def _plan_or_execute_cartesian(self, target_pose, fallback_rad, start_rad, vel_pct: int, acc_pct: int, label: str):
        self._apply_step_speed(vel_pct, acc_pct)
        req = GetCartesianPath.Request()
        req.header.frame_id = 'base_link'
        req.start_state.joint_state.name = JOINT_NAMES
        req.start_state.joint_state.position = list(start_rad if self.dry_run else self.joints_rad)
        req.group_name = 'cr5_group'
        req.link_name = 'Link6'
        req.waypoints = [target_pose]
        req.max_step = 0.01
        req.jump_threshold = 2.0
        req.avoid_collisions = True

        resp = self.call_srv(self.cart_cli, req)
        pts = resp.solution.joint_trajectory.points
        if resp.error_code.val == 1 and resp.fraction >= 0.99 and pts:
            if self.dry_run:
                self.get_logger().info(f'[DRY-RUN] [{label}] Cartesian OK (fraction={resp.fraction:.2f}, pts={len(pts)})')
                return list(pts[-1].positions[:6])
            exec_fut = self.exec_ac.send_goal_async(ExecuteTrajectory.Goal(trajectory=resp.solution))
            if not self.spin_until(exec_fut.done, timeout_sec=10.0):
                raise RuntimeError(f'[{label}] execute send timed out')
            gh = exec_fut.result()
            if not gh or not gh.accepted:
                raise RuntimeError(f'[{label}] execute rejected')
            rfut = gh.get_result_async()
            if not self.spin_until(rfut.done, timeout_sec=45.0):
                raise RuntimeError(f'[{label}] execute timed out')
            eres = rfut.result().result
            if eres.error_code.val != 1:
                raise RuntimeError(f'[{label}] ExecuteTrajectory error_code={eres.error_code.val}')
            time.sleep(0.15)
            for _ in range(5):
                rclpy.spin_once(self, timeout_sec=0.03)
            return list(self.joints_rad)

        if fallback_rad is None:
            raise RuntimeError(f'[{label}] Cartesian failed (err={resp.error_code.val}, frac={resp.fraction:.2f})')

        self.get_logger().warn(
            f'[{label}] Cartesian fraction={resp.fraction:.2f}; falling back to collision-checked MoveJ'
        )
        return self._plan_or_execute_joints(fallback_rad, start_rad, vel_pct, acc_pct, f'{label}_FALLBACK_J')

    def _read_di(self, index: int) -> int:
        resp = self.call_srv(self.di_cli, DI.Request(index=int(index)))
        if resp.res != 0:
            raise RuntimeError(f'DI({index}) returned res={resp.res}')
        m = re.search(r'-?\d+', resp.robot_return or '')
        if not m:
            raise RuntimeError(f'Unexpected DI({index}) return: {resp.robot_return}')
        return int(m.group(0))

    def _set_do(self, index: int, status: int):
        if self.dry_run:
            self.get_logger().info(f'[DRY-RUN] DOExecute({index}, {status})')
            return
        resp = self.call_srv(self.do_cli, DOInstant.Request(index=int(index), status=int(status)))
        if resp.res != 0:
            raise RuntimeError(f'DOExecute({index},{status}) failed with res={resp.res}')
        self.get_logger().info(f'DOExecute({index}, {status}) -> res=0')

    def _wait_di(self, index: int, target: int, line: int):
        if self.dry_run:
            self.get_logger().info(f'[DRY-RUN] L{line}: WAIT DI({index}) == {target}')
            return
        self.get_logger().info(f'L{line}: Waiting for DI({index}) == {target} (timeout={self.di_timeout:.1f}s)...')
        deadline = time.monotonic() + self.di_timeout
        while rclpy.ok():
            val = self._read_di(index)
            if val == target:
                self.get_logger().info(f'L{line}: DI({index}) == {val} (matched)')
                return
            if time.monotonic() >= deadline:
                msg = f'L{line}: Timed out waiting for DI({index}) == {target} (last value={val})'
                if self.continue_on_di_timeout:
                    self.di_timeout_warnings += 1
                    self.get_logger().warn(f'{msg}; continuing (--continue-on-di-timeout)')
                    return
                raise RuntimeError(msg)
            time.sleep(0.05)

    def run(self):
        self.ensure_ready()
        sim_rad = list(self.joints_rad)
        pc = 0
        jr_loop_counts = {}
        t_start = time.monotonic()

        while pc < len(self.instructions):
            inst = self.instructions[pc]
            op = inst['op']
            ln = inst['line']

            if op == 'SPEEDS':
                self.default_speeds = min(self.speed_cap, inst['val'])
                pc += 1
            elif op == 'SYNC':
                pc += 1
            elif op == 'WAIT':
                if self.dry_run:
                    self.get_logger().info(f'[DRY-RUN] L{ln}: Wait({inst["sec"]:.2f}s)')
                else:
                    time.sleep(inst['sec'])
                pc += 1
            elif op == 'DO':
                self._set_do(inst['index'], inst['status'])
                pc += 1
            elif op == 'WAIT_DI':
                self._wait_di(inst['index'], inst['target'], ln)
                pc += 1
            elif op == 'MOVEJ':
                pname = inst['point']
                p = self.points[pname]
                tgt_rad = [math.radians(d) for d in p['joint']]
                v = min(self.speed_cap, inst['params'].get('Speed', self.speed_cap))
                a = min(self.speed_cap, inst['params'].get('Accel', self.speed_cap))
                label = f'L{ln}_MoveJ_{pname}({p.get("alias", "")})'
                self.get_logger().info(f'{label} @ {v}%')
                sim_rad = self._plan_or_execute_joints(tgt_rad, sim_rad, v, a, label)
                pc += 1
            elif op == 'MOVEL':
                pname = inst['point']
                p = self.points[pname]
                tgt_rad = [math.radians(d) for d in p['joint']]
                tgt_pose = self._compute_fk_pose(tgt_rad)
                v = min(self.speed_cap, inst['params'].get('SpeedS', self.default_speeds))
                a = min(self.speed_cap, inst['params'].get('AccelS', self.default_speeds))
                label = f'L{ln}_Move_{pname}({p.get("alias", "")})'
                self.get_logger().info(f'{label} @ {v}%')
                sim_rad = self._plan_or_execute_cartesian(tgt_pose, tgt_rad, sim_rad, v, a, label)
                pc += 1
            elif op == 'MOVEJR':
                cur = sim_rad if self.dry_run else list(self.joints_rad)
                tgt_rad = [c + math.radians(d) for c, d in zip(cur, inst['delta'])]
                label = f'L{ln}_MoveJR({inst["delta"]})'
                self.get_logger().info(label)
                sim_rad = self._plan_or_execute_joints(tgt_rad, sim_rad, 20, 20, label)
                pc += 1
            elif op == 'MOVER':
                cur = sim_rad if self.dry_run else list(self.joints_rad)
                cur_pose = self._compute_fk_pose(cur)
                tgt_pose = copy.deepcopy(cur_pose)
                tgt_pose.position.x += inst['delta'][0] / 1000.0
                tgt_pose.position.y += inst['delta'][1] / 1000.0
                tgt_pose.position.z += inst['delta'][2] / 1000.0
                label = f'L{ln}_MoveR({inst["delta"]})'
                self.get_logger().info(label)
                sim_rad = self._plan_or_execute_cartesian(tgt_pose, None, sim_rad, 25, 25, label)
                pc += 1
            elif op == 'IF_DI_MOVEJR_GOTO':
                if self.dry_run:
                    self.get_logger().info(
                        f'[DRY-RUN] L{ln}: IF DI({inst["index"]})=={inst["target"]} MoveJR -> {inst["false_label"]}'
                    )
                    pc = self.labels[inst['false_label']]
                    continue
                val = self._read_di(inst['index'])
                if val == inst['target']:
                    cnt = jr_loop_counts.get(ln, 0) + 1
                    jr_loop_counts[ln] = cnt
                    if cnt > self.max_jr_steps:
                        raise RuntimeError(
                            f'L{ln}: Exceeded max {self.max_jr_steps} MoveJR search steps waiting for DI({inst["index"]}) != {inst["target"]}'
                        )
                    cur = list(self.joints_rad)
                    tgt_rad = [c + math.radians(d) for c, d in zip(cur, inst['delta'])]
                    sim_rad = self._plan_or_execute_joints(tgt_rad, sim_rad, 15, 20, f'L{ln}_SearchStep_{cnt}')
                    pc = self.labels[inst['true_label']]
                else:
                    self.get_logger().info(f'L{ln}: DI({inst["index"]}) == {val} -> jumping to {inst["false_label"]}')
                    pc = self.labels[inst['false_label']]
            else:
                raise RuntimeError(f'Unknown op {op}')

        elapsed = time.monotonic() - t_start
        self.get_logger().info(
            f'{"DRY-RUN" if self.dry_run else "ASSEMBLY EXECUTION"} COMPLETED CLEANLY in {elapsed:.2f}s '
            f'(di_timeout_warnings={self.di_timeout_warnings})'
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description='Run DobotStudio Pro Assembly project via MoveIt2 + CR5')
    parser.add_argument('--project-dir', default=DEFAULT_PROJECT_DIR)
    parser.add_argument('--speed-cap', type=int, default=50)
    parser.add_argument('--di-timeout', type=float, default=15.0)
    parser.add_argument('--max-jr-steps', type=int, default=60)
    parser.add_argument('--continue-on-di-timeout', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args, ros_args = parser.parse_known_args(argv)

    rclpy.init(args=ros_args)
    node = AssemblyExecutor(
        project_dir=args.project_dir,
        speed_cap=args.speed_cap,
        di_timeout=args.di_timeout,
        dry_run=args.dry_run,
        max_jr_steps=args.max_jr_steps,
        continue_on_di_timeout=args.continue_on_di_timeout,
    )
    try:
        node.run()
        return 0
    except Exception as exc:
        node.get_logger().error(f'Assembly runner aborted: {exc}')
        if not args.dry_run:
            try:
                node.call_srv(node.stop_cli, Stop.Request(), timeout_sec=2.0)
            except Exception:
                pass
        return 1
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
