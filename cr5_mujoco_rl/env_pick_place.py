#!/usr/bin/env python3
# Copyright (c) 2026 Ethical Robotics — NAMAN HARSHWAL. All Rights Reserved.
"""Physics-based pick-and-place RL environment in MuJoCo matching the real CR5 Assembly program.

Real tasks sampled across Assembly/src0.lua:
  0: PART_1_PICK (conveyor front) -> TAPPE_JIG (left jig)          [tappe_part]
  1: PART_2_PICK (conveyor rear)  -> SCREW_JIG (right jig)         [screw_part]
  2: SCREW_JIG                    -> STACK ON TAPPE_PART           [screw_part]
  3: TAPPE_JIG (finished part)    -> PART_1_PICK (conveyor front)  [tappe_part]
"""

import json
import math
from pathlib import Path
from typing import Dict, Optional, Tuple

import gymnasium as gym
import mujoco
import numpy as np
import yaml
from gymnasium import spaces

LAB_DESC = (Path.home() / 'dobot_cr5_ws/src/cr5_lab_description')
XML_PATH = Path(__file__).resolve().parent / 'assets' / 'cr5_assembly_lab.xml'
POINT_JSON = (Path.home() / 'dobot_cr5_ws/projects/dobot/Assembly/point.json')


class CR5PickPlaceEnv(gym.Env):
    """6-DOF CR5 + parallel gripper RL environment with dynamic free-joint workpieces."""

    metadata = {'render_modes': ['rgb_array'], 'render_fps': 25}

    def __init__(
        self,
        max_steps: int = 220,
        randomize: bool = True,
        place_tol: float = 0.042,
        grasp_tol: float = 0.045,
        only_scenario: Optional[int] = None,
    ):
        super().__init__()
        self.cfg = yaml.safe_load((LAB_DESC / 'config' / 'lab_layout.yaml').read_text(encoding='utf-8'))
        self.model = mujoco.MjModel.from_xml_path(str(XML_PATH))
        self.data = mujoco.MjData(self.model)

        self.max_steps = int(max_steps)
        self.randomize = randomize
        self.place_tol = float(place_tol)
        self.grasp_tol = float(grasp_tol)
        self.only_scenario = only_scenario
        self.substeps = 8
        self.max_delta_rad = 0.090

        zt = self.cfg['robot']['base_world_xyz'][2]
        cv = self.cfg['conveyor']
        fx = self.cfg['fixtures']
        tp_h = self.cfg['workpieces']['tappe_part']['height']
        sp_h = self.cfg['workpieces']['screw_part']['height']
        jig_top_z = zt + fx['tappe_jig']['height']
        disk_top_z = cv['pallet_top_z'] + cv['disk_height']

        self.scenarios = [
            dict(
                name='PART1_TO_TAPPE_JIG',
                part='tappe_part',
                start=np.array([cv['part_1_xy'][0], cv['part_1_xy'][1], disk_top_z + tp_h * 0.5]),
                goal=np.array([fx['tappe_jig']['center_xy'][0], fx['tappe_jig']['center_xy'][1], jig_top_z + tp_h * 0.5]),
            ),
            dict(
                name='PART2_TO_SCREW_JIG',
                part='screw_part',
                start=np.array([cv['part_2_xy'][0], cv['part_2_xy'][1], disk_top_z + sp_h * 0.5]),
                goal=np.array([fx['screw_jig']['center_xy'][0], fx['screw_jig']['center_xy'][1], jig_top_z + sp_h * 0.5]),
            ),
            dict(
                name='SCREW_JIG_STACK_TAPPE',
                part='screw_part',
                start=np.array([fx['screw_jig']['center_xy'][0], fx['screw_jig']['center_xy'][1], jig_top_z + sp_h * 0.5]),
                goal=np.array([fx['tappe_jig']['center_xy'][0], fx['tappe_jig']['center_xy'][1], jig_top_z + tp_h + sp_h * 0.5]),
                other_pos=np.array([fx['tappe_jig']['center_xy'][0], fx['tappe_jig']['center_xy'][1], jig_top_z + tp_h * 0.5]),
            ),
            dict(
                name='TAPPE_JIG_TO_PALLET',
                part='tappe_part',
                start=np.array([fx['tappe_jig']['center_xy'][0], fx['tappe_jig']['center_xy'][1], jig_top_z + tp_h * 0.5]),
                goal=np.array([cv['part_1_xy'][0], cv['part_1_xy'][1], disk_top_z + tp_h * 0.5]),
            ),
        ]

        # Model IDs
        self.joint_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f'joint{i}') for i in range(1, 7)]
        self.qpos_adr = np.array([self.model.jnt_qposadr[j] for j in self.joint_ids], dtype=int)
        self.dof_adr = np.array([self.model.jnt_dofadr[j] for j in self.joint_ids], dtype=int)
        self.j_low = self.model.jnt_range[self.joint_ids, 0].copy()
        self.j_high = self.model.jnt_range[self.joint_ids, 1].copy()

        self.grip_site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, 'gripper_tcp')
        self.target_site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, 'rl_target')
        self.l6_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'Link6')

        self.part_info = {}
        for nm in ('tappe_part', 'screw_part'):
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f'{nm}_fj')
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, nm)
            eq_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_EQUALITY, f'weld_{nm}')
            self.part_info[nm] = dict(
                qadr=int(self.model.jnt_qposadr[jid]),
                vadr=int(self.model.jnt_dofadr[jid]),
                bid=bid,
                eq_id=eq_id,
            )

        robot_bodies = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, nm)
            for nm in ('Link1', 'Link2', 'Link3', 'Link4', 'Link5', 'Link6')
        }
        self.robot_geoms = {g for g in range(self.model.ngeom) if int(self.model.geom_bodyid[g]) in robot_bodies}
        world_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'world')
        self.obstacle_geoms = {
            g for g in range(self.model.ngeom)
            if int(self.model.geom_bodyid[g]) == world_id
            and self.model.geom_contype[g] > 0
            and mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g) != 'lab_floor'
        }

        pts = {p['name']: p for p in json.loads(POINT_JSON.read_text(encoding='utf-8'))}
        self.home_q = np.array([math.radians(d) for d in pts['P1']['joint']], dtype=np.float64)
        self.reset_qs = [
            np.array([math.radians(d) for d in pts[k]['joint']], dtype=np.float64)
            for k in ('P1', 'P2', 'P5', 'P83')
        ]

        # Action: 6 joint deltas + 1 gripper close/open command (>0 close, <0 open)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(7,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(28,), dtype=np.float32)

        self.scen = self.scenarios[0]
        self.active_part = 'tappe_part'
        self.goal_pos = np.zeros(3)
        self.grasping = False
        self.has_grasped = False
        self.ctrl_target = self.home_q.copy()
        self.grip_ctrl = 0.0
        self.step_count = 0
        self.collision_steps = 0
        self.renderer = None

    def _obj_pos(self, part_name: Optional[str] = None) -> np.ndarray:
        nm = part_name or self.active_part
        return self.data.xpos[self.part_info[nm]['bid']].copy()

    def _tcp_and_axis(self) -> Tuple[np.ndarray, np.ndarray]:
        R = self.data.xmat[self.l6_body].reshape(3, 3)
        return self.data.site_xpos[self.grip_site].copy(), R[:, 2].copy()

    def _has_env_collision(self) -> bool:
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 in self.robot_geoms and g2 in self.obstacle_geoms) or (
                g2 in self.robot_geoms and g1 in self.obstacle_geoms
            ):
                return True
        return False

    def _set_part_pose(self, nm: str, pos):
        qa = self.part_info[nm]['qadr']
        va = self.part_info[nm]['vadr']
        self.data.qpos[qa:qa + 3] = pos
        self.data.qpos[qa + 3:qa + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qvel[va:va + 6] = 0.0

    def _activate_grasp(self, nm: str):
        # Compute exact current Link6->part transform so weld attaches seamlessly (zero snap)
        pi = self.part_info[nm]
        l6_pos = self.data.xpos[self.l6_body]
        l6_mat = self.data.xmat[self.l6_body].reshape(3, 3)
        obj_pos = self.data.xpos[pi['bid']]
        obj_q = self.data.xquat[pi['bid']]
        rel_p = l6_mat.T @ (obj_pos - l6_pos)
        l6_q_inv = np.zeros(4)
        mujoco.mju_negQuat(l6_q_inv, self.data.xquat[self.l6_body])
        rel_q = np.zeros(4)
        mujoco.mju_mulQuat(rel_q, l6_q_inv, obj_q)
        # In MuJoCo weld eq_data: [anchor1(3), relpose_pos(3), relpose_quat(4), torquescale(1)]
        self.model.eq_data[pi['eq_id'], 0:3] = 0.0
        self.model.eq_data[pi['eq_id'], 3:6] = rel_p
        self.model.eq_data[pi['eq_id'], 6:10] = rel_q
        self.data.eq_active[pi['eq_id']] = 1
        self.grasping = True
        self.has_grasped = True
        self.grip_ctrl = 0.012

    def _release_grasp(self, nm: str):
        pi = self.part_info[nm]
        self.data.eq_active[pi['eq_id']] = 0
        self.grasping = False
        self.grip_ctrl = 0.0

    def _get_obs(self) -> np.ndarray:
        q = self.data.qpos[self.qpos_adr].copy()
        qd = self.data.qvel[self.dof_adr].copy()
        tcp, axis = self._tcp_and_axis()
        obj = self._obj_pos()
        if self.grasping:
            active_target = self.goal_pos + np.array([0.0, 0.0, 0.025])
            delta = self.goal_pos - obj
        else:
            active_target = obj + np.array([0.0, 0.0, 0.012])
            delta = active_target - tcp
        return np.concatenate([
            q, qd * 0.2, tcp, obj, self.goal_pos, delta * 2.0, axis, np.array([1.0 if self.grasping else 0.0])
        ]).astype(np.float32)

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict] = None):
        super().reset(seed=seed)
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        for nm in self.part_info:
            self.data.eq_active[self.part_info[nm]['eq_id']] = 0

        if options and 'scenario_idx' in options:
            s_idx = int(options['scenario_idx']) % len(self.scenarios)
        elif self.only_scenario is not None:
            s_idx = int(self.only_scenario) % len(self.scenarios)
        else:
            s_idx = int(self.np_random.integers(0, len(self.scenarios)))
        self.scen = self.scenarios[s_idx]
        self.active_part = self.scen['part']
        start = self.scen['start'].copy()
        goal = self.scen['goal'].copy()
        if self.randomize:
            jitter = self.np_random.uniform([-0.018, -0.018, 0.0], [0.018, 0.018, 0.0])
            start += jitter
        self.goal_pos = goal

        # Place active part and park the other part cleanly on its real resting fixture
        self._set_part_pose(self.active_part, start)
        other = 'screw_part' if self.active_part == 'tappe_part' else 'tappe_part'
        if 'other_pos' in self.scen:
            self._set_part_pose(other, self.scen['other_pos'])
        else:
            default_other = self.cfg['workpieces'][other]['start_xyz']
            if np.linalg.norm(np.array(default_other[:2]) - start[:2]) < 0.08:
                # Avoid overlap with active start
                default_other = [self.cfg['fixtures']['screw_jig']['center_xy'][0],
                                 self.cfg['fixtures']['screw_jig']['center_xy'][1], 0.952]
            self._set_part_pose(other, default_other)

        # Start from safe real waypoint (P1, P2, P5, P83)
        if options and options.get('start_home'):
            base_q = self.home_q.copy()
        else:
            base_q = self.reset_qs[int(self.np_random.integers(0, len(self.reset_qs)))].copy()
            base_q += self.np_random.uniform(-0.08, 0.08, size=6)
        base_q = np.clip(base_q, self.j_low + 0.05, self.j_high - 0.05)

        self.data.qpos[self.qpos_adr] = base_q
        self.data.qvel[self.dof_adr] = 0.0
        self.ctrl_target = base_q.copy()
        self.data.ctrl[:6] = self.ctrl_target
        self.grip_ctrl = 0.0
        self.data.ctrl[6:] = 0.0
        self.grasping = False
        self.has_grasped = False
        self.step_count = 0
        self.collision_steps = 0

        self.model.site_pos[self.target_site] = self.goal_pos
        self.model.site_rgba[self.target_site] = [0.15, 0.90, 0.35, 0.85]
        mujoco.mj_forward(self.model, self.data)
        return self._get_obs(), {'scenario': self.scen['name'], 'part': self.active_part}

    def step(self, action):
        act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self.ctrl_target = np.clip(self.ctrl_target + act[:6] * self.max_delta_rad, self.j_low, self.j_high)
        grip_cmd = float(act[6])

        self.data.ctrl[:6] = self.ctrl_target
        self.data.ctrl[6:] = self.grip_ctrl

        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)

        self.step_count += 1
        tcp, axis = self._tcp_and_axis()
        obj = self._obj_pos()
        align = float(np.dot(axis, np.array([0.0, 0.0, -1.0])))
        orient_err = 1.0 - align
        dist_tcp_obj = float(np.linalg.norm((obj + np.array([0.0, 0.0, 0.012])) - tcp))
        dist_obj_goal = float(np.linalg.norm(self.goal_pos - obj))
        horiz_goal = float(np.linalg.norm(self.goal_pos[:2] - obj[:2]))
        collided = self._has_env_collision()
        if collided:
            self.collision_steps += 1

        terminated = False
        success = False
        bonus = 0.0

        # Continuous shaping with NO grasp reward cliff:
        # Before grasp, add -2.6/step offset so grasping (switching to dist_obj_goal <= ~1.05m)
        # strictly improves per-step return and eliminates hovering local minima.
        if not self.grasping:
            if not self.has_grasped and grip_cmd > 0.1 and dist_tcp_obj <= self.grasp_tol and align >= 0.86:
                self._activate_grasp(self.active_part)
                bonus += 40.0
            reward = -2.2 * dist_tcp_obj - 2.6 - 0.70 * orient_err - 0.01 * float(np.sum(act[:6] ** 2)) + bonus
        else:
            # Phase 2: Carry part up/over cabinet safely & release over goal
            lift_pen = 0.0
            if horiz_goal > 0.18 and obj[2] < 1.12:
                lift_pen = -0.8 * (1.12 - obj[2])
            if grip_cmd < -0.1 and dist_obj_goal <= self.place_tol:
                self._release_grasp(self.active_part)
                # Let gravity settle released workpiece gently for a few substeps
                for _ in range(25):
                    mujoco.mj_step(self.model, self.data)
                final_err = float(np.linalg.norm(self.goal_pos - self._obj_pos()))
                if final_err <= self.place_tol + 0.012:
                    bonus += 100.0
                    success = True
                    terminated = True
                else:
                    bonus -= 15.0
                    terminated = True
                dist_obj_goal = final_err
            reward = -2.2 * dist_obj_goal - 0.55 * orient_err + lift_pen - 0.01 * float(np.sum(act[:6] ** 2)) + bonus

        if collided:
            reward -= 1.2

        truncated = self.step_count >= self.max_steps
        info = {
            'scenario': self.scen['name'],
            'part': self.active_part,
            'grasping': self.grasping,
            'has_grasped': self.has_grasped,
            'dist_tcp_obj_mm': round(dist_tcp_obj * 1000.0, 2),
            'dist_obj_goal_mm': round(dist_obj_goal * 1000.0, 2),
            'tool_align': round(align, 3),
            'collided': collided,
            'collision_steps': self.collision_steps,
            'is_success': bool(success),
        }
        return self._get_obs(), float(reward), bool(terminated), bool(truncated), info

    def render(self, camera: str = 'overview'):
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=720, width=1280)
        self.renderer.update_scene(self.data, camera=camera)
        return self.renderer.render()

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
