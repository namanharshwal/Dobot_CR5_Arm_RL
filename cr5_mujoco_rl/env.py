#!/usr/bin/env python3
# Copyright (c) 2026 Ethical Robotics — NAMAN HARSHWAL. All Rights Reserved.
"""Gymnasium RL environment for the NIMS Dobot CR5 Assembly Station in MuJoCo 3.17.

Tasks:
  - assembly_reach: Reach all real point.json stations (PART_1, PART_2, TAPPE_JIG,
                    SCREW_JIG, SCREW_PICK, SCREW_1..4) with the active tool TCP
                    (vertical gripper OR horizontal electric screwdriver) pointing down.
  - screw_align:    High-precision alignment of the electric screwdriver bit tip over
                    the 4 TAPPE_PART bolt holes (P60, P62, P64, P66) and screw feeder (P57).
"""

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import gymnasium as gym
import mujoco
import numpy as np
import yaml
from gymnasium import spaces

LAB_DESC = (Path.home() / 'dobot_cr5_ws/src/cr5_lab_description')
XML_PATH = Path(__file__).resolve().parent / 'assets' / 'cr5_assembly_lab.xml'
POINT_JSON = (Path.home() / 'dobot_cr5_ws/projects/dobot/Assembly/point.json')


def build_station_targets(cfg: dict) -> Tuple[List[dict], List[dict]]:
    zt = cfg['robot']['base_world_xyz'][2]
    fx = cfg['fixtures']
    cv = cfg['conveyor']

    # Tool mode: 0 = gripper_tcp (down along Link6 +Z), 1 = screwdriver_tcp (down along screwdriver axis)
    reach_stations = [
        dict(name='PART_1_PICK', tool=0, pos=[cv['part_1_xy'][0], cv['part_1_xy'][1], zt + 0.13]),
        dict(name='PART_2_PICK', tool=0, pos=[cv['part_2_xy'][0], cv['part_2_xy'][1], zt + 0.13]),
        dict(name='TAPPE_JIG', tool=0, pos=[fx['tappe_jig']['center_xy'][0], fx['tappe_jig']['center_xy'][1], zt + 0.115]),
        dict(name='SCREW_JIG', tool=0, pos=[fx['screw_jig']['center_xy'][0], fx['screw_jig']['center_xy'][1], zt + 0.115]),
        dict(name='SCREW_PICK', tool=1, pos=[fx['screw_feeder']['pick_tip_rel'][0], fx['screw_feeder']['pick_tip_rel'][1], zt + 0.105]),
    ]
    screw_stations = [
        dict(name='SCREW_PICK', tool=1, pos=[fx['screw_feeder']['pick_tip_rel'][0], fx['screw_feeder']['pick_tip_rel'][1], zt + 0.100]),
    ]
    for idx, (hx, hy) in enumerate(fx['tappe_jig']['screw_holes_xy'], start=1):
        st = dict(name=f'SCREW_{idx}', tool=1, pos=[hx, hy, zt + fx['tappe_jig']['screw_target_z_rel'] + 0.018])
        reach_stations.append(st)
        screw_stations.append(st)
    return reach_stations, screw_stations


class CR5AssemblyEnv(gym.Env):
    """Physics-based 6-DOF Dobot CR5 Gymnasium environment matched to the real lab cell."""

    metadata = {'render_modes': ['rgb_array'], 'render_fps': 25}

    def __init__(
        self,
        task: str = 'assembly_reach',
        max_steps: int = 160,
        render_mode: Optional[str] = None,
        randomize_target: bool = True,
        success_tol: float = 0.025,
    ):
        super().__init__()
        self.cfg = yaml.safe_load((LAB_DESC / 'config' / 'lab_layout.yaml').read_text(encoding='utf-8'))
        self.model = mujoco.MjModel.from_xml_path(str(XML_PATH))
        self.data = mujoco.MjData(self.model)

        self.task = task
        self.max_steps = int(max_steps)
        self.render_mode = render_mode
        self.randomize_target = randomize_target
        self.success_tol = float(success_tol)
        self.substeps = 8  # 8 * 0.005s = 40 ms control step (25 Hz)
        self.max_delta_rad = 0.085  # ~2.1 rad/s cap (safe under real CR5 3.14 rad/s limit)

        self.reach_stations, self.screw_stations = build_station_targets(self.cfg)
        self.stations = self.screw_stations if task == 'screw_align' else self.reach_stations

        # IDs
        self.joint_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f'joint{i}') for i in range(1, 7)]
        self.qpos_adr = np.array([self.model.jnt_qposadr[j] for j in self.joint_ids], dtype=int)
        self.dof_adr = np.array([self.model.jnt_dofadr[j] for j in self.joint_ids], dtype=int)
        self.j_low = self.model.jnt_range[self.joint_ids, 0].copy()
        self.j_high = self.model.jnt_range[self.joint_ids, 1].copy()

        self.home_q = np.array([math.radians(d) for d in self.cfg['robot']['home_joints_deg']], dtype=np.float64)
        self.grip_site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, 'gripper_tcp')
        self.screw_site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, 'screwdriver_tcp')
        self.target_site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, 'rl_target')
        self.l6_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'Link6')
        self.sd_axis_local = np.array(self.cfg['tool']['screwdriver_axis_in_link6'], dtype=np.float64)
        self.sd_axis_local /= np.linalg.norm(self.sd_axis_local)

        # Robot geom IDs vs static obstacle geom IDs (exclude floor/workpieces from collision penalty check)
        robot_bodies = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, nm)
            for nm in ('Link1', 'Link2', 'Link3', 'Link4', 'Link5', 'Link6', 'jaw_left', 'jaw_right')
        }
        self.robot_geoms = {g for g in range(self.model.ngeom) if int(self.model.geom_bodyid[g]) in robot_bodies}
        world_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'world')
        self.obstacle_geoms = {
            g for g in range(self.model.ngeom)
            if int(self.model.geom_bodyid[g]) == world_id
            and self.model.geom_contype[g] > 0
            and mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g) != 'lab_floor'
        }

        # Precompute safe reset seed configurations from real point.json poses
        pts = {p['name']: p for p in json.loads(POINT_JSON.read_text(encoding='utf-8'))}
        self.reset_poses = [
            np.array([math.radians(d) for d in pts[nm]['joint']], dtype=np.float64)
            for nm in ('P1', 'P2', 'P5', 'P55', 'P58', 'P83')
        ]

        # Action & observation spaces
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(6,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(25,), dtype=np.float32)

        self.target_pos = np.zeros(3, dtype=np.float64)
        self.tool_mode = 0
        self.target_name = ''
        self.step_count = 0
        self.hold_steps = 0
        self.collision_steps = 0
        self.ctrl_target = self.home_q.copy()
        self.renderer = None

    def _active_tcp_and_axis(self) -> Tuple[np.ndarray, np.ndarray]:
        R_l6 = self.data.xmat[self.l6_body].reshape(3, 3)
        if self.tool_mode == 0:
            return self.data.site_xpos[self.grip_site].copy(), R_l6[:, 2].copy()
        return self.data.site_xpos[self.screw_site].copy(), (R_l6 @ self.sd_axis_local).copy()

    def _has_env_collision(self) -> bool:
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 in self.robot_geoms and g2 in self.obstacle_geoms) or (
                g2 in self.robot_geoms and g1 in self.obstacle_geoms
            ):
                return True
        return False

    def _get_obs(self) -> np.ndarray:
        q = self.data.qpos[self.qpos_adr].copy()
        qd = self.data.qvel[self.dof_adr].copy()
        tcp, axis = self._active_tcp_and_axis()
        delta = self.target_pos - tcp
        return np.concatenate([
            q, qd * 0.2, tcp, self.target_pos, delta * 2.0, axis, np.array([float(self.tool_mode)])
        ]).astype(np.float32)

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict] = None):
        super().reset(seed=seed)
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)

        # Pick station deterministically if requested, else uniformly
        if options and 'station_idx' in options:
            st = self.stations[int(options['station_idx']) % len(self.stations)]
        else:
            st = self.stations[int(self.np_random.integers(0, len(self.stations)))]
        self.target_name = st['name']
        self.tool_mode = int(st['tool'])
        self.target_pos = np.array(st['pos'], dtype=np.float64)
        if self.randomize_target:
            jitter = np.array([0.012, 0.012, 0.010]) if self.task == 'screw_align' else np.array([0.025, 0.025, 0.020])
            self.target_pos = self.target_pos + self.np_random.uniform(-jitter, jitter)

        # Start from a nearby real safe waypoint with small joint noise
        if options and 'start_home' in options and options['start_home']:
            base_q = self.home_q.copy()
        else:
            base_q = self.reset_poses[int(self.np_random.integers(0, len(self.reset_poses)))].copy()
            base_q += self.np_random.uniform(-0.10, 0.10, size=6)
        base_q = np.clip(base_q, self.j_low + 0.05, self.j_high - 0.05)

        self.data.qpos[self.qpos_adr] = base_q
        self.data.qvel[self.dof_adr] = 0.0
        self.ctrl_target = base_q.copy()
        self.data.ctrl[:6] = self.ctrl_target
        self.data.ctrl[6:] = 0.0
        self.model.site_pos[self.target_site] = self.target_pos
        self.model.site_rgba[self.target_site] = (
            [0.15, 0.90, 0.35, 0.85] if self.tool_mode == 0 else [1.0, 0.25, 0.15, 0.85]
        )
        mujoco.mj_forward(self.model, self.data)

        self.step_count = 0
        self.hold_steps = 0
        self.collision_steps = 0
        return self._get_obs(), {'station': self.target_name, 'tool_mode': self.tool_mode}

    def step(self, action):
        act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self.ctrl_target = np.clip(self.ctrl_target + act * self.max_delta_rad, self.j_low, self.j_high)
        self.data.ctrl[:6] = self.ctrl_target
        self.data.ctrl[6:] = 0.0

        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)

        self.step_count += 1
        tcp, axis = self._active_tcp_and_axis()
        dist = float(np.linalg.norm(self.target_pos - tcp))
        # Both vertical gripper & screw bit should point straight down ([0, 0, -1]) at stations
        tool_align = float(np.dot(axis, np.array([0.0, 0.0, -1.0])))
        collided = self._has_env_collision()
        if collided:
            self.collision_steps += 1

        # Strictly non-positive per-step shaping cost so finishing early with tight
        # position, vertical tool alignment (>=0.92), and zero collisions is strictly optimal.
        orient_err = 1.0 - tool_align  # 0 when perfectly vertical downward, 2 when inverted
        reward = (
            -2.0 * dist
            - 0.85 * orient_err
            - 0.015 * float(np.sum(act * act))
            - (1.5 if collided else 0.0)
        )

        at_goal = dist <= self.success_tol and tool_align >= 0.92
        if at_goal:
            self.hold_steps += 1
            reward += 0.5
        else:
            self.hold_steps = 0

        terminated = self.hold_steps >= 3
        if terminated:
            reward += 40.0
        truncated = self.step_count >= self.max_steps

        info = {
            'dist_m': dist,
            'tool_align': tool_align,
            'collided': collided,
            'collision_steps': self.collision_steps,
            'is_success': bool(terminated),
            'station': self.target_name,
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
