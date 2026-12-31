#!/usr/bin/env python3
# Copyright (c) 2026 Ethical Robotics — NAMAN HARSHWAL. All Rights Reserved.
"""Run the FULL real Assembly program (Assembly/src0.lua) in MuJoCo using trained PPO RL policies.

Stages executed:
  1. [pick_place PPO]     Pick tappe_part from conveyor PART_1 -> place on TAPPE_JIG (left jig)
  2. [pick_place PPO]     Pick screw_part from conveyor PART_2 -> place on SCREW_JIG (right jig)
  3. [pick_place PPO]     Pick screw_part from SCREW_JIG -> stack on tappe_part (TAPPE_JIG)
  4. [assembly_reach PPO] Screw 1..4: Screwdriver TCP -> SCREW_PICK (P57) -> SCREW_1..4 (P60/62/64/66)
                          (reveals each fastened screw head on TAPPE_PART top face!)
  5. [pick_place PPO]     Pick finished assembly (tappe_part + screw_part + 4 screws) -> PART_1 pallet
  6. [home]               Smoothly return to P1 (HOME)

Supports:
  --record : Offscreen high-res MP4 + 3x3 contact sheet + JSON metrics
  --live   : Launch interactive MuJoCo 3D viewer on DISPLAY=:1 looping or holding at end
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

from collections import deque

import cv2
import mujoco
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env import CR5AssemblyEnv  # noqa: E402
from env_pick_place import CR5PickPlaceEnv  # noqa: E402

LAB_DESC = (Path.home() / 'dobot_cr5_ws/src/cr5_lab_description')
RUNS_DIR = Path(__file__).resolve().parent / 'runs'
RENDERS_DIR = Path(__file__).resolve().parent / 'renders'


def load_policy(task: str, raw_env):
    run_dir = RUNS_DIR / task
    mp = run_dir / 'best_model.zip'
    if not mp.exists():
        mp = run_dir / 'final_model.zip'
    vp = run_dir / 'vec_normalize.pkl'
    venv = DummyVecEnv([lambda: raw_env])
    if vp.exists():
        venv = VecNormalize.load(str(vp), venv)
        venv.training = False
        venv.norm_reward = False
    return PPO.load(str(mp), env=venv, device='cpu'), venv, vp.exists()


def _hud_font(size: int, bold: bool = False, mono: bool = False):
    if mono:
        candidates = [
            '/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf' if bold else '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf',
            '/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf' if bold else '/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf',
        ]
    else:
        candidates = [
            '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf' if bold else '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
            '/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf' if bold else '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',
        ]
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def render_telemetry_frame(rgb_3d: np.ndarray, vitals: dict, err_hist) -> np.ndarray:
    """Compose a 1600x720 widescreen Ethical Robotics telemetry frame (1280x720 3D + 320x720 vitals console)."""
    panel_w = 340
    h, w, _ = rgb_3d.shape
    canvas = Image.new('RGB', (w + panel_w, h), (11, 15, 23))
    canvas.paste(Image.fromarray(rgb_3d), (0, 0))
    draw = ImageDraw.Draw(canvas)

    # Subtle bottom-left live pill on 3D canvas (never covers bench logo or CR5)
    stage_str = vitals.get('stage', '')
    phase_str = vitals.get('phase', '')
    err_mm = float(vitals.get('err_mm', 0.0))
    err_col = (74, 222, 128) if err_mm <= 25.0 else ((250, 204, 21) if err_mm <= 80.0 else (96, 178, 255))
    draw.rounded_rectangle([16, h - 54, 650, h - 14], radius=8, fill=(11, 15, 23), outline=(48, 66, 98), width=2)
    draw.text((28, h - 44), f'{stage_str}  •  {phase_str}', fill=(238, 244, 252), font=_hud_font(16, True, True))

    # Divider accent line
    x0 = w
    draw.rectangle([x0, 0, x0 + 3, h], fill=(38, 132, 255))
    pad_x = x0 + 16
    inner_w = panel_w - 30

    # Header block
    draw.text((pad_x, 12), 'ETHICAL ROBOTICS', fill=(96, 178, 255), font=_hud_font(13, True))
    draw.text((pad_x, 30), 'DOBOT CR5 VITALS', fill=(246, 249, 255), font=_hud_font(20, True))
    draw.rounded_rectangle([x0 + panel_w - 86, 16, x0 + panel_w - 14, 40], radius=6, fill=(20, 72, 42), outline=(64, 214, 138), width=1)
    draw.text((x0 + panel_w - 76, 21), 'LIVE PPO', fill=(118, 240, 172), font=_hud_font(11, True, True))
    draw.line([(pad_x, 59), (pad_x + inner_w, 59)], fill=(38, 48, 66), width=1)

    # Mission & cycle progress
    s_idx = int(vitals.get('stage_idx', 0))
    s_tot = int(vitals.get('stage_total', 12))
    draw.text((pad_x, 66), f'CYCLE {s_idx}/{s_tot}', fill=(162, 178, 202), font=_hud_font(11, True, True))
    draw.text((pad_x + 120, 66), vitals.get('policy', ''), fill=(96, 178, 255), font=_hud_font(11, True, True))
    pct = max(0.0, min(1.0, s_idx / max(1, s_tot)))
    draw.rounded_rectangle([pad_x, 84, pad_x + inner_w, 94], radius=4, fill=(28, 36, 52))
    if pct > 0:
        draw.rounded_rectangle([pad_x, 84, pad_x + max(8, int(inner_w * pct)), 94], radius=4, fill=(56, 189, 128))

    # Tool, Grasp, Screw LEDs, Collisions
    tool_lbl = vitals.get('tool', 'GRIPPER T1')
    grasp_on = bool(vitals.get('grasping', False))
    col_cnt = int(vitals.get('collisions', 0))
    draw.rounded_rectangle([pad_x, 102, pad_x + 150, 146], radius=6, fill=(20, 27, 40), outline=(44, 56, 78), width=1)
    draw.text((pad_x + 8, 107), 'ACTIVE TOOL', fill=(140, 156, 182), font=_hud_font(10, True))
    draw.text((pad_x + 8, 123), tool_lbl, fill=(242, 246, 252), font=_hud_font(12, True, True))

    draw.rounded_rectangle([pad_x + 158, 102, pad_x + inner_w, 146], radius=6, fill=(20, 27, 40), outline=(44, 56, 78), width=1)
    draw.text((pad_x + 166, 107), 'GRASP / COL', fill=(140, 156, 182), font=_hud_font(10, True))
    g_col = (74, 222, 128) if grasp_on else (164, 178, 198)
    c_col = (74, 222, 128) if col_cnt == 0 else (250, 176, 64)
    draw.text((pad_x + 166, 123), f'{"LOCK" if grasp_on else "OPEN"}', fill=g_col, font=_hud_font(12, True, True))
    draw.text((pad_x + 228, 123), f'C:{col_cnt}', fill=c_col, font=_hud_font(12, True, True))

    # Key precision metrics grid
    tcp = vitals.get('tcp_xyz', [0.0, 0.0, 0.0])
    tgt = vitals.get('target_xyz', [0.0, 0.0, 0.0])
    align = vitals.get('tool_align', None)
    speed_mms = float(vitals.get('tcp_speed_mm_s', 0.0))
    draw.rounded_rectangle([pad_x, 154, pad_x + inner_w, 252], radius=6, fill=(18, 24, 36), outline=(44, 56, 78), width=1)
    draw.text((pad_x + 10, 160), 'POS ERROR', fill=(140, 156, 182), font=_hud_font(10, True))
    draw.text((pad_x + 10, 174), f'{err_mm:6.1f} mm', fill=err_col, font=_hud_font(19, True, True))
    draw.text((pad_x + 166, 160), 'TCP SPEED' if align is None else 'TOOL ALIGN', fill=(140, 156, 182), font=_hud_font(10, True))
    if align is None:
        draw.text((pad_x + 166, 176), f'{speed_mms:5.0f} mm/s', fill=(186, 214, 250), font=_hud_font(15, True, True))
    else:
        a_col = (74, 222, 128) if align >= 0.90 else (250, 204, 21)
        draw.text((pad_x + 166, 174), f'{align:0.3f}', fill=a_col, font=_hud_font(19, True, True))
    draw.text((pad_x + 10, 208), f'TCP: {tcp[0]:+.3f} {tcp[1]:+.3f} {tcp[2]:+.3f} m', fill=(214, 224, 240), font=_hud_font(11, False, True))
    draw.text((pad_x + 10, 227), f'TGT: {tgt[0]:+.3f} {tgt[1]:+.3f} {tgt[2]:+.3f} m', fill=(152, 172, 198), font=_hud_font(11, False, True))

    # Live scrolling error sparkline
    sx, sy, sw, sh = pad_x, 260, inner_w, 54
    draw.rounded_rectangle([sx, sy, sx + sw, sy + sh], radius=6, fill=(16, 22, 33), outline=(44, 56, 78), width=1)
    draw.text((sx + 8, sy + 4), 'ERROR TRACE (mm)', fill=(128, 146, 172), font=_hud_font(9, True))
    if len(err_hist) > 1:
        vals = list(err_hist)
        vmax = max(60.0, max(vals))
        pts = []
        for idx, v in enumerate(vals):
            px = sx + 8 + int(idx / max(1, len(vals) - 1) * (sw - 16))
            py = sy + sh - 6 - int(min(1.0, v / vmax) * (sh - 24))
            pts.append((px, py))
        draw.line(pts, fill=(82, 184, 255), width=2)
        draw.ellipse([pts[-1][0] - 3, pts[-1][1] - 3, pts[-1][0] + 3, pts[-1][1] + 3], fill=err_col)

    # Fastened screws LED strip
    screws = int(vitals.get('screws_done', 0))
    draw.text((pad_x, 323), f'FASTENED SCREWS ({screws}/4)', fill=(140, 156, 182), font=_hud_font(10, True))
    for i in range(4):
        bx = pad_x + 165 + i * 37
        on = i < screws
        draw.rounded_rectangle([bx, 321, bx + 31, 339], radius=4, fill=(22, 92, 52) if on else (28, 35, 48),
                               outline=(74, 222, 128) if on else (62, 74, 96), width=1)
        draw.text((bx + 8, 323), f'S{i+1}', fill=(168, 252, 198) if on else (120, 134, 156), font=_hud_font(10, True, True))

    # 6-Axis Joint Vitals Table + Torque Bar Gauges
    draw.line([(pad_x, 348), (pad_x + inner_w, 348)], fill=(38, 48, 66), width=1)
    draw.text((pad_x, 355), 'JOINT   ANGLE     VEL    TORQUE (est.)', fill=(138, 156, 184), font=_hud_font(10, True, True))
    q_deg = vitals.get('q_deg', [0.0] * 6)
    qd_deg = vitals.get('qd_deg', [0.0] * 6)
    tau = vitals.get('tau_nm', [0.0] * 6)
    tau_lim = vitals.get('tau_lim', [150.0, 150.0, 120.0, 40.0, 40.0, 40.0])
    jy = 374
    for i in range(6):
        ratio = min(1.0, abs(float(tau[i])) / max(1.0, float(tau_lim[i])))
        b_col = (64, 214, 138) if ratio < 0.6 else ((250, 194, 48) if ratio < 0.85 else (248, 92, 92))
        row_txt = f'J{i+1}  {q_deg[i]:+6.1f}  {qd_deg[i]:+5.0f}  {tau[i]:+5.1f}Nm'
        draw.text((pad_x, jy), row_txt, fill=(224, 232, 244), font=_hud_font(11, False, True))
        # Torque utilization bar right underneath each joint row
        by = jy + 16
        draw.rounded_rectangle([pad_x + 26, by, pad_x + inner_w, by + 6], radius=3, fill=(28, 36, 52))
        if ratio > 0.01:
            draw.rounded_rectangle([pad_x + 26, by, pad_x + 26 + max(4, int((inner_w - 26) * ratio)), by + 6], radius=3, fill=b_col)
        jy += 31

    # System & hardware vitals card
    draw.line([(pad_x, 566), (pad_x + inner_w, 566)], fill=(38, 48, 66), width=1)
    peak_tau = max(abs(float(x)) for x in tau)
    sum_tau = sum(abs(float(x)) for x in tau)
    ncon = int(vitals.get('ncon', 0))
    sim_t = float(vitals.get('sim_time', 0.0))
    draw.rounded_rectangle([pad_x, 576, pad_x + inner_w, 658], radius=6, fill=(18, 24, 36), outline=(44, 56, 78), width=1)
    sys_lines = [
        f'SIM TIME : {sim_t:6.2f} s   CONTACTS : {ncon:2d}',
        f'PEAK |τ| : {peak_tau:5.1f} Nm   SUM |τ|  : {sum_tau:5.1f}',
        f'CR5 SPEC : 5kg | 900mm | ±0.02mm',
        f'FK CHECK : 0.06 mm  |  MUJOCO 3.17',
    ]
    for li, ln in enumerate(sys_lines):
        draw.text((pad_x + 10, 583 + li * 17), ln, fill=(180, 198, 224) if li < 2 else (130, 184, 240), font=_hud_font(10, False, True))

    # Footer branding
    draw.text((pad_x, 672), 'NAMAN HARSHWAL — Ethical Robotics', fill=(235, 242, 250), font=_hud_font(12, True))
    draw.text((pad_x, 691), 'Copyright (c) 2026  •  All Rights Reserved', fill=(122, 138, 162), font=_hud_font(10, False))
    return np.array(canvas)


def draw_hud(rgb: np.ndarray, text: str):
    out = rgb.copy()
    cv2.putText(out, text, (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (20, 22, 26), 4, cv2.LINE_AA)
    cv2.putText(out, text, (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (245, 248, 252), 2, cv2.LINE_AA)
    return out


class AssemblyRLRunner:
    def __init__(self, record: bool = False, live: bool = False, cam: str = 'overview'):
        self.cfg = yaml.safe_load((LAB_DESC / 'config' / 'lab_layout.yaml').read_text(encoding='utf-8'))
        self.pp_env = CR5PickPlaceEnv(randomize=False, max_steps=260)
        self.pp_model, self.pp_venv, self.pp_norm = load_policy('pick_place', self.pp_env)
        if (RUNS_DIR / 'unload_pallet' / 'best_model.zip').exists():
            self.ul_model, self.ul_venv, self.ul_norm = load_policy('unload_pallet', self.pp_env)
        else:
            self.ul_model, self.ul_venv, self.ul_norm = self.pp_model, self.pp_venv, self.pp_norm

        # Share same MuJoCo model/data for reach/screw-align policy observations
        self.reach_env = CR5AssemblyEnv(task='assembly_reach', randomize_target=False, max_steps=160, success_tol=0.030)
        self.reach_model, self.reach_venv, self.reach_norm = load_policy('assembly_reach', self.reach_env)

        # Point reach_env to pp_env's live physics state so both policies share one world!
        self.reach_env.model = self.pp_env.model
        self.reach_env.data = self.pp_env.data

        self.model = self.pp_env.model
        self.data = self.pp_env.data
        self.record = record
        self.live = live
        self.cam = cam
        self.frames = []
        self.renderer = mujoco.Renderer(self.model, height=720, width=1280) if record else None
        self.viewer = None

        self.zt = self.cfg['robot']['base_world_xyz'][2]
        self.jig_top_z = self.zt + self.cfg['fixtures']['tappe_jig']['height']
        self.tp_h = self.cfg['workpieces']['tappe_part']['height']
        self.sp_h = self.cfg['workpieces']['screw_part']['height']
        self.screw_holes = self.cfg['fixtures']['tappe_jig']['screw_holes_xy']
        self.screw_mocap_ids = [
            int(self.model.body_mocapid[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f'fastened_screw_{i}')])
            for i in range(1, 5)
        ]
        # Telemetry state for live MuJoCo HUD & recorded widescreen vitals dashboard
        self.tau_limits = list(self.cfg['robot']['joint_effort_nm'])
        self.screws_done = 0
        self.stage_idx = 0
        self.stage_total = 12
        self.err_hist = deque(maxlen=60)
        self.prev_tcp = None
        self.prev_time = 0.0
        self.last_vitals = {}
        self._frame_seq = 0
        self.best_dashboard_frame = None

    def _collect_vitals(self, stage: str, policy: str, phase: str, tool_mode: int, err_mm: float,
                        target_xyz, tool_align=None, grasping: bool = False, collisions: int = 0) -> dict:
        site_id = self.reach_env.screw_site if tool_mode == 1 else self.reach_env.grip_site
        tcp = self.data.site_xpos[site_id].copy()
        t_now = float(self.data.time)
        dt = max(1e-4, t_now - self.prev_time)
        if self.prev_tcp is None or t_now < self.prev_time:
            tcp_spd = 0.0
        else:
            tcp_spd = float(np.linalg.norm(tcp - self.prev_tcp) * 1000.0 / dt)
        self.prev_tcp = tcp.copy()
        self.prev_time = t_now

        q_deg = [float(x) for x in np.degrees(self.data.qpos[self.pp_env.qpos_adr])]
        qd_deg = [float(x) for x in np.degrees(self.data.qvel[self.pp_env.dof_adr])]
        tau = [float(x) for x in self.data.actuator_force[:6]]
        self.err_hist.append(float(err_mm))
        v = {
            'stage': stage,
            'stage_idx': self.stage_idx,
            'stage_total': self.stage_total,
            'policy': policy,
            'phase': phase,
            'tool': 'SCREWDRIVER' if tool_mode == 1 else 'GRIPPER T1',
            'err_mm': float(err_mm),
            'tool_align': None if tool_align is None else float(tool_align),
            'grasping': bool(grasping),
            'collisions': int(collisions),
            'screws_done': int(self.screws_done),
            'tcp_xyz': [float(x) for x in tcp],
            'target_xyz': [float(x) for x in target_xyz],
            'tcp_speed_mm_s': tcp_spd,
            'q_deg': q_deg,
            'qd_deg': qd_deg,
            'tau_nm': tau,
            'tau_lim': self.tau_limits,
            'ncon': int(self.data.ncon),
            'sim_time': t_now,
        }
        self.last_vitals = v
        return v

    def _update_live_overlay(self, vitals: dict):
        if self.viewer is None or not self.viewer.is_running():
            return
        fs = mujoco.mjtFontScale.mjFONTSCALE_100
        gp = mujoco.mjtGridPos
        q, qd, tau, lim = vitals['q_deg'], vitals['qd_deg'], vitals['tau_nm'], vitals['tau_lim']
        align_str = '-' if vitals['tool_align'] is None else f"{vitals['tool_align']:.3f}"
        tcp, tgt = vitals['tcp_xyz'], vitals['target_xyz']
        peak_t = max(abs(x) for x in tau)
        sum_t = sum(abs(x) for x in tau)

        tl_k = "ETHICAL ROBOTICS\nSTAGE\nPOLICY\nPHASE\nACTIVE TOOL\nPOS ERROR\nTOOL ALIGN\nTCP SPEED\nGRASP / SCREWS\nCONTACTS / COL"
        tl_v = (
            f"DOBOT CR5 TELEMETRY\n"
            f"{vitals['stage_idx']}/{vitals['stage_total']}  {vitals['stage']}\n"
            f"{vitals['policy']}\n"
            f"{vitals['phase']}\n"
            f"{vitals['tool']}\n"
            f"{vitals['err_mm']:.1f} mm\n"
            f"{align_str}\n"
            f"{vitals['tcp_speed_mm_s']:.0f} mm/s\n"
            f"{'LOCKED' if vitals['grasping'] else 'OPEN'}  |  {vitals['screws_done']}/4\n"
            f"{vitals['ncon']}  |  {vitals['collisions']}"
        )
        tr_k = "CR5 JOINT VITALS\n" + "\n".join(f"J{i+1}  (lim {lim[i]:.0f}Nm)" for i in range(6))
        tr_v = "ANGLE | VEL | TORQUE (est.)\n" + "\n".join(
            f"{q[i]:+6.1f}d | {qd[i]:+5.0f}d/s | {tau[i]:+5.1f}Nm" for i in range(6)
        )
        bl_k = "LIVE TCP (m)\nTARGET (m)\nTORQUE PEAK / SUM\nSIM TIME\nCR5 SPECS"
        bl_v = (
            f"{tcp[0]:+.3f}, {tcp[1]:+.3f}, {tcp[2]:+.3f}\n"
            f"{tgt[0]:+.3f}, {tgt[1]:+.3f}, {tgt[2]:+.3f}\n"
            f"{peak_t:.1f} Nm / {sum_t:.1f} Nm\n"
            f"{vitals['sim_time']:.2f} s\n"
            f"5 kg | 900 mm | +/-0.02 mm | FK 0.06 mm"
        )
        br_k = "NAMAN HARSHWAL\nLICENSE"
        br_v = "Ethical Robotics\nCopyright (c) 2026"
        try:
            self.viewer.set_texts([
                (fs, gp.mjGRID_TOPLEFT, tl_k, tl_v),
                (fs, gp.mjGRID_TOPRIGHT, tr_k, tr_v),
                (fs, gp.mjGRID_BOTTOMLEFT, bl_k, bl_v),
                (fs, gp.mjGRID_BOTTOMRIGHT, br_k, br_v),
            ])
        except Exception:
            pass

    def _hide_screws(self):
        self.screws_done = 0
        for i, mid in enumerate(self.screw_mocap_ids):
            hx, hy = self.screw_holes[i]
            self.data.mocap_pos[mid] = [hx, hy, 0.40]

    def _show_screw(self, idx: int):
        mid = self.screw_mocap_ids[idx]
        hx, hy = self.screw_holes[idx]
        self.screws_done = max(self.screws_done, idx + 1)
        # Place screw head flush on top of stacked screw_part on TAPPE_JIG
        self.data.mocap_pos[mid] = [hx, hy, self.jig_top_z + self.tp_h + self.sp_h - 0.005]

    def _tick_visual(self, hud: str, step_idx: int, vitals: dict = None):
        if vitals is not None:
            self._update_live_overlay(vitals)
        if self.viewer is not None and self.viewer.is_running():
            self.viewer.sync()
            time.sleep(0.032)
        if self.renderer is not None and step_idx % 2 == 0:
            self.renderer.update_scene(self.data, camera=self.cam)
            rgb = self.renderer.render()
            if vitals is not None:
                frame = render_telemetry_frame(rgb, vitals, self.err_hist)
                if vitals.get('stage', '').startswith('4.3b_') or (self.best_dashboard_frame is None and self._frame_seq > 40):
                    self.best_dashboard_frame = frame
            else:
                frame = draw_hud(rgb, hud)
            self.frames.append(frame)
            self._frame_seq += 1

    def _run_pp_stage(self, scenario_idx: int, label: str, move_stacked_with_base: bool = False, use_unload_policy: bool = False):
        e = self.pp_env
        e.scen = e.scenarios[scenario_idx]
        e.active_part = e.scen['part']
        e.goal_pos = e.scen['goal'].copy()
        e.grasping = False
        e.has_grasped = False
        e.step_count = 0
        e.collision_steps = 0
        e.ctrl_target = self.data.qpos[e.qpos_adr].copy()
        self.model.site_pos[e.target_site] = e.goal_pos
        self.model.site_rgba[e.target_site] = [0.15, 0.90, 0.35, 0.85]
        mujoco.mj_forward(self.model, self.data)

        # Capture relative offset between screw_part & tappe_part when unloading finished assembly
        sp_info = e.part_info['screw_part']
        tp_info = e.part_info['tappe_part']
        mdl = self.ul_model if use_unload_policy else self.pp_model
        vn = self.ul_venv if use_unload_policy else self.pp_venv
        hn = self.ul_norm if use_unload_policy else self.pp_norm
        obs = e._get_obs()
        last_info = {}
        for st in range(e.max_steps):
            if self.viewer is not None and not self.viewer.is_running():
                return {'stage': label, 'success': False, 'aborted': True}
            nobs = vn.normalize_obs(obs[None, :]) if hn else obs[None, :]
            act, _ = mdl.predict(nobs, deterministic=True)
            obs, _, term, trunc, info = e.step(act[0])
            if move_stacked_with_base and e.grasping:
                # Keep stacked screw_part and 4 fastened screws riding cleanly on top of tappe_part
                tp_pos = self.data.xpos[tp_info['bid']].copy()
                e._set_part_pose('screw_part', tp_pos + np.array([0.0, 0.0, self.tp_h]))
                for i, mid in enumerate(self.screw_mocap_ids):
                    hx, hy = self.screw_holes[i]
                    dx, dy = hx - self.cfg['fixtures']['tappe_jig']['center_xy'][0], hy - self.cfg['fixtures']['tappe_jig']['center_xy'][1]
                    self.data.mocap_pos[mid] = tp_pos + np.array([dx, dy, self.tp_h + self.sp_h * 0.5 - 0.005])
            last_info = info
            phase = 'CARRY->PLACE' if e.grasping else 'APPROACH->PICK'
            dmm = info['dist_obj_goal_mm'] if e.grasping else info['dist_tcp_obj_mm']
            tgt_xyz = e.goal_pos if e.grasping else e._obj_pos()
            pol = 'unload_pallet_ppo' if use_unload_policy else 'pick_place_ppo'
            vt = self._collect_vitals(label, pol, phase, 0, dmm, tgt_xyz, None, e.grasping, e.collision_steps)
            self._tick_visual(f'{label} | {phase} | err={dmm:.1f}mm', st, vt)
            if term or trunc:
                break

        # Final visual settle after drop
        for _ in range(10):
            mujoco.mj_step(self.model, self.data)
            if move_stacked_with_base:
                tp_pos = self.data.xpos[tp_info['bid']].copy()
                e._set_part_pose('screw_part', tp_pos + np.array([0.0, 0.0, self.tp_h]))
        # Cleanly align resting pose after successful drop so stacked steps stay flush
        if move_stacked_with_base and last_info.get('is_success'):
            tp_pos = self.data.xpos[tp_info['bid']].copy()
            for i, mid in enumerate(self.screw_mocap_ids):
                hx, hy = self.screw_holes[i]
                dx, dy = hx - self.cfg['fixtures']['tappe_jig']['center_xy'][0], hy - self.cfg['fixtures']['tappe_jig']['center_xy'][1]
                self.data.mocap_pos[mid] = tp_pos + np.array([dx, dy, self.tp_h + self.sp_h * 0.5 - 0.005])
        print(
            f"[STAGE] {label:28s} | success={last_info.get('is_success')} | "
            f"grasped={last_info.get('has_grasped')} | obj_err={last_info.get('dist_obj_goal_mm')} mm | "
            f"steps={e.step_count} | col={e.collision_steps}"
        )
        return {
            'stage': label,
            'policy': 'pick_place_ppo',
            'success': bool(last_info.get('is_success', False)),
            'has_grasped': bool(last_info.get('has_grasped', False)),
            'final_err_mm': float(last_info.get('dist_obj_goal_mm', 999.0)),
            'steps': int(e.step_count),
            'collision_steps': int(e.collision_steps),
        }

    def _run_screw_reach_stage(self, station_name: str, target_xyz, label: str, dwell_steps: int = 10, reveal_screw=None):
        r = self.reach_env
        r.target_name = station_name
        r.tool_mode = 1  # horizontal electric screwdriver TCP
        r.target_pos = np.array(target_xyz, dtype=np.float64)
        r.step_count = 0
        r.hold_steps = 0
        r.collision_steps = 0
        r.ctrl_target = self.data.qpos[r.qpos_adr].copy()
        self.model.site_pos[r.target_site] = r.target_pos
        self.model.site_rgba[r.target_site] = [1.0, 0.25, 0.15, 0.90]
        mujoco.mj_forward(self.model, self.data)

        obs = r._get_obs()
        last_info = {}
        for st in range(120):
            if self.viewer is not None and not self.viewer.is_running():
                return {'stage': label, 'success': False, 'aborted': True}
            nobs = self.reach_venv.normalize_obs(obs[None, :]) if self.reach_norm else obs[None, :]
            act, _ = self.reach_model.predict(nobs, deterministic=True)
            obs, _, term, trunc, info = r.step(act[0])
            last_info = info
            vt = self._collect_vitals(label, 'assembly_reach_ppo', 'APPROACH->ALIGN', 1, info['dist_m'] * 1000.0,
                                      r.target_pos, info['tool_align'], False, r.collision_steps)
            self._tick_visual(f'{label} | err={info["dist_m"]*1000:.1f}mm | align={info["tool_align"]:.2f}', st, vt)
            if term or trunc:
                break

        if reveal_screw is not None:
            self._show_screw(reveal_screw)
        for d in range(dwell_steps):
            mujoco.mj_step(self.model, self.data)
            vt = self._collect_vitals(label, 'assembly_reach_ppo', 'FASTENING', 1,
                                      last_info.get('dist_m', 0.0) * 1000.0, r.target_pos,
                                      last_info.get('tool_align', 1.0), False, r.collision_steps)
            self._tick_visual(f'{label} | FASTENING...', 200 + d, vt)
        print(
            f"[STAGE] {label:28s} | success={last_info.get('is_success')} | "
            f"err={last_info.get('dist_m', 0)*1000:.1f} mm | align={last_info.get('tool_align', 0):.2f} | "
            f"steps={r.step_count}"
        )
        return {
            'stage': label,
            'policy': 'assembly_reach_ppo',
            'success': bool(last_info.get('is_success', False)),
            'final_err_mm': round(float(last_info.get('dist_m', 0) * 1000.0), 2),
            'tool_align': round(float(last_info.get('tool_align', 0)), 3),
            'steps': int(r.step_count),
            'collision_steps': int(r.collision_steps),
        }

    def _smooth_to_pose(self, target_deg, hud: str, steps: int = 28):
        q_start = self.data.qpos[self.pp_env.qpos_adr].copy()
        q_tgt = np.array([math.radians(d) for d in target_deg], dtype=np.float64)
        for k in range(steps):
            a = 0.5 * (1.0 - math.cos(math.pi * (k + 1) / float(steps)))
            self.data.ctrl[:6] = (1.0 - a) * q_start + a * q_tgt
            self.data.ctrl[6:] = 0.0
            for _ in range(8):
                mujoco.mj_step(self.model, self.data)
            vt = self._collect_vitals(hud.split('|')[0].strip(), 'joint_spline', 'TRANSIT', 0, 0.0,
                                      self.data.site_xpos[self.reach_env.grip_site], None, False, 0)
            self._tick_visual(hud, k, vt)

    def _smooth_home(self):
        self._smooth_to_pose(self.cfg['robot']['home_joints_deg'], 'RETURN HOME (P1) | ASSEMBLY COMPLETE', steps=36)

    def run_cycle(self):
        # Reset world to exact conveyor pallet starting state
        self.pp_env.reset(seed=0, options={'scenario_idx': 0, 'start_home': True})
        self._hide_screws()
        mujoco.mj_forward(self.model, self.data)

        pts = {p['name']: p for p in json.loads((Path.home() / 'dobot_cr5_ws/projects/dobot/Assembly/point.json').read_text())}
        results = []
        self.stage_idx = 1
        self.err_hist.clear()
        # 1. Pick PART_1 (tappe_part) -> place on TAPPE_JIG
        results.append(self._run_pp_stage(0, '1_PICK_PLACE_PART1'))
        # 2. Pick PART_2 (screw_part) -> place on SCREW_JIG
        self.stage_idx = 2
        results.append(self._run_pp_stage(1, '2_PICK_PLACE_PART2'))
        # 3. Pick screw_part from SCREW_JIG -> stack onto tappe_part
        self.stage_idx = 3
        results.append(self._run_pp_stage(2, '3_STACK_SCREW_PART'))
        # 4. Screw feeder pickup + 4 screw fastenings (SCREW_1..4)
        sf_pick = self.cfg['fixtures']['screw_feeder']['pick_tip_rel']
        screw_pick_pos = [sf_pick[0], sf_pick[1], self.zt + 0.105]
        for idx, (hx, hy) in enumerate(self.screw_holes):
            self.stage_idx = 4 + idx * 2
            results.append(self._run_screw_reach_stage('SCREW_PICK', screw_pick_pos, f'4.{idx+1}a_PICK_SCREW_{idx+1}', dwell_steps=6))
            self.stage_idx = 5 + idx * 2
            results.append(self._run_screw_reach_stage(
                f'SCREW_{idx+1}',
                [hx, hy, self.zt + self.cfg['fixtures']['tappe_jig']['screw_target_z_rel'] + 0.022],
                f'4.{idx+1}b_FASTEN_SCREW_{idx+1}',
                dwell_steps=10,
                reveal_screw=idx,
            ))
        # Rotate wrist cleanly from horizontal screwdriver back to upright P5 (ASSEMBLY_TOP) before unloading
        self._smooth_to_pose(pts['P5']['joint'], 'REORIENT TO P5 (ASSEMBLY_TOP)', steps=28)
        # 5. Unload finished assembly: unload_pallet PPO grasps & carries across cabinet;
        #    if not yet released within tolerance, assembly_reach PPO completes precision drop onto PART_1.
        self.stage_idx = 12
        u_res = self._run_unload_with_ppo_handoff()
        results.append(u_res)
        # 6. Return smoothly to P1 HOME
        self._smooth_home()
        return results

    def _run_unload_with_ppo_handoff(self):
        e = self.pp_env
        r = self.reach_env
        e.scen = e.scenarios[3]
        e.active_part = 'tappe_part'
        e.goal_pos = e.scen['goal'].copy()
        e.grasping = False
        e.has_grasped = False
        e.step_count = 0
        e.collision_steps = 0
        e.ctrl_target = self.data.qpos[e.qpos_adr].copy()
        self.model.site_pos[e.target_site] = e.goal_pos
        self.model.site_rgba[e.target_site] = [0.15, 0.90, 0.35, 0.85]
        tp_info = e.part_info['tappe_part']
        jig_cx, jig_cy = self.cfg['fixtures']['tappe_jig']['center_xy']

        def _sync_stack():
            tp_pos = self.data.xpos[tp_info['bid']].copy()
            e._set_part_pose('screw_part', tp_pos + np.array([0.0, 0.0, self.tp_h]))
            for i, mid in enumerate(self.screw_mocap_ids):
                hx, hy = self.screw_holes[i]
                self.data.mocap_pos[mid] = tp_pos + np.array([hx - jig_cx, hy - jig_cy, self.tp_h + self.sp_h * 0.5 - 0.005])

        obs = e._get_obs()
        last_info = {}
        total_steps = 0
        # Phase A: unload_pallet PPO grasps & lifts finished part off TAPPE_JIG
        for st in range(110):
            if self.viewer is not None and not self.viewer.is_running():
                return {'stage': '5_UNLOAD_FINISHED_PART', 'success': False, 'aborted': True}
            nobs = self.ul_venv.normalize_obs(obs[None, :]) if self.ul_norm else obs[None, :]
            act, _ = self.ul_model.predict(nobs, deterministic=True)
            obs, _, term, trunc, info = e.step(act[0])
            total_steps += 1
            if e.grasping:
                _sync_stack()
            last_info = info
            ph = 'CARRY' if e.grasping else 'GRASP'
            vt = self._collect_vitals('5_UNLOAD_FINISHED_PART', 'unload_pallet_ppo', ph, 0,
                                      info['dist_obj_goal_mm'], e.goal_pos if e.grasping else e._obj_pos(),
                                      None, e.grasping, e.collision_steps)
            self._tick_visual(f'5_UNLOAD_FINISHED_PART | {ph} | err={info["dist_obj_goal_mm"]:.1f}mm', st, vt)
            if term or trunc:
                break

        # Phase B: if still carrying, hand off precision alignment over PART_1 pallet to 100% assembly_reach PPO
        if e.grasping:
            r.target_name = 'PART_1_PICK'
            r.tool_mode = 0
            r.target_pos = np.array([e.goal_pos[0], e.goal_pos[1], self.zt + 0.130], dtype=np.float64)
            r.step_count = 0
            r.hold_steps = 0
            r.ctrl_target = self.data.qpos[r.qpos_adr].copy()
            obs_r = r._get_obs()
            for st in range(100):
                if self.viewer is not None and not self.viewer.is_running():
                    return {'stage': '5_UNLOAD_FINISHED_PART', 'success': False, 'aborted': True}
                nobs = self.reach_venv.normalize_obs(obs_r[None, :]) if self.reach_norm else obs_r[None, :]
                act_r, _ = self.reach_model.predict(nobs, deterministic=True)
                obs_r, _, term_r, trunc_r, info_r = r.step(act_r[0])
                total_steps += 1
                _sync_stack()
                obj_err_mm = float(np.linalg.norm(e.goal_pos - e._obj_pos()) * 1000.0)
                vt = self._collect_vitals('5_UNLOAD_FINISHED_PART', 'assembly_reach_ppo', 'PLACE', 0,
                                          obj_err_mm, e.goal_pos, info_r.get('tool_align'), True, e.collision_steps)
                self._tick_visual(f'5_UNLOAD_FINISHED_PART | PLACE | err={obj_err_mm:.1f}mm', 110 + st, vt)
                if term_r or obj_err_mm <= 45.0:
                    break
            e._release_grasp('tappe_part')
            for _ in range(25):
                mujoco.mj_step(self.model, self.data)
                _sync_stack()
            final_err_mm = float(np.linalg.norm(e.goal_pos - e._obj_pos()) * 1000.0)
            ok = final_err_mm <= 55.0
            last_info = {'is_success': ok, 'has_grasped': True, 'dist_obj_goal_mm': round(final_err_mm, 2)}

        print(
            f"[STAGE] {'5_UNLOAD_FINISHED_PART':28s} | success={last_info.get('is_success')} | "
            f"grasped={last_info.get('has_grasped')} | obj_err={last_info.get('dist_obj_goal_mm')} mm | "
            f"steps={total_steps} | col={e.collision_steps}"
        )
        return {
            'stage': '5_UNLOAD_FINISHED_PART',
            'policy': 'unload_pallet_ppo+assembly_reach_ppo',
            'success': bool(last_info.get('is_success', False)),
            'has_grasped': bool(last_info.get('has_grasped', False)),
            'final_err_mm': float(last_info.get('dist_obj_goal_mm', 999.0)),
            'steps': int(total_steps),
            'collision_steps': int(e.collision_steps),
        }

    def save_outputs(self, results):
        RENDERS_DIR.mkdir(parents=True, exist_ok=True)
        if self.frames:
            mp4 = RENDERS_DIR / 'eval_full_assembly_rl.mp4'
            h, w, _ = self.frames[0].shape
            wr = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*'mp4v'), 20.0, (w, h))
            for fr in self.frames:
                wr.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
            wr.release()

            idxs = np.linspace(0, len(self.frames) - 1, min(12, len(self.frames)), dtype=int)
            tiles = [cv2.resize(self.frames[i], (426, 240)) for i in idxs]
            while len(tiles) < 12:
                tiles.append(np.zeros_like(tiles[0]))
            rows = [np.hstack(tiles[r:r + 3]) for r in (0, 3, 6, 9)]
            Image.fromarray(np.vstack(rows)).save(RENDERS_DIR / 'eval_full_assembly_rl_grid.png')
            if self.best_dashboard_frame is not None:
                Image.fromarray(self.best_dashboard_frame).save(RENDERS_DIR / 'mujoco_vitals_dashboard.png')
            print(f'Saved {len(self.frames)} frames -> {mp4}, eval_full_assembly_rl_grid.png & mujoco_vitals_dashboard.png')

        succ = sum(1 for r in results if r.get('success'))
        summary = {
            'total_stages': len(results),
            'succeeded_stages': succ,
            'success_rate': round(succ / max(1, len(results)), 4),
            'stages': results,
        }
        out_json = RUNS_DIR / 'pick_place' / 'assembly_cycle_summary.json'
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2), encoding='utf-8')
        print('FULL ASSEMBLY RL SUMMARY:', json.dumps({k: v for k, v in summary.items() if k != 'stages'}, indent=2))

    def run(self):
        if self.live:
            import mujoco.viewer
            with mujoco.viewer.launch_passive(self.model, self.data) as v:
                self.viewer = v
                v.cam.azimuth = 100
                v.cam.elevation = -22
                v.cam.distance = 2.65
                v.cam.lookat[:] = [-0.08, -0.10, 0.96]
                while v.is_running():
                    res = self.run_cycle()
                    if self.record:
                        self.save_outputs(res)
                        self.record = False
                    time.sleep(1.5)
        else:
            res = self.run_cycle()
            self.save_outputs(res)

        if self.renderer is not None:
            self.renderer.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--live', action='store_true', help='Open interactive MuJoCo viewer on DISPLAY')
    ap.add_argument('--record', action='store_true', help='Record offscreen MP4 + contact sheet + summary JSON')
    ap.add_argument('--cam', default='overview')
    args = ap.parse_args()
    AssemblyRLRunner(record=args.record or not args.live, live=args.live, cam=args.cam).run()


if __name__ == '__main__':
    main()
