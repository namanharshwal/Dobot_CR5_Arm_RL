#!/usr/bin/env python3
# Copyright (c) 2026 Ethical Robotics — NAMAN HARSHWAL. All Rights Reserved.
"""Generate MuJoCo 3.17 MJCF model of the NIMS CR5 Assembly Station from the shared lab_layout.yaml.

Includes an automated FK verification pass comparing gripper_tcp & screwdriver_tcp sites
against DobotStudio Pro's real taught point.json poses.
"""

import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml

LAB_DESC = (Path.home() / 'dobot_cr5_ws/src/cr5_lab_description')
sys.path.insert(0, str(LAB_DESC / 'scripts'))
from generate_lab_assets import collect_lab_primitives, rpy_from_axis  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / 'assets'
SRC_URDF = (Path.home() / 'dobot_cr5_ws/src/DOBOT_6Axis_ROS2_V4/dobot_rviz/urdf/cr5_robot.urdf')
POINT_JSON = (Path.home() / 'dobot_cr5_ws/projects/dobot/Assembly/point.json')


def fmt(vals) -> str:
    return ' '.join(f'{float(v):.6f}' for v in vals)


def rpy_to_quat_wxyz(r: float, p: float, y: float):
    """URDF intrinsic ZYX / extrinsic XYZ RPY -> MuJoCo quaternion (w, x, y, z)."""
    cr, sr = math.cos(r * 0.5), math.sin(r * 0.5)
    cp, sp = math.cos(p * 0.5), math.sin(p * 0.5)
    cy, sy = math.cos(y * 0.5), math.sin(y * 0.5)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y_ = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return [w, x, y_, z]


def parse_cr5_urdf():
    root = ET.parse(SRC_URDF).getroot()
    links = {}
    for lk in root.findall('link'):
        nm = lk.attrib['name']
        if nm == 'dummy_link':
            continue
        inert = lk.find('inertial')
        origin = inert.find('origin') if inert is not None else None
        ipos = [float(v) for v in origin.attrib.get('xyz', '0 0 0').split()] if origin is not None else [0, 0, 0]
        mass = float(inert.find('mass').attrib['value']) if inert is not None else 0.1
        ii = inert.find('inertia') if inert is not None else None
        full = [
            float(ii.attrib['ixx']), float(ii.attrib['iyy']), float(ii.attrib['izz']),
            float(ii.attrib['ixy']), float(ii.attrib['ixz']), float(ii.attrib['iyz']),
        ] if ii is not None else [1e-4, 1e-4, 1e-4, 0, 0, 0]
        mesh_fn = lk.find('.//mesh').attrib['filename'].split('/')[-1]
        links[nm] = dict(ipos=ipos, mass=mass, fullinertia=full, mesh=mesh_fn)

    joints = {}
    for j in root.findall('joint'):
        nm = j.attrib['name']
        if nm == 'dummy_joint':
            continue
        o = j.find('origin')
        xyz = [float(v) for v in o.attrib['xyz'].split()]
        rpy = [float(v) for v in o.attrib['rpy'].split()]
        lim = j.find('limit')
        lo, hi = float(lim.attrib['lower']), float(lim.attrib['upper'])
        joints[nm] = dict(xyz=xyz, rpy=rpy, lo=lo, hi=hi)
    return links, joints


def build_mjcf_xml(cfg, prims) -> str:
    links, joints = parse_cr5_urdf()
    mesh_dir = LAB_DESC / 'meshes' / 'cr5'
    tex_dir = LAB_DESC / 'meshes' / 'textures'

    link_colors = {
        'base_link': (0.68, 0.70, 0.73, 1.0),
        'Link1': (0.68, 0.70, 0.73, 1.0),
        'Link2': (0.93, 0.94, 0.95, 1.0),
        'Link3': (0.93, 0.94, 0.95, 1.0),
        'Link4': (0.93, 0.94, 0.95, 1.0),
        'Link5': (0.93, 0.94, 0.95, 1.0),
        'Link6': (0.88, 0.90, 0.92, 1.0),
    }

    # --- Assets ---
    colored_dir = LAB_DESC / 'meshes' / 'cr5_colored'
    colored_manifest = json.loads((colored_dir / 'manifest.json').read_text(encoding='utf-8'))
    asset_lines = [
        f'    <mesh name="m_{nm}_{p["zone"]}" file="{colored_dir / p["file"]}" inertia="shell"/>'
        for nm, parts in colored_manifest.items()
        for p in parts
    ] + [
        f'    <mesh name="m_{nm}_col" file="{mesh_dir / info["mesh"]}"/>'
        for nm, info in links.items()
    ]
    asset_lines += [
        f'    <texture name="tex_floor" type="2d" file="{tex_dir / "lab_floor_tile.png"}"/>',
        f'    <material name="mat_floor" texture="tex_floor" texrepeat="10 10" reflectance="0.08" specular="0.25" shininess="0.3"/>',
        f'    <texture name="tex_banner" type="2d" file="{tex_dir / "assembly_station_banner.png"}"/>',
        f'    <material name="mat_banner" texture="tex_banner" specular="0.1" shininess="0.1"/>',
        f'    <texture name="tex_wall" type="2d" file="{tex_dir / "cr5_poster_wall.png"}"/>',
        f'    <material name="mat_wall" texture="tex_wall" specular="0.05" shininess="0.05"/>',
        f'    <texture name="tex_sensor" type="2d" file="{tex_dir / "sensor_display.png"}"/>',
        f'    <material name="mat_sensor" texture="tex_sensor" emission="0.15"/>',
        f'    <texture name="tex_hazard" type="2d" file="{tex_dir / "hazard_tape.png"}"/>',
        f'    <material name="mat_hazard" texture="tex_hazard" texrepeat="3 1"/>',
        f'    <texture name="tex_table" type="2d" file="{tex_dir / "table_black.png"}"/>',
        f'    <material name="mat_table" texture="tex_table" texrepeat="2 2" specular="0.28" shininess="0.25"/>',
        f'    <material name="mat_alu" rgba="0.76 0.78 0.80 1" specular="0.65" shininess="0.6"/>',
        f'    <material name="mat_cr5_white" rgba="0.93 0.94 0.95 1" specular="0.35" shininess="0.45"/>',
        f'    <material name="mat_cr5_grey" rgba="0.68 0.70 0.73 1" specular="0.45" shininess="0.45"/>',
        f'    <material name="mat_glow_red" rgba="0.98 0.22 0.18 1" emission="0.8" specular="0.9" shininess="0.9"/>',
        f'    <material name="mat_glow_blue" rgba="0.15 0.50 1.0 1" emission="0.8" specular="0.9" shininess="0.9"/>',
        f'    <material name="mat_zone_grey" rgba="0.56 0.59 0.63 1" specular="0.50" shininess="0.50"/>',
        f'    <material name="mat_zone_dark" rgba="0.22 0.24 0.27 1" specular="0.35" shininess="0.35"/>',
        f'    <material name="mat_zone_blue" rgba="0.11 0.24 0.52 1" specular="0.55" shininess="0.55"/>',
        f'    <material name="mat_zone_white" rgba="0.89 0.90 0.92 1" specular="0.32" shininess="0.40"/>',
        f'    <material name="mat_zone_silver" rgba="0.68 0.71 0.75 1" specular="0.65" shininess="0.65"/>',
        f'    <material name="mat_zone_strap" rgba="0.09 0.09 0.10 1" specular="0.12" shininess="0.15"/>',
        f'    <material name="mat_zone_green_led" rgba="0.16 0.88 0.42 1" emission="0.7" specular="0.8" shininess="0.8"/>',
    ]

    # --- Worldbody static lab environment ---
    tex_map = {
        'lab_floor': 'mat_floor',
        'cab_banner': 'mat_banner',
        'lab_back_wall': 'mat_wall',
        'sensor_box_face': 'mat_sensor',
        'hazard_tape': 'mat_hazard',
        'cab_tabletop': 'mat_table',
    }
    env_lines = []
    for pr in prims:
        quat = rpy_to_quat_wxyz(*pr['rpy'])
        col_attr = 'contype="1" conaffinity="1"' if pr['collide'] else 'contype="0" conaffinity="0"'
        mat_or_rgba = (
            f'material="{tex_map[pr["name"]]}"'
            if pr['name'] in tex_map
            else f'rgba="{fmt(pr["rgba"])}"'
        )
        if pr['name'] in ('stack_red', 'sensor_box_led'):
            mat_or_rgba = 'material="mat_glow_red"'
        elif pr['name'] == 'cr5_controller_led':
            mat_or_rgba = 'material="mat_glow_blue"'
        if pr['kind'] == 'box':
            hx, hy, hz = [v * 0.5 for v in pr['size']]
            # Use thin flat plane box orientation for front-facing textures so UV reads upright
            if pr['name'] in ('cab_banner', 'lab_back_wall', 'sensor_box_face'):
                # Rotate +90 deg around X so MuJoCo's +Z face maps cleanly to -Y (facing front camera)!
                q_face = rpy_to_quat_wxyz(math.pi * 0.5, 0.0, 0.0)
                env_lines.append(
                    f'    <geom name="{pr["name"]}" type="box" size="{fmt([hx, hz, hy])}" '
                    f'pos="{fmt(pr["xyz"])}" quat="{fmt(q_face)}" {mat_or_rgba} {col_attr}/>'
                )
            else:
                env_lines.append(
                    f'    <geom name="{pr["name"]}" type="box" size="{fmt([hx, hy, hz])}" '
                    f'pos="{fmt(pr["xyz"])}" quat="{fmt(quat)}" {mat_or_rgba} {col_attr}/>'
                )
        else:
            env_lines.append(
                f'    <geom name="{pr["name"]}" type="cylinder" size="{pr["radius"]:.6f} {pr["length"] * 0.5:.6f}" '
                f'pos="{fmt(pr["xyz"])}" quat="{fmt(quat)}" {mat_or_rgba} {col_attr}/>'
            )

    # --- Dual End-Effector XML attached to Link6 ---
    grip = cfg['tool']['gripper_tcp_in_link6']
    sd_tip = cfg['tool']['screwdriver_tcp_in_link6']
    sd_axis = cfg['tool']['screwdriver_axis_in_link6']
    ax_rpy = rpy_from_axis(sd_axis)
    ax_q = rpy_to_quat_wxyz(*ax_rpy)
    ax_n = math.sqrt(sum(v * v for v in sd_axis))
    ux, uy, uz = [v / ax_n for v in sd_axis]
    sd_z = sd_tip[2]
    b_q = rpy_to_quat_wxyz(0.0, 0.0, math.atan2(uy, ux))

    eef_xml = f'''
              <geom name="eef_flange" type="cylinder" size="0.036 0.006" pos="0 0 0.006" rgba="0.80 0.82 0.85 1" contype="1" conaffinity="1"/>
              <geom name="eef_bracket_top" type="box" size="0.034 0.034 0.006" pos="0 0 0.018" rgba="0.10 0.11 0.12 1" contype="1" conaffinity="1"/>
              <geom name="eef_bracket_side" type="box" size="0.028 0.006 0.030" pos="{fmt([0.016*ux, 0.016*uy, 0.044])}" quat="{fmt(b_q)}" rgba="0.10 0.11 0.12 1" contype="1" conaffinity="1"/>
              <geom name="sd_body" type="cylinder" size="0.020 0.0825" pos="{fmt([-0.055*ux, -0.055*uy, sd_z])}" quat="{fmt(ax_q)}" rgba="0.34 0.48 0.72 1" contype="1" conaffinity="1"/>
              <geom name="sd_chuck" type="cylinder" size="0.013 0.021" pos="{fmt([0.048*ux, 0.048*uy, sd_z])}" quat="{fmt(ax_q)}" rgba="0.80 0.82 0.85 1" contype="1" conaffinity="1"/>
              <geom name="sd_red_collar" type="cylinder" size="0.009 0.013" pos="{fmt([0.132*ux, 0.132*uy, sd_z])}" quat="{fmt(ax_q)}" rgba="0.82 0.16 0.16 1" contype="1" conaffinity="1"/>
              <geom name="sd_bit" type="cylinder" size="0.0040 0.0725" pos="{fmt([0.125*ux, 0.125*uy, sd_z])}" quat="{fmt(ax_q)}" rgba="0.22 0.23 0.25 1" contype="0" conaffinity="0"/>
              <geom name="gripper_neck" type="cylinder" size="0.018 0.012" pos="0 0 0.068" rgba="0.10 0.11 0.12 1" contype="1" conaffinity="1"/>
              <site name="screwdriver_tcp" pos="{fmt(sd_tip)}" quat="{fmt(ax_q)}" size="0.006" rgba="1 0.2 0.15 0.9"/>
              <geom name="gripper_body" type="cylinder" size="0.026 0.028" pos="0 0 0.104" rgba="0.82 0.84 0.86 1" contype="1" conaffinity="1"/>
              <geom name="gripper_rail" type="box" size="0.029 0.013 0.008" pos="0 0 0.138" rgba="0.10 0.11 0.12 1" contype="1" conaffinity="1"/>
              <body name="jaw_left" pos="-0.022 0 0.153">
                <joint name="gripper_left" type="slide" axis="1 0 0" range="0.0 0.016" damping="2.0"/>
                <inertial pos="0 0 0" mass="0.03" diaginertia="1e-5 1e-5 1e-5"/>
                <geom name="jaw_left_geom" type="box" size="0.006 0.009 0.013" rgba="0.80 0.82 0.85 1" friction="1.5 0.01 0.001"/>
              </body>
              <body name="jaw_right" pos="0.022 0 0.153">
                <joint name="gripper_right" type="slide" axis="-1 0 0" range="0.0 0.016" damping="2.0"/>
                <inertial pos="0 0 0" mass="0.03" diaginertia="1e-5 1e-5 1e-5"/>
                <geom name="jaw_right_geom" type="box" size="0.006 0.009 0.013" rgba="0.80 0.82 0.85 1" friction="1.5 0.01 0.001"/>
              </body>
              <site name="gripper_tcp" pos="{fmt(grip)}" size="0.006" rgba="0.15 0.85 0.35 0.9"/>'''

    # --- Nested CR5 kinematic chain ---
    def _inertia_tag(nm):
        info = links[nm]
        return (
            f'<inertial pos="{fmt(info["ipos"])}" mass="{info["mass"]:.6f}" '
            f'fullinertia="{fmt(info["fullinertia"])}"/>'
        )

    def _mesh_geom(nm):
        # Collision mesh (invisible) + multi-zone authentic colored visual meshes
        lines = [
            f'<geom name="g_{nm}_col" type="mesh" mesh="m_{nm}_col" rgba="0 0 0 0" contype="1" conaffinity="1"/>'
        ]
        for p in colored_manifest[nm]:
            lines.append(
                f'<geom name="g_{nm}_{p["zone"]}" type="mesh" mesh="m_{nm}_{p["zone"]}" '
                f'material="mat_zone_{p["zone"]}" contype="0" conaffinity="0"/>'
            )
        return '\n      '.join(lines)

    def _body_open(nm, jn, indent):
        j = joints[jn]
        q = rpy_to_quat_wxyz(*j['rpy'])
        return (
            f'{indent}<body name="{nm}" pos="{fmt(j["xyz"])}" quat="{fmt(q)}">\n'
            f'{indent}  <joint name="{jn}" type="hinge" axis="0 0 1" range="{j["lo"]:.5f} {j["hi"]:.5f}" '
            f'damping="2.5" armature="0.08" frictionloss="0.3"/>\n'
            f'{indent}  {_inertia_tag(nm)}\n'
            f'{indent}  {_mesh_geom(nm)}\n'
        )

    bxyz = cfg['robot']['base_world_xyz']
    bq = rpy_to_quat_wxyz(*cfg['robot']['base_world_rpy'])
    robot_xml = (
        f'    <body name="base_link" pos="{fmt(bxyz)}" quat="{fmt(bq)}">\n'
        f'      {_inertia_tag("base_link")}\n'
        f'      {_mesh_geom("base_link")}\n'
        + _body_open('Link1', 'joint1', '      ')
        + _body_open('Link2', 'joint2', '        ')
        + _body_open('Link3', 'joint3', '          ')
        + _body_open('Link4', 'joint4', '            ')
        + _body_open('Link5', 'joint5', '              ')
        + _body_open('Link6', 'joint6', '                ')
        + eef_xml + '\n'
        + '                </body>\n'
        + '              </body>\n'
        + '            </body>\n'
        + '          </body>\n'
        + '        </body>\n'
        + '      </body>\n'
        + '    </body>\n'
    )

    # --- Dynamic assembly workpieces ---
    wp_lines = []
    for wp_nm, rgba in (('tappe_part', (0.78, 0.80, 0.83, 1.0)), ('screw_part', (0.58, 0.62, 0.68, 1.0))):
        wp = cfg['workpieces'][wp_nm]
        r, h, m = wp['radius'], wp['height'], wp['mass']
        ixx = m * (3 * r * r + h * h) / 12.0
        izz = 0.5 * m * r * r
        wp_lines.append(
            f'    <body name="{wp_nm}" pos="{fmt(wp["start_xyz"])}">\n'
            f'      <freejoint name="{wp_nm}_fj"/>\n'
            f'      <inertial pos="0 0 0" mass="{m:.4f}" diaginertia="{ixx:.6f} {ixx:.6f} {izz:.6f}"/>\n'
            f'      <geom name="{wp_nm}_geom" type="cylinder" size="{r:.5f} {h*0.5:.5f}" '
            f'rgba="{fmt(rgba)}" friction="1.2 0.01 0.001"/>\n'
            f'      <geom name="{wp_nm}_rim" type="cylinder" size="{r*0.60:.5f} {h*0.54:.5f}" '
            f'rgba="0.28 0.31 0.36 1" contype="0" conaffinity="0"/>\n'
            f'    </body>\n'
        )
    # 4 fastened screw visuals (parked beneath tabletop until driven at P60/P62/P64/P66)
    for si, (hx, hy) in enumerate(cfg['fixtures']['tappe_jig']['screw_holes_xy'], start=1):
        wp_lines.append(
            f'    <body name="fastened_screw_{si}" pos="{hx:.5f} {hy:.5f} 0.40000" mocap="true">\n'
            f'      <geom name="screw_vis_{si}" type="cylinder" size="0.0055 0.009" '
            f'rgba="0.16 0.18 0.22 1" contype="0" conaffinity="0"/>\n'
            f'      <geom name="screw_head_{si}" type="cylinder" size="0.0085 0.003" pos="0 0 0.009" '
            f'rgba="0.72 0.74 0.78 1" contype="0" conaffinity="0"/>\n'
            f'    </body>\n'
        )

    # Target marker site for RL visualization
    target_site = '    <site name="rl_target" pos="-0.4363 -0.2287 0.958" size="0.018" rgba="1.0 0.25 0.15 0.75"/>\n'

    # Exclude adjacent robot link pairs from false self-collisions
    chain = ['base_link', 'Link1', 'Link2', 'Link3', 'Link4', 'Link5', 'Link6', 'jaw_left', 'jaw_right']
    excludes = []
    for i in range(len(chain)):
        for j in range(i + 1, min(len(chain), i + 3)):
            excludes.append(f'    <exclude body1="{chain[i]}" body2="{chain[j]}"/>')
    excludes += [
        '    <exclude body1="Link5" body2="jaw_left"/>',
        '    <exclude body1="Link5" body2="jaw_right"/>',
        '    <exclude body1="jaw_left" body2="jaw_right"/>',
    ]

    # Actuators: position servos matching CR5 torque limits
    kp_vals = [1800, 2200, 1600, 450, 450, 350]
    kv_vals = [140, 180, 130, 35, 35, 28]
    efforts = cfg['robot']['joint_effort_nm']
    acts = []
    for idx, jn in enumerate(cfg['robot']['joint_names']):
        j = joints[jn]
        acts.append(
            f'    <position name="act_{jn}" joint="{jn}" kp="{kp_vals[idx]}" kv="{kv_vals[idx]}" '
            f'ctrlrange="{j["lo"]:.5f} {j["hi"]:.5f}" forcerange="-{efforts[idx]:.1f} {efforts[idx]:.1f}"/>'
        )
    acts.append('    <position name="act_grip_l" joint="gripper_left" kp="180" kv="15" ctrlrange="0 0.016" forcerange="-40 40"/>')
    acts.append('    <position name="act_grip_r" joint="gripper_right" kp="180" kv="15" ctrlrange="0 0.016" forcerange="-40 40"/>')

    # Home keyframe (P1 from point.json)
    home_rad = [math.radians(d) for d in cfg['robot']['home_joints_deg']]
    qpos_home = (
        home_rad + [0.0, 0.0]
        + list(cfg['workpieces']['tappe_part']['start_xyz']) + [1, 0, 0, 0]
        + list(cfg['workpieces']['screw_part']['start_xyz']) + [1, 0, 0, 0]
    )
    ctrl_home = home_rad + [0.0, 0.0]

    # Check exact camera pose matching lab front photo & overview
    xml = f'''<mujoco model="nims_cr5_assembly_station">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.005" gravity="0 0 -9.81" integrator="implicitfast" iterations="50"/>
  <size memory="64M"/>

  <visual>
    <global offwidth="1280" offheight="720"/>
    <headlight ambient="0.34 0.35 0.37" diffuse="0.38 0.38 0.37" specular="0.18 0.18 0.18"/>
    <quality shadowsize="4096"/>
    <rgba haze="0.80 0.82 0.85 1"/>
  </visual>

  <asset>
{chr(10).join(asset_lines)}
  </asset>

  <worldbody>
    <light name="lab_key" pos="0.3 -1.4 3.0" dir="-0.10 0.45 -0.89" diffuse="0.62 0.62 0.60" specular="0.22 0.22 0.22" castshadow="true"/>
    <light name="lab_fill_l" pos="-1.4 -0.9 2.4" diffuse="0.28 0.29 0.32" castshadow="false"/>
    <light name="lab_fill_r" pos="1.4 -0.8 2.4" diffuse="0.26 0.27 0.30" castshadow="false"/>

    <camera name="front" pos="-0.15 -2.25 1.15" xyaxes="1 0 0 0 0.08 1" fovy="44"/>
    <camera name="overview" pos="-0.55 -1.95 1.85" xyaxes="0.96 -0.28 0 0.14 0.47 0.87" fovy="48"/>
    <camera name="top_down" pos="-0.15 -0.18 2.35" xyaxes="1 0 0 0 1 0" fovy="46"/>
    <camera name="side_conveyor" pos="1.95 -0.35 1.25" xyaxes="0 1 0 -0.22 0 0.97" fovy="45"/>
    <camera name="eef_closeup" pos="-0.18 -1.05 1.28" xyaxes="1 0 0 0 0.05 1" fovy="38"/>

{chr(10).join(env_lines)}
{target_site}
{robot_xml}
{chr(10).join(wp_lines)}
  </worldbody>

  <contact>
{chr(10).join(excludes)}
  </contact>

  <equality>
    <weld name="weld_tappe_part" body1="Link6" body2="tappe_part" active="false" relpose="0 0 0.176 1 0 0 0" solref="0.008 1" solimp="0.95 0.99 0.001"/>
    <weld name="weld_screw_part" body1="Link6" body2="screw_part" active="false" relpose="0 0 0.175 1 0 0 0" solref="0.008 1" solimp="0.95 0.99 0.001"/>
  </equality>

  <actuator>
{chr(10).join(acts)}
  </actuator>

  <keyframe>
    <key name="home" qpos="{fmt(qpos_home)}" ctrl="{fmt(ctrl_home)}"/>
  </keyframe>
</mujoco>
'''
    return xml


def verify_fk_against_point_json(xml_path: Path, cfg):
    import mujoco
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    pts = {p['name']: p for p in json.loads(POINT_JSON.read_text(encoding='utf-8'))}
    zt = cfg['robot']['base_world_xyz'][2]
    g_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, 'gripper_tcp')
    s_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, 'screwdriver_tcp')

    checks = [
        ('P4', 'gripper', [0.6038, -0.4152, 0.1078 + zt]),
        ('P29', 'gripper', [0.6041, -0.2860, 0.1098 + zt]),
        ('P6', 'gripper', [-0.4373, -0.2228, 0.1040 + zt]),
        ('P31', 'gripper', [-0.2800, -0.2214, 0.0782 + zt]),
        ('P57', 'screwdriver', [-0.6555, 0.0924, 0.0815 + zt]),
        ('P60', 'screwdriver', [-0.4716, -0.2285, 0.0771 + zt]),
        ('P62', 'screwdriver', [-0.4007, -0.2291, 0.0786 + zt]),
        ('P64', 'screwdriver', [-0.4364, -0.1943, 0.0781 + zt]),
        ('P66', 'screwdriver', [-0.4366, -0.2631, 0.0782 + zt]),
    ]
    print('MuJoCo FK self-check vs point.json calibrated stations:')
    max_err_mm = 0.0
    for nm, tool, expected in checks:
        for i, d in enumerate(pts[nm]['joint']):
            data.qpos[i] = math.radians(d)
        mujoco.mj_forward(model, data)
        actual = data.site_xpos[g_id if tool == 'gripper' else s_id]
        err_mm = float(np.linalg.norm(actual - np.array(expected)) * 1000.0)
        max_err_mm = max(max_err_mm, err_mm)
        print(f'  {nm:3s} ({tool:11s}): pos={np.round(actual, 4).tolist()} | err={err_mm:.2f} mm')
    assert max_err_mm < 2.0, f'FK mismatch too large: {max_err_mm:.2f} mm'
    print(f'PASSED FK verification (max_err={max_err_mm:.2f} mm, nq={model.nq}, nv={model.nv}, nu={model.nu})')


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((LAB_DESC / 'config' / 'lab_layout.yaml').read_text(encoding='utf-8'))
    prims = collect_lab_primitives(cfg)
    xml_path = OUT_DIR / 'cr5_assembly_lab.xml'
    xml_path.write_text(build_mjcf_xml(cfg, prims), encoding='utf-8')
    print(f'Wrote {xml_path} ({xml_path.stat().st_size // 1024} KB)')
    verify_fk_against_point_json(xml_path, cfg)


if __name__ == '__main__':
    main()
