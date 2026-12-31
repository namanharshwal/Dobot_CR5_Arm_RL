#!/usr/bin/env python3
# Copyright (c) 2026 Ethical Robotics — NAMAN HARSHWAL. All Rights Reserved.
"""Generate unified RViz2 URDF, Gazebo Fortress URDF/SDF, controllers YAML, and RViz config.

Single source of truth: config/lab_layout.yaml + dobot_rviz/urdf/cr5_robot.urdf.
"""

import json
import math
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
import yaml


PKG_DIR = Path(__file__).resolve().parent.parent
LAYOUT_PATH = PKG_DIR / 'config' / 'lab_layout.yaml'
SRC_URDF = (Path.home() / 'dobot_cr5_ws/src/DOBOT_6Axis_ROS2_V4/dobot_rviz/urdf/cr5_robot.urdf')
TEXTURES_DIR = PKG_DIR / 'meshes' / 'textures'


def fmt(vals) -> str:
    return ' '.join(f'{float(v):.5f}' for v in vals)


def rpy_from_axis(target_vec):
    """Return RPY aligning link +Z axis to unit target_vec."""
    x, y, z = target_vec
    n = math.sqrt(x * x + y * y + z * z)
    x, y, z = x / n, y / n, z / n
    yaw = math.atan2(y, x)
    pitch = math.atan2(math.sqrt(x * x + y * y), z)
    return [0.0, pitch, yaw]


def _write_textured_quad_dae(dae_path: Path, width: float, height: float, tex_rel_path: str, normal_axis: str = '-y'):
    """Write a minimal single-sided COLLADA quad facing -Y (front of cabinet/wall) for crisp RViz2 textures."""
    hw, hh = width * 0.5, height * 0.5
    if normal_axis == '-y':
        # Facing -Y (viewer standing in front of bench looking +Y); U left->right (+X), V bottom->top (+Z)
        pos = f'{-hw:.5f} 0 {-hh:.5f}  {hw:.5f} 0 {-hh:.5f}  {hw:.5f} 0 {hh:.5f}  {-hw:.5f} 0 {hh:.5f}'
        nrm = '0 -1 0'
    else:
        pos = f'{-hw:.5f} {-hh:.5f} 0  {hw:.5f} {-hh:.5f} 0  {hw:.5f} {hh:.5f} 0  {-hw:.5f} {hh:.5f} 0'
        nrm = '0 0 1'
    dae_xml = f'''<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset><up_axis>Z_UP</up_axis></asset>
  <library_images>
    <image id="tex_img"><init_from>{tex_rel_path}</init_from></image>
  </library_images>
  <library_effects>
    <effect id="tex_eff">
      <profile_COMMON>
        <newparam sid="surf"><surface type="2D"><init_from>tex_img</init_from></surface></newparam>
        <newparam sid="samp"><sampler2D><source>surf</source><wrap_s>CLAMP</wrap_s><wrap_t>CLAMP</wrap_t></sampler2D></newparam>
        <technique sid="common">
          <lambert>
            <emission><color>0.15 0.15 0.15 1</color></emission>
            <diffuse><texture texture="samp" texcoord="UVMap"/></diffuse>
          </lambert>
        </technique>
      </profile_COMMON>
    </effect>
  </library_effects>
  <library_materials>
    <material id="tex_mat"><instance_effect url="#tex_eff"/></material>
  </library_materials>
  <library_geometries>
    <geometry id="quad_geom">
      <mesh>
        <source id="pos"><float_array id="pos_arr" count="12">{pos}</float_array>
          <technique_common><accessor source="#pos_arr" count="4" stride="3"><param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common></source>
        <source id="nrm"><float_array id="nrm_arr" count="3">{nrm}</float_array>
          <technique_common><accessor source="#nrm_arr" count="1" stride="3"><param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common></source>
        <source id="uv"><float_array id="uv_arr" count="8">0 0  1 0  1 1  0 1</float_array>
          <technique_common><accessor source="#uv_arr" count="4" stride="2"><param name="S" type="float"/><param name="T" type="float"/></accessor></technique_common></source>
        <vertices id="verts"><input semantic="POSITION" source="#pos"/></vertices>
        <triangles material="tex_mat" count="2">
          <input semantic="VERTEX" source="#verts" offset="0"/>
          <input semantic="NORMAL" source="#nrm" offset="1"/>
          <input semantic="TEXCOORD" source="#uv" offset="2" set="0"/>
          <p>0 0 0  1 0 1  2 0 2  0 0 0  2 0 2  3 0 3</p>
        </triangles>
      </mesh>
    </geometry>
  </library_geometries>
  <library_visual_scenes>
    <visual_scene id="Scene">
      <node id="Quad"><instance_geometry url="#quad_geom"><bind_material><technique_common><instance_material symbol="tex_mat" target="#tex_mat"><bind_vertex_input semantic="UVMap" input_semantic="TEXCOORD" input_set="0"/></instance_material></technique_common></bind_material></instance_geometry></node>
    </visual_scene>
  </library_visual_scenes>
  <scene><instance_visual_scene url="#Scene"/></scene>
</COLLADA>
'''
    dae_path.parent.mkdir(parents=True, exist_ok=True)
    dae_path.write_text(dae_xml, encoding='utf-8')


def make_box_elements(parent_name, name, size, xyz, rgba, rpy=(0, 0, 0), collide=True):
    """Return URDF fixed link+joint XML for a box."""
    sx, sy, sz = size
    r, g, b, a = rgba
    col = ''
    if collide:
        col = (
            f'    <collision><origin xyz="0 0 0" rpy="0 0 0"/>'
            f'<geometry><box size="{fmt(size)}"/></geometry></collision>\n'
        )
    return (
        f'  <link name="{name}">\n'
        f'    <visual><origin xyz="0 0 0" rpy="0 0 0"/>'
        f'<geometry><box size="{fmt(size)}"/></geometry>'
        f'<material name="{name}_mat"><color rgba="{fmt(rgba)}"/></material></visual>\n'
        f'{col}'
        f'  </link>\n'
        f'  <joint name="{name}_joint" type="fixed">'
        f'<parent link="{parent_name}"/><child link="{name}"/>'
        f'<origin xyz="{fmt(xyz)}" rpy="{fmt(rpy)}"/></joint>\n'
    )


def make_cyl_elements(parent_name, name, radius, length, xyz, rgba, rpy=(0, 0, 0), collide=True):
    col = ''
    if collide:
        col = (
            f'    <collision><origin xyz="0 0 0" rpy="0 0 0"/>'
            f'<geometry><cylinder radius="{radius:.5f}" length="{length:.5f}"/></geometry></collision>\n'
        )
    return (
        f'  <link name="{name}">\n'
        f'    <visual><origin xyz="0 0 0" rpy="0 0 0"/>'
        f'<geometry><cylinder radius="{radius:.5f}" length="{length:.5f}"/></geometry>'
        f'<material name="{name}_mat"><color rgba="{fmt(rgba)}"/></material></visual>\n'
        f'{col}'
        f'  </link>\n'
        f'  <joint name="{name}_joint" type="fixed">'
        f'<parent link="{parent_name}"/><child link="{name}"/>'
        f'<origin xyz="{fmt(xyz)}" rpy="{fmt(rpy)}"/></joint>\n'
    )


def collect_lab_primitives(cfg):
    """Build a list of primitive dicts (kind, name, size/radius/length, xyz, rpy, rgba, collide, texture)."""
    prims = []
    cab = cfg['cabinet']
    fx = cfg['fixtures']
    cv = cfg['conveyor']
    rm = cfg['room']

    x0, x1 = cab['x_min'], cab['x_max']
    y0, y1 = cab['y_min'], cab['y_max']
    xc, yc = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    cw, cd = x1 - x0, y1 - y0
    fh = cab['foot_height']
    tt = cab['top_thickness']
    zt = cab['z_top']
    p = cab['profile_size']

    # --- Colors ---
    C_ALU = (0.76, 0.78, 0.80, 1.0)
    C_BLK = (0.11, 0.11, 0.12, 1.0)
    C_TOP = (0.13, 0.13, 0.14, 1.0)
    C_GLASS = (0.72, 0.82, 0.88, 0.28)
    C_WHT = (0.91, 0.92, 0.93, 1.0)
    C_ALU_M = (0.72, 0.74, 0.77, 1.0)
    C_FEEDER = (0.64, 0.72, 0.82, 1.0)
    C_YEL = (0.90, 0.74, 0.10, 1.0)
    C_RED = (0.86, 0.16, 0.14, 1.0)
    C_RED_GLOW = (0.98, 0.22, 0.18, 1.0)
    C_AMB = (0.94, 0.62, 0.10, 1.0)
    C_GRN = (0.16, 0.66, 0.28, 1.0)
    C_BLUE = (0.18, 0.42, 0.78, 1.0)
    C_FLOOR = (0.87, 0.86, 0.84, 1.0)
    C_WALL = (0.85, 0.86, 0.88, 1.0)
    C_BANNER = (0.92, 0.93, 0.94, 1.0)

    # --- Room floor, back wall, hazard tape, AMR dock ---
    prims.append(dict(kind='box', name='lab_floor', size=[rm['floor_size'][0], rm['floor_size'][1], 0.04],
                      xyz=[0.0, 0.0, -0.02], rpy=[0, 0, 0], rgba=C_FLOOR, collide=True,
                      texture='lab_floor_tile.png', tex_repeat=[10, 10]))
    prims.append(dict(kind='box', name='lab_back_wall', size=[4.8, 0.04, rm['back_wall_height']],
                      xyz=[-0.10, rm['back_wall_y'], rm['back_wall_height'] * 0.5], rpy=[0, 0, 0],
                      rgba=C_WALL, collide=False, texture='cr5_poster_wall.png', tex_repeat=[1, 1]))
    ht = rm['hazard_tape_front']
    prims.append(dict(kind='box', name='hazard_tape', size=[ht['size_xy'][0], ht['size_xy'][1], 0.002],
                      xyz=[ht['start_xy'][0], ht['start_xy'][1], 0.001], rpy=[0, 0, 0],
                      rgba=C_YEL, collide=False, texture='hazard_tape.png', tex_repeat=[3, 1]))

    # AMR dock bracket on floor
    ad = rm['amr_dock']
    adx, ady = ad['center_xy']
    prims.append(dict(kind='box', name='amr_dock_base', size=[ad['width_x'], ad['depth_y'], 0.024],
                      xyz=[adx, ady, 0.012], rpy=[0, 0, 0], rgba=C_BLK, collide=True))
    for side, dx in (('l', -ad['width_x'] * 0.36), ('r', ad['width_x'] * 0.36)):
        prims.append(dict(kind='box', name=f'amr_dock_leg_{side}', size=[0.04, ad['depth_y'] * 0.85, 0.24],
                          xyz=[adx + dx, ady, 0.14], rpy=[0, 0, 0], rgba=C_BLK, collide=True))
    prims.append(dict(kind='box', name='amr_dock_bar', size=[ad['width_x'] * 1.45, 0.09, 0.075],
                      xyz=[adx, ady, 0.26], rpy=[0, 0, 0], rgba=C_BLK, collide=True))

    # --- Main Cabinet: leveling feet, aluminum frame, black panels, acrylic door, controller ---
    body_h = zt - fh - tt
    body_zc = fh + body_h * 0.5
    for i, (fx_p, fy_p) in enumerate([(x0 + 0.025, y0 + 0.025), (x1 - 0.025, y0 + 0.025),
                                      (x0 + 0.025, y1 - 0.025), (x1 - 0.025, y1 - 0.025)]):
        prims.append(dict(kind='cyl', name=f'cab_foot_{i}', radius=0.026, length=0.014,
                          xyz=[fx_p, fy_p, 0.007], rpy=[0, 0, 0], rgba=C_ALU, collide=True))
        prims.append(dict(kind='cyl', name=f'cab_stem_{i}', radius=0.008, length=fh,
                          xyz=[fx_p, fy_p, fh * 0.5], rpy=[0, 0, 0], rgba=C_ALU, collide=True))
        prims.append(dict(kind='box', name=f'cab_post_{i}', size=[p, p, body_h],
                          xyz=[fx_p + (0.012 if fx_p == x0 + 0.025 else -0.012) * -0.5,
                               fy_p + (0.012 if fy_p == y0 + 0.025 else -0.012) * -0.5, body_zc],
                          rpy=[0, 0, 0], rgba=C_ALU, collide=True))
    # Horizontal top/bottom aluminum rails
    for name_z, rz in (('bot', fh + p * 0.5), ('top', zt - tt - p * 0.5)):
        prims.append(dict(kind='box', name=f'cab_rail_front_{name_z}', size=[cw, p, p],
                          xyz=[xc, y0 + p * 0.5, rz], rpy=[0, 0, 0], rgba=C_ALU, collide=True))
        prims.append(dict(kind='box', name=f'cab_rail_back_{name_z}', size=[cw, p, p],
                          xyz=[xc, y1 - p * 0.5, rz], rpy=[0, 0, 0], rgba=C_ALU, collide=True))
        prims.append(dict(kind='box', name=f'cab_rail_left_{name_z}', size=[p, cd, p],
                          xyz=[x0 + p * 0.5, yc, rz], rpy=[0, 0, 0], rgba=C_ALU, collide=True))
        prims.append(dict(kind='box', name=f'cab_rail_right_{name_z}', size=[p, cd, p],
                          xyz=[x1 - p * 0.5, yc, rz], rpy=[0, 0, 0], rgba=C_ALU, collide=True))

    # Steel tabletop top plate (Z top = 0.880 m)
    prims.append(dict(kind='box', name='cab_tabletop', size=[cw, cd, tt],
                      xyz=[xc, yc, zt - tt * 0.5], rpy=[0, 0, 0], rgba=C_TOP, collide=True,
                      texture='table_black.png', tex_repeat=[2, 2]))
    # Black steel side, rear, and bottom enclosure panels
    prims.append(dict(kind='box', name='cab_bottom_panel', size=[cw - 0.04, cd - 0.04, 0.02],
                      xyz=[xc, yc, fh + 0.02], rpy=[0, 0, 0], rgba=C_BLK, collide=True))
    prims.append(dict(kind='box', name='cab_back_panel', size=[cw - 0.04, 0.016, body_h],
                      xyz=[xc, y1 - 0.015, body_zc], rpy=[0, 0, 0], rgba=C_BLK, collide=True))
    prims.append(dict(kind='box', name='cab_left_panel', size=[0.016, cd - 0.04, body_h],
                      xyz=[x0 + 0.015, yc, body_zc], rpy=[0, 0, 0], rgba=C_BLK, collide=True))
    prims.append(dict(kind='box', name='cab_right_panel', size=[0.016, cd - 0.04, body_h],
                      xyz=[x1 - 0.015, yc, body_zc], rpy=[0, 0, 0], rgba=C_BLK, collide=True))

    # Front black border strips around transparent acrylic door + handles
    prims.append(dict(kind='box', name='cab_front_top', size=[cw - 0.08, 0.018, 0.14],
                      xyz=[xc, y0 + 0.016, zt - tt - 0.08], rpy=[0, 0, 0], rgba=C_BLK, collide=True))
    prims.append(dict(kind='box', name='cab_front_bot', size=[cw - 0.08, 0.018, 0.12],
                      xyz=[xc, y0 + 0.016, fh + 0.08], rpy=[0, 0, 0], rgba=C_BLK, collide=True))
    prims.append(dict(kind='box', name='cab_front_l', size=[0.13, 0.018, body_h - 0.24],
                      xyz=[x0 + 0.105, y0 + 0.016, body_zc], rpy=[0, 0, 0], rgba=C_BLK, collide=True))
    prims.append(dict(kind='box', name='cab_front_r', size=[0.13, 0.018, body_h - 0.24],
                      xyz=[x1 - 0.105, y0 + 0.016, body_zc], rpy=[0, 0, 0], rgba=C_BLK, collide=True))
    prims.append(dict(kind='box', name='cab_front_window', size=[cw - 0.34, 0.008, body_h - 0.26],
                      xyz=[xc, y0 + 0.018, body_zc], rpy=[0, 0, 0], rgba=C_GLASS, collide=False))
    for side, hx in (('l', x0 + 0.08), ('r', x1 - 0.08)):
        prims.append(dict(kind='box', name=f'cab_handle_{side}', size=[0.018, 0.032, 0.11],
                          xyz=[hx, y0 - 0.006, body_zc - 0.04], rpy=[0, 0, 0], rgba=(0.06, 0.06, 0.07, 1.0), collide=False))

    # Front NIMS Assembly Station sign banner
    prims.append(dict(kind='box', name='cab_banner', size=[0.74, 0.006, 0.245],
                      xyz=[xc, y0 - 0.002, zt - tt - 0.145], rpy=[0, 0, 0],
                      rgba=C_BANNER, collide=False, texture='assembly_station_banner.png', tex_repeat=[1, 1]))

    # White CR5 controller box inside cabinet + blue power LED
    cb = cab['controller_box']
    prims.append(dict(kind='box', name='cr5_controller_box', size=cb['size'],
                      xyz=cb['center_xyz'], rpy=[0, 0, 0], rgba=C_WHT, collide=False))
    prims.append(dict(kind='cyl', name='cr5_controller_led', radius=0.008, length=0.006,
                      xyz=[cb['center_xyz'][0] - 0.08, cb['center_xyz'][1] - cb['size'][1] * 0.5 - 0.003,
                           cb['center_xyz'][2] + 0.13],
                      rpy=[math.pi / 2, 0, 0], rgba=(0.15, 0.50, 1.0, 1.0), collide=False))

    # Exterior pneumatic FRL regulator on right lower side
    frl = cab['frl_regulator']
    prims.append(dict(kind='box', name='pneumatic_frl_block', size=[0.055, 0.14, 0.045],
                      xyz=[frl['center_xyz'][0], frl['center_xyz'][1], frl['center_xyz'][2] + 0.05],
                      rpy=[0, 0, 0], rgba=C_BLK, collide=False))
    prims.append(dict(kind='cyl', name='pneumatic_bowl_1', radius=0.022, length=0.095,
                      xyz=[frl['center_xyz'][0], frl['center_xyz'][1] - 0.045, frl['center_xyz'][2] - 0.01],
                      rpy=[0, 0, 0], rgba=(0.25, 0.30, 0.34, 0.85), collide=False))
    prims.append(dict(kind='cyl', name='pneumatic_bowl_2', radius=0.022, length=0.095,
                      xyz=[frl['center_xyz'][0], frl['center_xyz'][1] + 0.045, frl['center_xyz'][2] - 0.01],
                      rpy=[0, 0, 0], rgba=(0.25, 0.30, 0.34, 0.85), collide=False))
    prims.append(dict(kind='cyl', name='pneumatic_gauge', radius=0.022, length=0.020,
                      xyz=[frl['center_xyz'][0] + 0.030, frl['center_xyz'][1], frl['center_xyz'][2] + 0.045],
                      rpy=[0, math.pi / 2, 0], rgba=C_WHT, collide=False))

    # --- Tabletop fixtures (exact point.json XY on Z = 0.880 m) ---
    for jname in ('tappe_jig', 'screw_jig'):
        jg = fx[jname]
        jx, jy = jg['center_xy']
        jh = jg['height']
        jr = jg['radius']
        prims.append(dict(kind='cyl', name=jname, radius=jr, length=jh,
                          xyz=[jx, jy, zt + jh * 0.5], rpy=[0, 0, 0], rgba=C_ALU_M, collide=True))
        prims.append(dict(kind='cyl', name=f'{jname}_boss', radius=jr * 0.52, length=0.008,
                          xyz=[jx, jy, zt + jh + 0.004], rpy=[0, 0, 0], rgba=(0.82, 0.84, 0.86, 1.0), collide=False))
        # Four locating dowel pins
        for pi, ang in enumerate((0.0, math.pi / 2, math.pi, 3 * math.pi / 2)):
            px = jx + (jr * 0.72) * math.cos(ang)
            py = jy + (jr * 0.72) * math.sin(ang)
            prims.append(dict(kind='cyl', name=f'{jname}_pin_{pi}', radius=0.0035, length=0.014,
                              xyz=[px, py, zt + jh + 0.007], rpy=[0, 0, 0], rgba=(0.55, 0.57, 0.60, 1.0), collide=False))

    # Automatic screw feeder (rear-left, chute tip at P57)
    sf = fx['screw_feeder']
    sfx, sfy = sf['base_center_xy']
    sfb = sf['base_size']
    sfh = sf['body_size']
    prims.append(dict(kind='box', name='screw_feeder_base', size=sfb,
                      xyz=[sfx, sfy, zt + sfb[2] * 0.5], rpy=[0, 0, 0], rgba=C_WHT, collide=True))
    prims.append(dict(kind='box', name='screw_feeder_body', size=sfh,
                      xyz=[sfx, sfy + 0.01, zt + sfb[2] + sfh[2] * 0.5], rpy=[0, 0, 0], rgba=C_FEEDER, collide=True))
    prims.append(dict(kind='box', name='screw_feeder_lid', size=[sfh[0] * 0.90, sfh[1] * 0.62, 0.012],
                      xyz=[sfx, sfy + 0.025, zt + sfb[2] + sfh[2] + 0.006], rpy=[0, 0, 0],
                      rgba=(0.15, 0.16, 0.18, 0.65), collide=False))
    ptip = sf['pick_tip_rel']
    prims.append(dict(kind='box', name='screw_feeder_chute', size=[0.045, 0.055, 0.060],
                      xyz=[ptip[0], ptip[1], zt + 0.044], rpy=[0, 0, 0], rgba=(0.76, 0.78, 0.80, 1.0), collide=True))

    # White optical sensor/counter box with red "0" display
    sb = fx['sensor_box']
    sbx, sby = sb['center_xy']
    sbb, sbd = sb['base_size'], sb['body_size']
    prims.append(dict(kind='box', name='sensor_box_base', size=sbb,
                      xyz=[sbx, sby, zt + sbb[2] * 0.5], rpy=[0, 0, 0], rgba=C_WHT, collide=True))
    prims.append(dict(kind='box', name='sensor_box_body', size=sbd,
                      xyz=[sbx, sby, zt + sbb[2] + sbd[2] * 0.5], rpy=[0, 0, 0], rgba=C_WHT, collide=True))
    prims.append(dict(kind='box', name='sensor_box_face', size=[sbd[0] * 0.92, 0.004, sbd[2] * 0.78],
                      xyz=[sbx, sby - sbd[1] * 0.5 - 0.002, zt + sbb[2] + sbd[2] * 0.5], rpy=[0, 0, 0],
                      rgba=(0.18, 0.28, 0.58, 1.0), collide=False, texture='sensor_display.png', tex_repeat=[1, 1]))
    prims.append(dict(kind='cyl', name='sensor_box_led', radius=0.006, length=0.006,
                      xyz=[sbx - sbd[0] * 0.35, sby - sbd[1] * 0.5 - 0.004, zt + sbb[2] + 0.015],
                      rpy=[math.pi / 2, 0, 0], rgba=C_RED_GLOW, collide=False))

    # Signal tower / stack light (front-left)
    sl = fx['stack_light']
    slx, sly = sl['center_xy']
    prims.append(dict(kind='cyl', name='stack_base', radius=sl['base_radius'], length=sl['base_height'],
                      xyz=[slx, sly, zt + sl['base_height'] * 0.5], rpy=[0, 0, 0], rgba=C_WHT, collide=True))
    z_cur = zt + sl['base_height']
    prims.append(dict(kind='cyl', name='stack_pole', radius=sl['pole_radius'], length=sl['pole_height'],
                      xyz=[slx, sly, z_cur + sl['pole_height'] * 0.5], rpy=[0, 0, 0], rgba=C_ALU, collide=True))
    z_cur += sl['pole_height']
    for tname, col in (('green', C_GRN), ('amber', C_AMB), ('red', C_RED_GLOW)):
        prims.append(dict(kind='cyl', name=f'stack_{tname}', radius=sl['tier_radius'], length=sl['tier_height'],
                          xyz=[slx, sly, z_cur + sl['tier_height'] * 0.5], rpy=[0, 0, 0], rgba=col, collide=True))
        z_cur += sl['tier_height']
    prims.append(dict(kind='cyl', name='stack_cap', radius=sl['tier_radius'] + 0.002, length=0.014,
                      xyz=[slx, sly, z_cur + 0.007], rpy=[0, 0, 0], rgba=C_WHT, collide=True))

    # Emergency stop box (front-right)
    es = fx['estop_box']
    esx, esy = es['center_xy']
    esb = es['box_size']
    prims.append(dict(kind='box', name='estop_base', size=esb,
                      xyz=[esx, esy, zt + esb[2] * 0.5], rpy=[0, 0, 0], rgba=C_YEL, collide=True))
    prims.append(dict(kind='cyl', name='estop_button', radius=es['button_radius'], length=es['button_height'],
                      xyz=[esx, esy, zt + esb[2] + es['button_height'] * 0.5], rpy=[0, 0, 0], rgba=C_RED, collide=True))

    # --- Right-side aluminum-extrusion conveyor / pallet stand ---
    cx0, cx1 = cv['x_min'], cv['x_max']
    cy0, cy1 = cv['y_min'], cv['y_max']
    cxc, cyc = 0.5 * (cx0 + cx1), 0.5 * (cy0 + cy1)
    cvw, cvd = cx1 - cx0, cy1 - cy0
    cfh = cv['foot_height']
    cp = cv['profile_size']
    cft = cv['frame_top_z']
    leg_h = cft - cfh
    leg_zc = cfh + leg_h * 0.5

    for i, (lx, ly) in enumerate([(cx0 + cp * 0.5, cy0 + cp * 0.5), (cx1 - cp * 0.5, cy0 + cp * 0.5),
                                  (cx0 + cp * 0.5, cy1 - cp * 0.5), (cx1 - cp * 0.5, cy1 - cp * 0.5)]):
        prims.append(dict(kind='cyl', name=f'conv_foot_{i}', radius=0.024, length=0.014,
                          xyz=[lx, ly, 0.007], rpy=[0, 0, 0], rgba=C_ALU, collide=True))
        prims.append(dict(kind='cyl', name=f'conv_stem_{i}', radius=0.008, length=cfh,
                          xyz=[lx, ly, cfh * 0.5], rpy=[0, 0, 0], rgba=C_ALU, collide=True))
        prims.append(dict(kind='box', name=f'conv_leg_{i}', size=[cp, cp, leg_h],
                          xyz=[lx, ly, leg_zc], rpy=[0, 0, 0], rgba=C_ALU, collide=True))
    for nm, rz in (('bot', cfh + cp * 0.5), ('top', cft - cp * 0.5)):
        prims.append(dict(kind='box', name=f'conv_rx_f_{nm}', size=[cvw, cp, cp],
                          xyz=[cxc, cy0 + cp * 0.5, rz], rpy=[0, 0, 0], rgba=C_ALU, collide=True))
        prims.append(dict(kind='box', name=f'conv_rx_b_{nm}', size=[cvw, cp, cp],
                          xyz=[cxc, cy1 - cp * 0.5, rz], rpy=[0, 0, 0], rgba=C_ALU, collide=True))
        prims.append(dict(kind='box', name=f'conv_ry_l_{nm}', size=[cp, cvd, cp],
                          xyz=[cx0 + cp * 0.5, cyc, rz], rpy=[0, 0, 0], rgba=C_ALU, collide=True))
        prims.append(dict(kind='box', name=f'conv_ry_r_{nm}', size=[cp, cvd, cp],
                          xyz=[cx1 - cp * 0.5, cyc, rz], rpy=[0, 0, 0], rgba=C_ALU, collide=True))

    # Black conveyor bed + side rails
    bed_h = cv['bed_top_z'] - cft
    prims.append(dict(kind='box', name='conv_bed', size=[cvw + 0.01, cvd + 0.03, bed_h],
                      xyz=[cxc, cyc, cft + bed_h * 0.5], rpy=[0, 0, 0], rgba=C_BLK, collide=True))
    for side, rx in (('l', cx0 + 0.008), ('r', cx1 - 0.008)):
        prims.append(dict(kind='box', name=f'conv_guide_{side}', size=[0.018, cvd + 0.04, 0.055],
                          xyz=[rx, cyc, cft + 0.035], rpy=[0, 0, 0], rgba=(0.08, 0.08, 0.09, 1.0), collide=True))

    # Carrier pallet plate holding the 2 machined aluminum disks (PART_1, PART_2)
    py_mid = 0.5 * (cv['part_1_xy'][1] + cv['part_2_xy'][1])
    pal_h = cv['pallet_top_z'] - cv['bed_top_z']
    prims.append(dict(kind='box', name='conv_pallet', size=[cvw - 0.055, 0.30, pal_h],
                      xyz=[cxc, py_mid, cv['bed_top_z'] + pal_h * 0.5], rpy=[0, 0, 0],
                      rgba=(0.16, 0.17, 0.19, 1.0), collide=True))
    for idx, pkey in ((1, 'part_1_xy'), (2, 'part_2_xy')):
        px, py = cv[pkey]
        prims.append(dict(kind='cyl', name=f'pallet_disk_{idx}', radius=cv['disk_radius'], length=cv['disk_height'],
                          xyz=[px, py, cv['pallet_top_z'] + cv['disk_height'] * 0.5], rpy=[0, 0, 0],
                          rgba=C_ALU_M, collide=True))
    # Conveyor rollers at ends
    for nm, ry in (('front', cy0 - 0.01), ('back', cy1 + 0.01)):
        prims.append(dict(kind='cyl', name=f'conv_roller_{nm}', radius=0.020, length=cvw - 0.03,
                          xyz=[cxc, ry, cft + 0.022], rpy=[0, math.pi / 2, 0], rgba=C_ALU_M, collide=False))

    # Pushbutton control box mounted on conveyor left-front rail
    bb = cv['button_box']
    prims.append(dict(kind='box', name='conv_btn_box', size=bb['size'],
                      xyz=bb['center_xyz'], rpy=[0, 0, 0], rgba=C_WHT, collide=False))
    for bi, (dy, bcol) in enumerate([(-0.070, C_RED), (-0.025, C_GRN), (0.020, C_AMB), (0.065, C_BLK)]):
        prims.append(dict(kind='cyl', name=f'conv_btn_{bi}', radius=0.011, length=0.014,
                          xyz=[bb['center_xyz'][0] - bb['size'][0] * 0.5 - 0.006,
                               bb['center_xyz'][1] + dy, bb['center_xyz'][2]],
                          rpy=[0, math.pi / 2, 0], rgba=bcol, collide=False))

    # Inductive/photoelectric sensor beside conveyor
    sp = cv['sensor_post']
    prims.append(dict(kind='cyl', name='conv_sensor', radius=sp['radius'], length=sp['length'],
                      xyz=sp['center_xyz'], rpy=[0, 0, 0], rgba=(0.55, 0.58, 0.62, 1.0), collide=False))

    return prims


def build_dual_eef_urdf(cfg):
    """Build dual end-effector (vertical pneumatic gripper + horizontal electric screwdriver) on Link6."""
    grip = cfg['tool']['gripper_tcp_in_link6']
    sd_tip = cfg['tool']['screwdriver_tcp_in_link6']
    sd_axis = cfg['tool']['screwdriver_axis_in_link6']
    ax_rpy = rpy_from_axis(sd_axis)
    ax_n = math.sqrt(sum(v * v for v in sd_axis))
    ux, uy, uz = [v / ax_n for v in sd_axis]

    C_BLK = (0.10, 0.11, 0.12, 1.0)
    C_SIL = (0.80, 0.82, 0.85, 1.0)
    C_BLU = (0.34, 0.48, 0.72, 1.0)
    C_RED = (0.82, 0.16, 0.16, 1.0)
    C_STL = (0.22, 0.23, 0.25, 1.0)

    xml = '\n  <!-- Dual End-Effector calibrated from IMG_20261204_165500.jpg + Assembly/point.json -->\n'
    # Mounting flange collar & L-bracket
    xml += make_cyl_elements('Link6', 'eef_flange', 0.036, 0.012, [0, 0, 0.006], C_SIL)
    xml += make_box_elements('Link6', 'eef_bracket_top', [0.068, 0.068, 0.012], [0, 0, 0.018], C_BLK)
    xml += make_box_elements('Link6', 'eef_bracket_side', [0.056, 0.012, 0.060],
                             [0.016 * ux, 0.016 * uy, 0.044], C_BLK, rpy=[0, 0, math.atan2(uy, ux)])
    # Horizontal blue electric screwdriver (body centered behind flange, chuck+red collar+bit extending to sd_tip)
    sd_z = sd_tip[2]
    body_c = [-0.055 * ux, -0.055 * uy, sd_z]
    xml += make_cyl_elements('Link6', 'sd_body', 0.020, 0.165, body_c, C_BLU, rpy=ax_rpy)
    collar_c = [0.048 * ux, 0.048 * uy, sd_z]
    xml += make_cyl_elements('Link6', 'sd_chuck', 0.013, 0.042, collar_c, C_SIL, rpy=ax_rpy)
    red_c = [0.132 * ux, 0.132 * uy, sd_z]
    xml += make_cyl_elements('Link6', 'sd_red_collar', 0.009, 0.026, red_c, C_RED, rpy=ax_rpy)
    bit_c = [0.125 * ux, 0.125 * uy, sd_z]
    xml += make_cyl_elements('Link6', 'sd_bit', 0.0040, 0.145, bit_c, C_STL, rpy=ax_rpy, collide=False)
    xml += make_cyl_elements('Link6', 'gripper_neck', 0.018, 0.024, [0, 0, 0.068], C_BLK)

    # Exact screwdriver TCP link
    xml += (
        f'  <link name="screwdriver_tcp"/>\n'
        f'  <joint name="screwdriver_tcp_joint" type="fixed">'
        f'<parent link="Link6"/><child link="screwdriver_tcp"/>'
        f'<origin xyz="{fmt(sd_tip)}" rpy="{fmt(ax_rpy)}"/></joint>\n'
    )

    # Downward pneumatic 2-finger parallel gripper centered under Link6
    xml += make_cyl_elements('Link6', 'gripper_body', 0.026, 0.056, [0, 0, 0.104], C_SIL)
    xml += make_box_elements('Link6', 'gripper_rail', [0.058, 0.026, 0.016], [0, 0, 0.138], C_BLK)
    xml += make_box_elements('Link6', 'gripper_jaw_l', [0.012, 0.018, 0.026], [-0.022, 0, 0.153], C_SIL)
    xml += make_box_elements('Link6', 'gripper_jaw_r', [0.012, 0.018, 0.026], [0.022, 0, 0.153], C_SIL)
    xml += (
        f'  <link name="gripper_tcp"/>\n'
        f'  <joint name="gripper_tcp_joint" type="fixed">'
        f'<parent link="Link6"/><child link="gripper_tcp"/>'
        f'<origin xyz="{fmt(grip)}" rpy="0 0 0"/></joint>\n'
    )
    return xml


def generate_urdf(cfg, prims, for_gazebo: bool) -> str:
    """Build complete CR5 + dual EEF + lab environment URDF (RViz2 or Gazebo Fortress)."""
    tree = ET.parse(SRC_URDF)
    root = tree.getroot()
    efforts = cfg['robot']['joint_effort_nm']
    vels = cfg['robot']['joint_velocity_rad_s']
    home_rad = [math.radians(d) for d in cfg['robot']['home_joints_deg']]

    # Load authentic color-zoned CR5 sub-meshes generated by paint_cr5_meshes.py
    colored_dir = PKG_DIR / 'meshes' / 'cr5_colored'
    colored_manifest = json.loads((colored_dir / 'manifest.json').read_text(encoding='utf-8'))
    mesh_prefix = (
        f'file://{colored_dir}'
        if for_gazebo
        else 'package://cr5_lab_description/meshes/cr5_colored'
    )
    col_prefix = (
        f'file://{PKG_DIR}/meshes/cr5'
        if for_gazebo
        else 'package://cr5_lab_description/meshes/cr5'
    )

    extra_color_links = []
    for link in root.findall('link'):
        lname = link.attrib['name']
        if lname in colored_manifest:
            # Remove single monochrome <visual> and replace with multi-zone colored <visual>s
            for old_vis in list(link.findall('visual')):
                link.remove(old_vis)
            for part in colored_manifest[lname]:
                rgba = part['rgba']
                if for_gazebo:
                    vis = ET.SubElement(link, 'visual', name=f'{lname}_{part["zone"]}')
                    ET.SubElement(vis, 'origin', xyz='0 0 0', rpy='0 0 0')
                    geom = ET.SubElement(vis, 'geometry')
                    ET.SubElement(geom, 'mesh', filename=f'{mesh_prefix}/{part["file"]}')
                    mat = ET.SubElement(vis, 'material', name=f'{lname}_{part["zone"]}_mat')
                    # libsdformat multiplies URDF <color> RGB by ~1.25x when synthesizing SDF ambient/diffuse
                    rgba_gz = [min(1.0, c * 0.80) for c in rgba[:3]] + [rgba[3]]
                    ET.SubElement(mat, 'color', rgba=fmt(rgba_gz))
                else:
                    # RViz2 RobotModel applies only the first <visual> material per link;
                    # place each color zone on its own fixed child link so all factory colors render crisply.
                    vlink = f'{lname}_{part["zone"]}_vis'
                    extra_color_links.append(
                        f'  <link name="{vlink}"><visual>'
                        f'<origin xyz="0 0 0" rpy="0 0 0"/>'
                        f'<geometry><mesh filename="{mesh_prefix}/{part["file"]}"/></geometry>'
                        f'<material name="{vlink}_mat"><color rgba="{fmt(rgba)}"/></material>'
                        f'</visual></link>\n'
                        f'  <joint name="{vlink}_joint" type="fixed">'
                        f'<parent link="{lname}"/><child link="{vlink}"/>'
                        f'<origin xyz="0 0 0" rpy="0 0 0"/></joint>\n'
                    )
        for col in link.findall('collision'):
            for mesh in col.findall('.//mesh'):
                fn = mesh.attrib['filename'].split('/')[-1]
                mesh.attrib['filename'] = f'{col_prefix}/{fn}'

    for idx, jn in enumerate(cfg['robot']['joint_names']):
        j = root.find(f"./joint[@name='{jn}']")
        if j is not None:
            lim = j.find('limit')
            if lim is not None:
                lim.attrib['effort'] = f'{efforts[idx]:.2f}'
                lim.attrib['velocity'] = f'{vels[idx]:.4f}'
            dyn = j.find('dynamics')
            if dyn is None:
                dyn = ET.SubElement(j, 'dynamics')
            dyn.attrib['damping'] = '0.8'
            dyn.attrib['friction'] = '0.1'

    # Strip old dummy_link/dummy_joint and re-anchor to world -> base_link at Z=0.88m
    for tag, nm in (('link', 'dummy_link'), ('joint', 'dummy_joint')):
        el = root.find(f"./{tag}[@name='{nm}']")
        if el is not None:
            root.remove(el)

    base_xml = ET.tostring(root, encoding='unicode')
    # Inject world + lab environment + dual EEF + optional ign_ros2_control before </robot>
    extra = (
        '\n  <link name="world"/>\n'
        f'  <joint name="world_to_cr5_base" type="fixed">'
        f'<parent link="world"/><child link="base_link"/>'
        f'<origin xyz="{fmt(cfg["robot"]["base_world_xyz"])}" rpy="{fmt(cfg["robot"]["base_world_rpy"])}"/>'
        f'</joint>\n'
    )
    if not for_gazebo:
        extra += '\n  <!-- Per-zone CR5 colored visual sub-links for RViz2 -->\n' + ''.join(extra_color_links)
        # Include static lab geometry directly in RViz2 URDF so RViz matches Gazebo/MuJoCo 1:1
        rviz_tex_dir = PKG_DIR / 'meshes' / 'rviz_quads'
        extra += '\n  <!-- NIMS University Assembly Station Lab Environment -->\n'
        for pr in prims:
            if pr['kind'] == 'box':
                if pr['name'] in ('cab_banner', 'lab_back_wall', 'sensor_box_face') and pr.get('texture'):
                    dae_file = rviz_tex_dir / f'{pr["name"]}.dae'
                    _write_textured_quad_dae(dae_file, pr['size'][0], pr['size'][2], f'../textures/{pr["texture"]}', '-y')
                    qxyz = [pr['xyz'][0], pr['xyz'][1] - pr['size'][1] * 0.5 - 0.001, pr['xyz'][2]]
                    extra += (
                        f'  <link name="{pr["name"]}">'
                        f'<visual><origin xyz="0 0 0" rpy="0 0 0"/>'
                        f'<geometry><mesh filename="package://cr5_lab_description/meshes/rviz_quads/{pr["name"]}.dae"/></geometry>'
                        f'</visual></link>\n'
                        f'  <joint name="{pr["name"]}_joint" type="fixed">'
                        f'<parent link="world"/><child link="{pr["name"]}"/>'
                        f'<origin xyz="{fmt(qxyz)}" rpy="{fmt(pr["rpy"])}"/></joint>\n'
                    )
                else:
                    extra += make_box_elements('world', pr['name'], pr['size'], pr['xyz'], pr['rgba'], pr['rpy'], pr['collide'])
            elif pr['kind'] == 'cyl':
                extra += make_cyl_elements('world', pr['name'], pr['radius'], pr['length'], pr['xyz'], pr['rgba'], pr['rpy'], pr['collide'])
        # Also show resting workpiece cylinders visually in RViz2
        for wp_name, wp_col in (('tappe_part', (0.76, 0.78, 0.81, 1.0)), ('screw_part', (0.58, 0.62, 0.68, 1.0))):
            wp = cfg['workpieces'][wp_name]
            extra += make_cyl_elements('world', f'{wp_name}_vis', wp['radius'], wp['height'], wp['start_xyz'], wp_col, collide=False)

    extra += build_dual_eef_urdf(cfg)

    if for_gazebo:
        ctrl_yaml = str(PKG_DIR / 'config' / 'ros2_controllers_gz.yaml')
        joints_xml = ''
        for idx, jn in enumerate(cfg['robot']['joint_names']):
            joints_xml += (
                f'      <joint name="{jn}">\n'
                f'        <command_interface name="position"/>\n'
                f'        <state_interface name="position"><param name="initial_value">{home_rad[idx]:.5f}</param></state_interface>\n'
                f'        <state_interface name="velocity"/>\n'
                f'      </joint>\n'
            )
        extra += (
            '\n  <ros2_control name="IgnitionSystem" type="system">\n'
            '    <hardware><plugin>ign_ros2_control/IgnitionSystem</plugin></hardware>\n'
            f'{joints_xml}'
            '  </ros2_control>\n'
            '  <gazebo>\n'
            '    <plugin filename="ign_ros2_control-system" name="ign_ros2_control::IgnitionROS2ControlPlugin">\n'
            f'      <parameters>{ctrl_yaml}</parameters>\n'
            '    </plugin>\n'
            '  </gazebo>\n'
        )
        for ln in ('base_link', 'Link1', 'Link2', 'Link3', 'Link4', 'Link5', 'Link6'):
            extra += f'  <gazebo reference="{ln}"><self_collide>false</self_collide></gazebo>\n'

    return base_xml.replace('</robot>', f'{extra}</robot>\n')


def _sdf_material(pr):
    r, g, b, a = pr['rgba']
    if pr.get('texture'):
        tex_uri = f'file://{TEXTURES_DIR / pr["texture"]}'
        return (
            f'          <material>\n'
            f'            <ambient>{r:.3f} {g:.3f} {b:.3f} {a:.3f}</ambient>\n'
            f'            <diffuse>{r:.3f} {g:.3f} {b:.3f} {a:.3f}</diffuse>\n'
            f'            <specular>0.18 0.18 0.18 1.0</specular>\n'
            f'            <pbr><metal><albedo_map>{tex_uri}</albedo_map><roughness>0.65</roughness></metal></pbr>\n'
            f'          </material>\n'
        )
    spec = '0.65' if r > 0.65 else '0.25'
    emissive = f'            <emissive>{r:.3f} {g:.3f} {b:.3f} 1</emissive>\n' if 'glow' in pr['name'] or pr['name'] in ('stack_red', 'sensor_box_led', 'cr5_controller_led') else ''
    return (
        f'          <material>\n'
        f'            <ambient>{r:.3f} {g:.3f} {b:.3f} {a:.3f}</ambient>\n'
        f'            <diffuse>{r:.3f} {g:.3f} {b:.3f} {a:.3f}</diffuse>\n'
        f'            <specular>{spec} {spec} {spec} 1.0</specular>\n'
        f'{emissive}'
        f'          </material>\n'
    )


def generate_sdf_world(cfg, prims) -> str:
    """Build native Gazebo Fortress (Ignition 6.18) SDF 1.7 world matching RViz2 & MuJoCo."""
    models_xml = ''
    for pr in prims:
        pose = fmt(list(pr['xyz']) + list(pr['rpy']))
        if pr['kind'] == 'box':
            geom = f'<box><size>{fmt(pr["size"])}</size></box>'
        else:
            geom = f'<cylinder><radius>{pr["radius"]:.5f}</radius><length>{pr["length"]:.5f}</length></cylinder>'
        col = ''
        if pr['collide']:
            col = f'        <collision name="col"><geometry>{geom}</geometry></collision>\n'
        models_xml += (
            f'    <model name="{pr["name"]}">\n'
            f'      <static>true</static>\n'
            f'      <pose>{pose}</pose>\n'
            f'      <link name="link">\n'
            f'        <visual name="vis"><geometry>{geom}</geometry>\n{_sdf_material(pr)}        </visual>\n'
            f'{col}'
            f'      </link>\n'
            f'    </model>\n'
        )

    # Dynamic free-body assembly workpieces on the conveyor pallets
    for wp_name, rgba in (('tappe_part', (0.78, 0.80, 0.83, 1.0)), ('screw_part', (0.58, 0.62, 0.68, 1.0))):
        wp = cfg['workpieces'][wp_name]
        r, h, m = wp['radius'], wp['height'], wp['mass']
        ixx = m * (3 * r * r + h * h) / 12.0
        izz = 0.5 * m * r * r
        models_xml += (
            f'    <model name="{wp_name}">\n'
            f'      <pose>{fmt(list(wp["start_xyz"]) + [0, 0, 0])}</pose>\n'
            f'      <link name="link">\n'
            f'        <inertial><mass>{m:.4f}</mass><inertia>'
            f'<ixx>{ixx:.6f}</ixx><iyy>{ixx:.6f}</iyy><izz>{izz:.6f}</izz>'
            f'</inertia></inertial>\n'
            f'        <visual name="vis"><geometry><cylinder><radius>{r:.5f}</radius><length>{h:.5f}</length></cylinder></geometry>\n'
            f'          <material><ambient>{fmt(rgba)}</ambient><diffuse>{fmt(rgba)}</diffuse><specular>0.7 0.7 0.7 1</specular></material></visual>\n'
            f'        <collision name="col"><geometry><cylinder><radius>{r:.5f}</radius><length>{h:.5f}</length></cylinder></geometry></collision>\n'
            f'      </link>\n'
            f'    </model>\n'
        )

    return f'''<?xml version="1.0" ?>
<sdf version="1.7">
  <world name="nims_assembly_lab">
    <physics name="1ms" type="ignored">
      <max_step_size>0.002</max_step_size>
      <real_time_factor>1.0</real_time_factor>
    </physics>
    <plugin filename="ignition-gazebo-physics-system" name="ignition::gazebo::systems::Physics"/>
    <plugin filename="ignition-gazebo-user-commands-system" name="ignition::gazebo::systems::UserCommands"/>
    <plugin filename="ignition-gazebo-scene-broadcaster-system" name="ignition::gazebo::systems::SceneBroadcaster"/>
    <plugin filename="ignition-gazebo-sensors-system" name="ignition::gazebo::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>
    <plugin filename="ignition-gazebo-contact-system" name="ignition::gazebo::systems::Contact"/>

    <scene>
      <ambient>0.65 0.66 0.68 1.0</ambient>
      <background>0.78 0.80 0.84 1.0</background>
      <shadows>true</shadows>
    </scene>

    <gui fullscreen="0">
      <camera name="user_camera">
        <pose>-0.25 -2.45 1.55 0 0.24 1.50</pose>
      </camera>
    </gui>

    <light type="directional" name="lab_overhead_key">
      <cast_shadows>true</cast_shadows>
      <pose>0.2 -1.2 3.2 0 0 0</pose>
      <diffuse>0.92 0.92 0.90 1</diffuse>
      <specular>0.35 0.35 0.35 1</specular>
      <direction>-0.15 0.35 -0.92</direction>
    </light>
    <light type="point" name="lab_fill_left">
      <pose>-1.4 -0.9 2.4 0 0 0</pose>
      <diffuse>0.55 0.56 0.60 1</diffuse>
      <specular>0.2 0.2 0.2 1</specular>
      <attenuation><range>10</range><constant>0.4</constant><linear>0.08</linear><quadratic>0.02</quadratic></attenuation>
    </light>
    <light type="point" name="lab_fill_right">
      <pose>1.4 -0.8 2.4 0 0 0</pose>
      <diffuse>0.52 0.54 0.58 1</diffuse>
      <specular>0.2 0.2 0.2 1</specular>
      <attenuation><range>10</range><constant>0.4</constant><linear>0.08</linear><quadratic>0.02</quadratic></attenuation>
    </light>

{models_xml}
  </world>
</sdf>
'''


def generate_controllers_yaml() -> str:
    return '''controller_manager:
  ros__parameters:
    update_rate: 100
    joint_state_broadcaster:
      type: joint_state_broadcaster/JointStateBroadcaster
    cr5_group_controller:
      type: joint_trajectory_controller/JointTrajectoryController

cr5_group_controller:
  ros__parameters:
    joints:
      - joint1
      - joint2
      - joint3
      - joint4
      - joint5
      - joint6
    command_interfaces:
      - position
    state_interfaces:
      - position
      - velocity
    allow_partial_joints_goal: false
'''


def generate_rviz_config() -> str:
    return '''Panels:
  - Class: rviz_common/Displays
    Name: Displays
  - Class: rviz_common/Views
    Name: Views
Visualization Manager:
  Class: ""
  Displays:
    - Alpha: 0.4
      Cell Size: 0.5
      Class: rviz_default_plugins/Grid
      Color: 160; 160; 164
      Enabled: true
      Name: Grid
      Plane Cell Count: 12
    - Alpha: 1
      Class: rviz_default_plugins/RobotModel
      Description Topic:
        Value: /robot_description
      Enabled: true
      Name: CR5 Assembly Lab
    - Class: rviz_default_plugins/TF
      Enabled: false
      Name: TF
    - Class: rviz_default_plugins/MarkerArray
      Enabled: true
      Name: RL Targets
      Topic:
        Value: /rl_target_markers
  Global Options:
    Background Color: 58; 64; 74
    Fixed Frame: world
    Frame Rate: 30
  Name: root
  Tools:
    - Class: rviz_default_plugins/Interact
    - Class: rviz_default_plugins/MoveCamera
    - Class: rviz_default_plugins/Select
  Views:
    Current:
      Class: rviz_default_plugins/Orbit
      Distance: 2.9
      Enable Stereo Rendering:
        Value: false
      Focal Point:
        X: -0.10
        Y: -0.12
        Z: 0.92
      Name: Current View
      Pitch: 0.30
      Value: Orbit (rviz)
      Yaw: -1.52
Window Geometry:
  Height: 820
  Width: 1280
'''


def patch_sdf_materials(sdf_text: str, colored_manifest: dict, cfg: dict) -> str:
    """Replace sdformat's 1.25x blown-out URDF materials with exact PBR colors for Gazebo Fortress."""
    root = ET.fromstring(sdf_text)
    zone_colors = {
        'grey': [0.56, 0.59, 0.63, 1.0],
        'dark': [0.22, 0.24, 0.27, 1.0],
        'blue': [0.11, 0.24, 0.52, 1.0],
        'white': [0.89, 0.90, 0.92, 1.0],
        'silver': [0.68, 0.71, 0.75, 1.0],
        'strap': [0.09, 0.09, 0.10, 1.0],
        'green_led': [0.16, 0.88, 0.42, 1.0],
    }
    eef_colors = {
        'eef_flange': [0.72, 0.75, 0.79, 1.0],
        'eef_bracket_top': [0.10, 0.11, 0.12, 1.0],
        'eef_bracket_side': [0.10, 0.11, 0.12, 1.0],
        'sd_body': [0.26, 0.44, 0.72, 1.0],
        'sd_chuck': [0.78, 0.80, 0.84, 1.0],
        'sd_red_collar': [0.82, 0.14, 0.14, 1.0],
        'sd_bit': [0.20, 0.21, 0.23, 1.0],
        'gripper_neck': [0.10, 0.11, 0.12, 1.0],
        'gripper_body': [0.78, 0.80, 0.84, 1.0],
        'gripper_rail': [0.10, 0.11, 0.12, 1.0],
        'gripper_jaw_l': [0.76, 0.78, 0.82, 1.0],
        'gripper_jaw_r': [0.76, 0.78, 0.82, 1.0],
    }

    for vis in root.findall('.//visual'):
        vname = vis.attrib.get('name', '')
        rgba = None
        emissive = None
        mesh_el = vis.find('.//mesh/uri')
        if mesh_el is not None and mesh_el.text:
            fname = mesh_el.text.split('/')[-1]
            for z, zcol in zone_colors.items():
                if fname.endswith(f'_{z}.stl'):
                    rgba = zcol
                    if z == 'green_led':
                        emissive = [0.16, 0.92, 0.44, 1.0]
                    break
        if rgba is None:
            for k, ecol in eef_colors.items():
                if k in vname:
                    rgba = ecol
                    break
        if rgba is not None:
            mat = vis.find('material')
            if mat is None:
                mat = ET.SubElement(vis, 'material')
            else:
                mat.clear()
            r, g, b, a = rgba
            ET.SubElement(mat, 'ambient').text = f'{r*0.62:.4f} {g*0.62:.4f} {b*0.62:.4f} {a:.2f}'
            ET.SubElement(mat, 'diffuse').text = f'{r:.4f} {g:.4f} {b:.4f} {a:.2f}'
            spec = 0.55 if rgba in (zone_colors['silver'], zone_colors['grey'], eef_colors['gripper_body']) else 0.25
            ET.SubElement(mat, 'specular').text = f'{spec:.2f} {spec:.2f} {spec:.2f} 1.0'
            if emissive:
                ET.SubElement(mat, 'emissive').text = fmt(emissive)
            pbr = ET.SubElement(mat, 'pbr')
            metal = ET.SubElement(pbr, 'metal')
            ET.SubElement(metal, 'metalness').text = '0.65' if rgba in (zone_colors['silver'], eef_colors['sd_bit']) else '0.18'
            ET.SubElement(metal, 'roughness').text = '0.35' if rgba in (zone_colors['silver'], zone_colors['blue']) else '0.52'
    return '<?xml version="1.0" ?>\n' + ET.tostring(root, encoding='unicode')


def main():
    cfg = yaml.safe_load(LAYOUT_PATH.read_text(encoding='utf-8'))
    prims = collect_lab_primitives(cfg)

    for d in ('urdf', 'worlds', 'rviz'):
        (PKG_DIR / d).mkdir(parents=True, exist_ok=True)

    (PKG_DIR / 'urdf' / 'cr5_lab_rviz.urdf').write_text(generate_urdf(cfg, prims, for_gazebo=False), encoding='utf-8')
    gz_urdf_path = PKG_DIR / 'urdf' / 'cr5_lab_gz.urdf'
    gz_urdf_path.write_text(generate_urdf(cfg, prims, for_gazebo=True), encoding='utf-8')
    (PKG_DIR / 'worlds' / 'assembly_lab.sdf').write_text(generate_sdf_world(cfg, prims), encoding='utf-8')
    (PKG_DIR / 'config' / 'ros2_controllers_gz.yaml').write_text(generate_controllers_yaml(), encoding='utf-8')
    (PKG_DIR / 'rviz' / 'cr5_lab.rviz').write_text(generate_rviz_config(), encoding='utf-8')

    # Convert URDF -> SDF and patch exact un-clamped PBR materials for Gazebo Fortress
    sdf_out = subprocess.check_output(['gz', 'sdf', '-p', str(gz_urdf_path)], text=True)
    colored_manifest = json.loads((PKG_DIR / 'meshes' / 'cr5_colored' / 'manifest.json').read_text(encoding='utf-8'))
    (PKG_DIR / 'urdf' / 'cr5_lab_gz.sdf').write_text(patch_sdf_materials(sdf_out, colored_manifest, cfg), encoding='utf-8')
    print(f'Generated colored URDF (RViz+Gazebo), patched PBR cr5_lab_gz.sdf, SDF world ({len(prims)} lab primitives), controllers YAML, and RViz config.')


if __name__ == '__main__':
    main()
