#!/usr/bin/env python3
# Copyright (c) 2026 Ethical Robotics — NAMAN HARSHWAL. All Rights Reserved.
"""Split Dobot CR5 STL meshes into razor-clean color-zoned sub-meshes matching real lab photos.

Uses trimesh planar slicing (no jagged triangle sawtooth edges!) for major two-tone transitions.
Outputs binary STL sub-meshes + manifest.json in cr5_lab_description/meshes/cr5_colored/.
"""

import json
from pathlib import Path
import numpy as np
import trimesh

PKG_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = PKG_DIR / 'meshes' / 'cr5'
OUT_DIR = PKG_DIR / 'meshes' / 'cr5_colored'

# Authentic Dobot CR5 lab colors sampled from IMG_20261204_165500.jpg / 165624.jpg
PALETTE = {
    'grey': [0.56, 0.59, 0.63, 1.0],       # Satin metallic CR5 grey (base, Link1, J2 lower)
    'dark': [0.22, 0.24, 0.27, 1.0],       # Joint seams / flange collar / recessed cap center
    'blue': [0.11, 0.24, 0.52, 1.0],       # Signature Dobot royal-blue accent rings
    'white': [0.89, 0.90, 0.92, 1.0],      # Pearl matte white CR5 arm shell
    'silver': [0.68, 0.71, 0.75, 1.0],     # Brushed anodized silver flange / end-caps
    'strap': [0.09, 0.09, 0.10, 1.0],      # Black velcro cable straps
    'green_led': [0.16, 0.88, 0.42, 1.0],  # Wrist status LED ring
}

SPEC_MAP = {
    'base_link': 'base_link.STL',
    'Link1': 'J1.STL',
    'Link2': 'J2.STL',
    'Link3': 'J3.STL',
    'Link4': 'J4.STL',
    'Link5': 'J5.STL',
    'Link6': 'J6.STL',
}


def _clip_triangles(mesh: trimesh.Trimesh, normal, d: float) -> trimesh.Trimesh:
    """Exact pure-NumPy half-space clip retaining dot(v, n) >= d (zero external deps)."""
    n = np.asarray(normal, dtype=np.float64)
    n /= np.linalg.norm(n)
    tris = mesh.triangles  # (M, 3, 3)
    out = []
    for t in tris:
        s = t @ n - d
        pos = s >= 0.0
        cnt = int(pos.sum())
        if cnt == 3:
            out.append(t)
        elif cnt == 0:
            continue
        elif cnt == 1:
            ip = int(np.argmax(pos))
            in_p = t[ip]
            s_in = s[ip]
            others = [k for k in range(3) if k != ip]
            p1 = in_p + (t[others[0]] - in_p) * (s_in / (s_in - s[others[0]] + 1e-18))
            p2 = in_p + (t[others[1]] - in_p) * (s_in / (s_in - s[others[1]] + 1e-18))
            # preserve winding order
            if (others[0] - ip) % 3 == 1:
                out.append(np.array([in_p, p1, p2]))
            else:
                out.append(np.array([in_p, p2, p1]))
        else:  # cnt == 2
            ineg = int(np.argmin(pos))
            out_p = t[ineg]
            s_out = s[ineg]
            a_i, b_i = (ineg + 1) % 3, (ineg + 2) % 3
            va, vb = t[a_i], t[b_i]
            pa = va + (out_p - va) * (s[a_i] / (s[a_i] - s_out + 1e-18))
            pb = vb + (out_p - vb) * (s[b_i] / (s[b_i] - s_out + 1e-18))
            out.append(np.array([va, vb, pb]))
            out.append(np.array([va, pb, pa]))
    if not out:
        return trimesh.Trimesh(vertices=np.zeros((0, 3)), faces=np.zeros((0, 3), dtype=int))
    arr = np.array(out, dtype=np.float64)
    verts = arr.reshape(-1, 3)
    faces = np.arange(len(verts), dtype=int).reshape(-1, 3)
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


def slice_band(mesh: trimesh.Trimesh, normal, lo: float, hi: float):
    """Slice mesh into 3 razor-clean parts along axis: (< lo), [lo, hi], (> hi)."""
    n = np.asarray(normal, dtype=np.float64)
    n /= np.linalg.norm(n)
    below = _clip_triangles(mesh, -n, -lo)
    rest = _clip_triangles(mesh, n, lo)
    mid = _clip_triangles(rest, -n, -hi)
    above = _clip_triangles(rest, n, hi)
    return below, mid, above


def slice_cut(mesh: trimesh.Trimesh, normal, val: float):
    n = np.asarray(normal, dtype=np.float64)
    n /= np.linalg.norm(n)
    return _clip_triangles(mesh, -n, -val), _clip_triangles(mesh, n, val)


def build_link_zones(link_name: str, mesh: trimesh.Trimesh):
    zones = {}
    if link_name == 'base_link':
        dark, rest = slice_cut(mesh, [0, 0, 1], 0.008)
        grey, blue = slice_cut(rest, [0, 0, 1], 0.068)
        zones = {'dark': dark, 'grey': grey, 'blue': blue}
    elif link_name == 'Link1':
        bot, rest = slice_cut(mesh, [0, 0, 1], -0.078)
        mid, top = slice_cut(rest, [0, 0, 1], 0.078)
        cap, grey = slice_cut(mid, [0, 1, 0], -0.058)
        zones = {'grey': grey, 'white': cap, 'blue': trimesh.util.concatenate([bot, top])}
    elif link_name == 'Link2':
        # Razor-clean shoulder grey | blue stripe | white arm | black strap | white elbow
        white_el, blue_sh, grey_sh = slice_band(mesh, [1, 0, 0], -0.095, -0.084)
        white_far, strap, white_near = slice_band(white_el, [1, 0, 0], -0.268, -0.240)
        white_clean = trimesh.util.concatenate([white_far, white_near])
        zones = {'grey': grey_sh, 'blue': blue_sh, 'white': white_clean, 'strap': strap}
    elif link_name == 'Link3':
        white_a, strap, white_b = slice_band(mesh, [1, 0, 0], -0.208, -0.180)
        white_clean = trimesh.util.concatenate([white_a, white_b])
        blue, white_clean = slice_cut(white_clean, [0, 0, 1], -0.047)
        zones = {'white': white_clean, 'strap': strap, 'blue': blue}
    elif link_name == 'Link4':
        white, blue_top = slice_cut(mesh, [0, 1, 0], 0.065)
        zones = {'white': white, 'blue': blue_top}
    elif link_name == 'Link5':
        cap, body = slice_cut(mesh, [0, 1, 0], -0.087)
        # Keep wrist barrel cleanly white except razor-straight black strap near lower collar
        body_lo, strap, body_hi = slice_band(body, [0, 1, 0], 0.036, 0.052)
        white_clean = trimesh.util.concatenate([body_lo, body_hi])
        # Separate green LED ring on outer rim of end-cap face
        c = cap.triangles_center
        r_xz = np.sqrt(c[:, 0] ** 2 + c[:, 2] ** 2)
        led_idx = np.where((r_xz >= 0.017) & (r_xz <= 0.025))[0]
        dk_idx = np.where((r_xz < 0.017) | (r_xz > 0.025))[0]
        zones = {'white': white_clean, 'strap': strap}
        if len(dk_idx):
            zones['dark'] = cap.submesh([dk_idx], append=True, repair=False)
        if len(led_idx):
            zones['green_led'] = cap.submesh([led_idx], append=True, repair=False)
    elif link_name == 'Link6':
        silver, dark = slice_cut(mesh, [0, 0, 1], -0.005)
        zones = {'silver': silver, 'dark': dark}
    return zones


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old in OUT_DIR.glob('*.stl'):
        old.unlink()

    manifest = {}
    for link_name, stl_file in SPEC_MAP.items():
        mesh = trimesh.load(SRC_DIR / stl_file, force='mesh')
        zones = build_link_zones(link_name, mesh)
        parts = []
        for lbl, sub in sorted(zones.items()):
            if sub is None or len(sub.faces) == 0:
                continue
            out_name = f'{link_name}_{lbl}.stl'
            sub.export(OUT_DIR / out_name, file_type='stl')
            parts.append({
                'zone': lbl,
                'file': out_name,
                'rgba': PALETTE[lbl],
                'faces': int(len(sub.faces)),
            })
        manifest[link_name] = parts
        print(f'{link_name}: ' + ', '.join(f"{p['zone']}({p['faces']})" for p in parts))

    (OUT_DIR / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'Saved razor-clean colored CR5 sub-meshes & manifest to {OUT_DIR}')


if __name__ == '__main__':
    main()
