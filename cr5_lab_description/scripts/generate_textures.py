#!/usr/bin/env python3
# Copyright (c) 2026 Ethical Robotics — NAMAN HARSHWAL. All Rights Reserved.
"""Generate procedural textures matching the NIMS University Dobot CR5 Assembly Station photos."""

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import numpy as np


OUT_DIR = Path(__file__).resolve().parent.parent / 'meshes' / 'textures'


def _load_font(size: int, bold: bool = False):
    candidates = [
        '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf' if bold else '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
        '/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf' if bold else '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def make_floor_tile():
    """Off-white 2x2 ceramic lab floor tile texture with crisp grout lines."""
    sz = 512
    img = Image.new('RGB', (sz, sz), (222, 220, 214))
    rng = np.random.default_rng(42)
    arr = np.array(img, dtype=np.int16)
    noise = rng.integers(-4, 5, size=(sz, sz, 1))
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)
    draw = ImageDraw.Draw(img)
    for pos in (0, sz // 2):
        draw.line([(pos, 0), (pos, sz)], fill=(176, 174, 168), width=3)
        draw.line([(0, pos), (sz, pos)], fill=(176, 174, 168), width=3)
    img.save(OUT_DIR / 'lab_floor_tile.png')


def _load_serif_font(size: int, bold: bool = False):
    candidates = [
        '/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf' if bold else '/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf',
        '/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf' if bold else '/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf',
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return _load_font(size, bold=bold)


def _blend_logo_on_bg(logo: Image.Image, bg_rgb=(240, 242, 245)) -> Image.Image:
    """Seamlessly blend white-background NIMS logo onto banner background while keeping interior white emblem/text crisp."""
    from collections import deque

    rgba = np.array(logo.convert('RGBA'), dtype=np.uint8)
    h, w, _ = rgba.shape
    rgb = rgba[:, :, :3].astype(np.float32)

    # Pure white background pixels: flood-fill from image border so inner shield caduceus & ribbon text stay intact
    is_near_white = (rgb.min(axis=2) >= 230) & ((rgb.max(axis=2) - rgb.min(axis=2)) <= 22)
    exterior = np.zeros((h, w), dtype=bool)
    q = deque()
    for x in range(w):
        for y in (0, h - 1):
            if is_near_white[y, x] and not exterior[y, x]:
                exterior[y, x] = True
                q.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if is_near_white[y, x] and not exterior[y, x]:
                exterior[y, x] = True
                q.append((y, x))
    while q:
        cy, cx = q.popleft()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < h and 0 <= nx < w and not exterior[ny, nx] and is_near_white[ny, nx]:
                exterior[ny, nx] = True
                q.append((ny, nx))

    # Also treat tiny white letter counters on the wordmark side (right of crest) as background
    crest_cutoff_x = int(w * 0.39)
    wordmark_white = is_near_white.copy()
    wordmark_white[:, :crest_cutoff_x] = False
    bg_mask = exterior | wordmark_white

    bg_arr = np.array(bg_rgb, dtype=np.float32)
    out = rgb.copy()
    # Soft tint for pure background & anti-aliased fringe adjacent to background
    out[bg_mask] = bg_arr
    # Gentle edge blending on 1-px neighbor pixels that are still light neutral
    fringe = np.zeros((h, w), dtype=bool)
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        shifted = np.roll(np.roll(bg_mask, dy, axis=0), dx, axis=1)
        fringe |= shifted
    fringe &= ~bg_mask & (rgb.min(axis=2) >= 180) & ((rgb.max(axis=2) - rgb.min(axis=2)) <= 35)
    out[fringe] = out[fringe] * (bg_arr / 255.0)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode='RGB')


def make_assembly_banner():
    """Front banner embedding the official NIMS University logo, ASSEMBLY STATION, PROLIM, and ausweg."""
    w, h = 1536, 510
    bg_rgb = (240, 242, 245)
    img = Image.new('RGB', (w, h), bg_rgb)
    draw = ImageDraw.Draw(img)
    # Rounded border matching real bench plate
    draw.rounded_rectangle([20, 20, w - 20, h - 20], radius=32, outline=(70, 88, 120), width=7)

    # Embed original NIMS University Rajasthan, Jaipur logo centered at top
    logo_path = OUT_DIR / 'nims_university_logo.png'
    if logo_path.exists():
        raw_logo = Image.open(logo_path).convert('RGBA')
        # Trim outer whitespace tightly before scaling
        arr = np.array(raw_logo)
        non_white = (arr[:, :, :3].min(axis=2) < 240)
        ys, xs = np.where(non_white)
        if len(xs) > 0:
            raw_logo = raw_logo.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
        logo_blended = _blend_logo_on_bg(raw_logo, bg_rgb=bg_rgb)
        target_h = 192
        target_w = int(logo_blended.width * target_h / logo_blended.height)
        logo_resized = logo_blended.resize((target_w, target_h), Image.Resampling.LANCZOS)
        img.paste(logo_resized, ((w - target_w) // 2, 46))
    else:
        raise FileNotFoundError(f'Missing original logo asset: {logo_path}')

    f_title = _load_serif_font(76, bold=False)
    f_logo = _load_font(40, bold=True)

    title = 'ASSEMBLY STATION'
    tw = draw.textlength(title, font=f_title)
    draw.text(((w - tw) / 2, 266), title, fill=(142, 62, 62), font=f_title)

    # Bottom-left PROLIM and bottom-right ausweg logos
    draw.text((86, 408), 'PROLIM', fill=(38, 42, 48), font=f_logo)
    # Subtle stylized blue icon ring next to ausweg matching the real sign
    ax = w - 280
    draw.ellipse([ax - 44, 412, ax - 8, 448], outline=(58, 96, 148), width=5)
    draw.text((ax, 406), 'ausweg', fill=(45, 78, 128), font=_load_font(40, bold=False))
    img.save(OUT_DIR / 'assembly_station_banner.png')


def make_back_wall():
    """Back lab wall banner with Dobot CR5 title, specs chart, and grey recessed panel."""
    w, h = 2048, 1024
    img = Image.new('RGB', (w, h), (225, 227, 230))
    draw = ImageDraw.Draw(img)

    # Subtle concrete-grey vertical wall wash
    arr = np.array(img, dtype=np.int16)
    grad = np.linspace(-10, 8, h)[:, None, None].astype(np.int16)
    arr = np.clip(arr + grad, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)
    draw = ImageDraw.Draw(img)

    # Recessed grey window/door frame centered behind cabinet
    draw.rectangle([710, 150, 1285, 875], fill=(168, 174, 180), outline=(42, 44, 48), width=20)
    draw.rectangle([742, 182, 1253, 843], fill=(178, 184, 190), outline=(120, 126, 132), width=4)

    # Right poster header: DOBOT CR5
    f_h1 = _load_font(56, bold=True)
    f_h2 = _load_font(28, bold=True)
    f_sm = _load_font(18, bold=False)
    draw.rectangle([1360, 75, 1985, 920], fill=(232, 234, 236), outline=(190, 195, 200), width=3)
    draw.text((1400, 110), 'DOBOT CR5', fill=(45, 65, 115), font=f_h1)
    draw.text((1400, 180), 'COLLABORATIVE ROBOT', fill=(65, 75, 95), font=f_h2)
    draw.text((1400, 235), 'ROBOT ARM SPECIFICATIONS', fill=(95, 98, 104), font=_load_font(24, True))

    rows = [
        ('Payload', '5 kg'),
        ('Reach', '900 mm'),
        ('Repeatability', '+/- 0.02 mm'),
        ('Max Joint Speed', '180 deg/s'),
        ('J1 / J2 / J4 / J5 / J6', '+/- 360 deg'),
        ('J3', '+/- 160 deg'),
        ('Weight', '25 kg'),
        ('IP Rating', 'IP54'),
        ('Power', '48V DC / 150 W'),
        ('Interface', 'TCP/IP, Modbus, DI/DO'),
    ]
    y = 290
    for key, val in rows:
        draw.rectangle([1395, y, 1950, y + 54], outline=(135, 140, 148), width=2)
        draw.line([(1690, y), (1690, y + 54)], fill=(135, 140, 148), width=2)
        draw.text((1412, y + 16), key, fill=(55, 60, 68), font=f_sm)
        draw.text((1708, y + 16), val, fill=(38, 52, 84), font=f_sm)
        y += 54

    # Left poster hint: AMR-GT100
    draw.text((70, 150), 'CR5 ROBOT', fill=(52, 68, 110), font=_load_font(44, True))
    draw.text((70, 480), 'AUTONOMOUS MOBILE', fill=(135, 48, 48), font=_load_font(34, True))
    draw.text((70, 525), 'ROBOT (AMR-GT100)', fill=(135, 48, 48), font=_load_font(34, True))
    draw.rectangle([70, 585, 620, 860], fill=(216, 218, 222), outline=(185, 188, 192), width=2)
    draw.text((90, 610), 'Smart Factory Cell - NIMS Lab', fill=(65, 70, 78), font=_load_font(22))

    # Top conduit line
    draw.rectangle([0, 0, w, 46], fill=(200, 198, 192))
    img.save(OUT_DIR / 'cr5_poster_wall.png')


def make_sensor_front():
    """Front panel of white optical sensor box with blue label and red LED digit '0'."""
    img = Image.new('RGB', (256, 128), (230, 232, 235))
    draw = ImageDraw.Draw(img)
    draw.rectangle([18, 24, 152, 108], fill=(32, 54, 118))
    draw.text((28, 36), 'SENSOR', fill=(220, 230, 245), font=_load_font(20, True))
    draw.text((28, 66), 'COUNTER', fill=(195, 210, 235), font=_load_font(16))
    draw.rectangle([160, 32, 232, 98], fill=(22, 12, 14), outline=(55, 58, 62), width=3)
    draw.text((180, 42), '0', fill=(255, 48, 42), font=_load_font(46, True))
    img.save(OUT_DIR / 'sensor_display.png')


def make_hazard_tape():
    """Diagonal yellow/black floor safety hazard tape."""
    w, h = 512, 64
    img = Image.new('RGB', (w, h), (230, 192, 28))
    draw = ImageDraw.Draw(img)
    stripe = 44
    for x in range(-h, w + h, stripe * 2):
        draw.polygon([(x, 0), (x + stripe, 0), (x + stripe - h, h), (x - h, h)], fill=(26, 26, 28))
    img.save(OUT_DIR / 'hazard_tape.png')


def make_table_black():
    """Matte black powder-coated steel tabletop with subtle micro-grain."""
    sz = 256
    rng = np.random.default_rng(7)
    base = np.full((sz, sz, 3), 30, dtype=np.int16)
    noise = rng.integers(-3, 4, size=(sz, sz, 1))
    arr = np.clip(base + noise, 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(OUT_DIR / 'table_black.png')


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    make_floor_tile()
    make_assembly_banner()
    make_back_wall()
    make_sensor_front()
    make_hazard_tape()
    make_table_black()
    print(f'Generated {len(list(OUT_DIR.glob("*.png")))} textures in {OUT_DIR}')


if __name__ == '__main__':
    main()
