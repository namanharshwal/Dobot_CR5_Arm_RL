#!/usr/bin/env python3
# Copyright (c) 2026 Ethical Robotics — NAMAN HARSHWAL. All Rights Reserved.
"""Render multi-angle MuJoCo lab verification images and evaluate a trained PPO policy."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env import CR5AssemblyEnv  # noqa: E402


def render_lab_views(out_dir: Path):
    """Capture 5 camera angles of the NIMS CR5 Assembly Station in MuJoCo (Home pose P1)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    e = CR5AssemblyEnv(task='assembly_reach', randomize_target=False)
    e.reset(seed=0, options={'station_idx': 2, 'start_home': True})
    views = ['front', 'overview', 'top_down', 'side_conveyor', 'eef_closeup']
    saved = []
    for cam in views:
        rgb = e.render(camera=cam)
        p = out_dir / f'mujoco_{cam}.png'
        Image.fromarray(rgb).save(p)
        saved.append(str(p))
    e.close()
    print(f'Rendered {len(saved)} MuJoCo lab verification views into {out_dir}')
    return saved


def evaluate_policy(task: str, out_dir: Path, n_episodes: int = 18):
    run_dir = Path(__file__).resolve().parent / 'runs' / task
    model_path = run_dir / 'best_model.zip'
    if not model_path.exists():
        model_path = run_dir / 'final_model.zip'
    vn_path = run_dir / 'vec_normalize.pkl'

    raw_env = CR5AssemblyEnv(task=task, randomize_target=False, max_steps=160, success_tol=0.030)
    venv = DummyVecEnv([lambda: raw_env])
    if vn_path.exists():
        venv = VecNormalize.load(str(vn_path), venv)
        venv.training = False
        venv.norm_reward = False
    model = PPO.load(str(model_path), env=venv, device='cpu')

    metrics = []
    frames = []
    n_stations = len(raw_env.stations)
    for ep in range(n_episodes):
        st_idx = ep % n_stations
        obs, _ = raw_env.reset(seed=100 + ep, options={'station_idx': st_idx, 'start_home': (ep < n_stations)})
        done = False
        ep_reward = 0.0
        last_info = {}
        while not done:
            norm_obs = venv.normalize_obs(obs[None, :]) if vn_path.exists() else obs[None, :]
            action, _ = model.predict(norm_obs, deterministic=True)
            obs, r, term, trunc, info = raw_env.step(action[0])
            ep_reward += float(r)
            last_info = info
            done = bool(term or trunc)
            if ep < 4 and raw_env.step_count % 2 == 0:
                rgb = raw_env.render(camera='overview')
                cv2.putText(
                    rgb,
                    f"Ep {ep+1} | {last_info['station']} | err={last_info['dist_m']*1000:.1f} mm | align={last_info['tool_align']:.2f}",
                    (22, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (25, 25, 28), 4, cv2.LINE_AA,
                )
                cv2.putText(
                    rgb,
                    f"Ep {ep+1} | {last_info['station']} | err={last_info['dist_m']*1000:.1f} mm | align={last_info['tool_align']:.2f}",
                    (22, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (245, 248, 252), 2, cv2.LINE_AA,
                )
                frames.append(rgb)
        metrics.append({
            'episode': ep,
            'station': last_info['station'],
            'success': bool(last_info['is_success']),
            'final_err_mm': round(float(last_info['dist_m'] * 1000.0), 2),
            'tool_align': round(float(last_info['tool_align']), 3),
            'steps': int(raw_env.step_count),
            'collision_steps': int(last_info['collision_steps']),
            'reward': round(ep_reward, 2),
        })

    # Save rollout video + 3x3 contact sheet
    if frames:
        mp4_path = out_dir / f'eval_{task}.mp4'
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(str(mp4_path), fourcc, 20.0, (frames[0].shape[1], frames[0].shape[0]))
        for fr in frames:
            writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
        writer.release()

        idxs = np.linspace(0, len(frames) - 1, min(9, len(frames)), dtype=int)
        tiles = [cv2.resize(frames[i], (426, 240)) for i in idxs]
        while len(tiles) < 9:
            tiles.append(np.zeros_like(tiles[0]))
        rows = [np.hstack(tiles[r:r + 3]) for r in (0, 3, 6)]
        Image.fromarray(np.vstack(rows)).save(out_dir / f'eval_{task}_grid.png')

    succ = sum(m['success'] for m in metrics) / len(metrics)
    mean_err = float(np.mean([m['final_err_mm'] for m in metrics]))
    med_err = float(np.median([m['final_err_mm'] for m in metrics]))
    col_eps = sum(m['collision_steps'] > 0 for m in metrics)
    summary = {
        'task': task,
        'model_path': str(model_path),
        'n_episodes': n_episodes,
        'success_rate': round(succ, 4),
        'mean_final_err_mm': round(mean_err, 2),
        'median_final_err_mm': round(med_err, 2),
        'episodes_with_collision': int(col_eps),
        'episodes': metrics,
    }
    (run_dir / 'eval_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('EVAL SUMMARY:', json.dumps({k: v for k, v in summary.items() if k != 'episodes'}, indent=2))
    raw_env.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--views-only', action='store_true')
    ap.add_argument('--task', default='assembly_reach')
    ap.add_argument('--episodes', type=int, default=18)
    ap.add_argument('--out-dir', default=str(Path(__file__).resolve().parent / 'renders'))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    render_lab_views(out_dir)
    if not args.views_only:
        evaluate_policy(args.task, out_dir, args.episodes)


if __name__ == '__main__':
    main()
