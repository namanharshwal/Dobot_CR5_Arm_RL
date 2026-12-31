#!/usr/bin/env python3
# Copyright (c) 2026 Ethical Robotics — NAMAN HARSHWAL. All Rights Reserved.
"""Train PPO pick-and-place RL policy across all 4 real CR5 Assembly Station transfers."""

import argparse
import json
import sys
import time
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_pick_place import CR5PickPlaceEnv  # noqa: E402


def make_env(max_steps: int, rank: int, seed: int, randomize: bool = True, only_scenario=None):
    def _init():
        e = CR5PickPlaceEnv(max_steps=max_steps, randomize=randomize, only_scenario=only_scenario)
        e.reset(seed=seed + rank)
        return Monitor(e)
    return _init


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--timesteps', type=int, default=800000)
    ap.add_argument('--n-envs', type=int, default=8)
    ap.add_argument('--max-steps', type=int, default=220)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--only-scenario', type=int, default=None)
    ap.add_argument('--out-name', default='pick_place')
    ap.add_argument('--resume', action='store_true', help='Continue training from best_model.zip + vec_normalize.pkl')
    args = ap.parse_args()

    base_runs = Path(__file__).resolve().parent / 'runs'
    out_dir = base_runs / args.out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    src_dir = base_runs / 'pick_place' if args.out_name != 'pick_place' and args.resume else out_dir

    raw_train = SubprocVecEnv([make_env(args.max_steps, i, args.seed, True, args.only_scenario) for i in range(args.n_envs)])
    vn_path = src_dir / 'vec_normalize.pkl'
    best_path = src_dir / 'best_model.zip'
    if args.resume and vn_path.exists():
        train_env = VecNormalize.load(str(vn_path), raw_train)
        train_env.training = True
        train_env.norm_reward = True
    else:
        train_env = VecNormalize(raw_train, norm_obs=True, norm_reward=True, clip_obs=10.0)

    eval_env = DummyVecEnv([make_env(args.max_steps, 99, args.seed, False, args.only_scenario)])
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, clip_obs=10.0, training=False)

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=str(out_dir),
        log_path=str(out_dir / 'eval_logs'),
        eval_freq=max(3000, args.timesteps // (10 * args.n_envs)),
        n_eval_episodes=16,
        deterministic=True,
        render=False,
    )

    if args.resume and best_path.exists():
        print(f'Resuming PPO from {best_path}')
        model = PPO.load(str(best_path), env=train_env, device='cpu', learning_rate=1.5e-4, ent_coef=0.002)
    else:
        model = PPO(
            'MlpPolicy',
            train_env,
            learning_rate=3e-4,
            n_steps=512,
            batch_size=256,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.004,
            policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
            tensorboard_log=str(out_dir / 'tb'),
            seed=args.seed,
            device='cpu',
            verbose=1,
        )

    t0 = time.monotonic()
    print(f'Starting PPO pick-and-place training: timesteps={args.timesteps}, n_envs={args.n_envs}')
    model.learn(total_timesteps=args.timesteps, callback=eval_cb, progress_bar=False)
    elapsed = time.monotonic() - t0

    model.save(str(out_dir / 'final_model'))
    train_env.save(str(out_dir / 'vec_normalize.pkl'))

    summary = {
        'task': 'pick_place',
        'timesteps': args.timesteps,
        'n_envs': args.n_envs,
        'train_seconds': round(elapsed, 2),
        'fps': round(args.timesteps / max(elapsed, 1e-3), 1),
        'best_mean_reward': round(float(eval_cb.best_mean_reward), 3),
        'model_path': str(out_dir / 'best_model.zip'),
        'vec_norm_path': str(out_dir / 'vec_normalize.pkl'),
    }
    (out_dir / 'training_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('PICK-PLACE TRAINING SUMMARY:', json.dumps(summary, indent=2))
    train_env.close()
    eval_env.close()


if __name__ == '__main__':
    main()
