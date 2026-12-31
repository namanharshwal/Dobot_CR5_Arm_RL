#!/usr/bin/env python3
# Copyright (c) 2026 Ethical Robotics — NAMAN HARSHWAL. All Rights Reserved.
"""Train a PPO RL policy on the MuJoCo Dobot CR5 NIMS Assembly Station environment."""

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
from env import CR5AssemblyEnv  # noqa: E402


def make_env(task: str, max_steps: int, success_tol: float, rank: int, seed: int, randomize: bool = True):
    def _init():
        e = CR5AssemblyEnv(
            task=task,
            max_steps=max_steps,
            randomize_target=randomize,
            success_tol=success_tol,
        )
        e.reset(seed=seed + rank)
        return Monitor(e)
    return _init


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', default='assembly_reach', choices=['assembly_reach', 'screw_align'])
    ap.add_argument('--timesteps', type=int, default=200000)
    ap.add_argument('--n-envs', type=int, default=8)
    ap.add_argument('--max-steps', type=int, default=160)
    ap.add_argument('--success-tol', type=float, default=0.030)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default='cpu', help='cpu is typically fastest for compact MLP PPO')
    args = ap.parse_args()

    out_dir = Path(__file__).resolve().parent / 'runs' / args.task
    out_dir.mkdir(parents=True, exist_ok=True)
    tb_dir = out_dir / 'tb'

    env_fns = [make_env(args.task, args.max_steps, args.success_tol, i, args.seed, True) for i in range(args.n_envs)]
    train_env = SubprocVecEnv(env_fns) if args.n_envs > 1 else DummyVecEnv(env_fns)
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    eval_env = DummyVecEnv([make_env(args.task, args.max_steps, args.success_tol, 99, args.seed, False)])
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, clip_obs=10.0, training=False)

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=str(out_dir),
        log_path=str(out_dir / 'eval_logs'),
        eval_freq=max(2000, args.timesteps // (10 * args.n_envs)),
        n_eval_episodes=18,
        deterministic=True,
        render=False,
    )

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
        ent_coef=0.005,
        policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
        tensorboard_log=str(tb_dir),
        seed=args.seed,
        device=args.device,
        verbose=1,
    )

    t0 = time.monotonic()
    print(f'Starting PPO training: task={args.task}, timesteps={args.timesteps}, n_envs={args.n_envs}, tol={args.success_tol}m')
    model.learn(total_timesteps=args.timesteps, callback=eval_cb, progress_bar=False)
    elapsed = time.monotonic() - t0

    model.save(str(out_dir / 'final_model'))
    train_env.save(str(out_dir / 'vec_normalize.pkl'))

    summary = {
        'task': args.task,
        'timesteps': args.timesteps,
        'n_envs': args.n_envs,
        'success_tol_m': args.success_tol,
        'train_seconds': round(elapsed, 2),
        'fps': round(args.timesteps / max(elapsed, 1e-3), 1),
        'best_mean_reward': round(float(eval_cb.best_mean_reward), 3),
        'model_path': str(out_dir / 'best_model.zip'),
        'vec_norm_path': str(out_dir / 'vec_normalize.pkl'),
    }
    (out_dir / 'training_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('TRAINING SUMMARY:', json.dumps(summary, indent=2))

    train_env.close()
    eval_env.close()


if __name__ == '__main__':
    main()
