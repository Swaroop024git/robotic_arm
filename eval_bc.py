"""Evaluate a trained Behavior Cloning (BC) policy in MuJoCo viewer or save an MP4 video."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import mujoco.viewer
import numpy as np
import torch

from so100_ball_glass_env import DEFAULT_SCENE_XML, SO100BallGlassEnv
from train_bc import BCPolicy

DEFAULT_MODEL = Path(__file__).parent / "runs" / "bc_cube_glass" / "bc_policy.pt"


def load_policy(path: Path) -> tuple[BCPolicy, np.ndarray, np.ndarray]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    policy = BCPolicy(ckpt["obs_dim"], ckpt["act_dim"])
    policy.load_state_dict(ckpt["state_dict"])
    policy.eval()
    return policy, ckpt["obs_mean"], ckpt["obs_std"]


def predict_action(policy: BCPolicy, obs: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    x = (obs - mean) / std
    with torch.no_grad():
        return policy(torch.from_numpy(x.astype(np.float32)).unsqueeze(0)).squeeze(0).numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained BC policy on SO-100 cube-in-glass.")
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE_XML)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--noise", type=float, default=0.03, help="Test cube spawn XY noise (m).")
    parser.add_argument("--video", type=Path, default=None, help="Optional path to save an .mp4 video.")
    args = parser.parse_args()

    render_mode = "rgb_array" if args.video is not None else None
    if args.video is not None and not os.environ.get("DISPLAY"):
        os.environ["MUJOCO_GL"] = "egl"

    env = SO100BallGlassEnv(xml_path=args.scene, ball_xy_noise=args.noise, render_mode=render_mode)
    policy, obs_mean, obs_std = load_policy(args.model)

    frames = []
    successes = 0

    try:
        if args.video is not None:
            for ep in range(args.episodes):
                obs, _ = env.reset(seed=5000 + ep)
                ep_reward = 0.0
                info = {}
                for _ in range(env.max_steps):
                    action = predict_action(policy, obs, obs_mean, obs_std)
                    obs, reward, terminated, truncated, info = env.step(action)
                    ep_reward += reward
                    frame = env.render()
                    if frame is not None:
                        frames.append(frame)
                    if terminated or truncated:
                        break
                ok = bool(info.get("is_success", False) or info.get("in_glass", False))
                successes += int(ok)
                print(f"Episode {ep + 1}: reward={ep_reward:.2f}, success={ok}")
            imageio.mimsave(args.video, frames, fps=env.metadata["render_fps"])
            print(f"Saved evaluation video to {args.video}")
        else:
            with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
                for ep in range(args.episodes):
                    if not viewer.is_running():
                        break
                    obs, _ = env.reset(seed=5000 + ep)
                    ep_reward = 0.0
                    info = {}
                    for _ in range(env.max_steps):
                        if not viewer.is_running():
                            break
                        t0 = time.time()
                        action = predict_action(policy, obs, obs_mean, obs_std)
                        obs, reward, terminated, truncated, info = env.step(action)
                        ep_reward += reward
                        viewer.sync()
                        dt = env.model.opt.timestep * env.frame_skip - (time.time() - t0)
                        if dt > 0:
                            time.sleep(dt)
                        if terminated or truncated:
                            break
                    ok = bool(info.get("is_success", False) or info.get("in_glass", False))
                    successes += int(ok)
                    print(f"Episode {ep + 1}: reward={ep_reward:.2f}, success={ok}")
    finally:
        print(f"Success rate: {successes}/{args.episodes}")
        env.close()


if __name__ == "__main__":
    main()
