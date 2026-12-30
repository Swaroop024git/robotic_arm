"""Evaluate a trained SAC policy in the interactive MuJoCo viewer or save a video."""

from __future__ import annotations

import argparse
import gc
import os
import time
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import mujoco.viewer
from stable_baselines3 import SAC

from so100_ball_glass_env import DEFAULT_SCENE_XML, SO100BallGlassEnv

DEFAULT_MODEL = Path(__file__).parent / "runs" / "sac_cube_glass" / "sac_so100_final.zip"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained SO-100 ball-in-glass policy.")
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE_XML, help="Path to MuJoCo XML scene.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Path to SB3 .zip model.")
    parser.add_argument("--episodes", type=int, default=5, help="Number of episodes to run.")
    parser.add_argument("--video", type=Path, default=None, help="Optional path to save an .mp4 video.")
    parser.add_argument("--random", action="store_true", help="Run random actions instead of a model.")
    args = parser.parse_args()

    render_mode = "rgb_array" if args.video is not None else None
    if args.video is not None and not os.environ.get("DISPLAY"):
        os.environ["MUJOCO_GL"] = "egl"

    env = SO100BallGlassEnv(xml_path=args.scene, render_mode=render_mode)
    # Load on CPU for eval to avoid CUDA+GLFW teardown segfaults on Linux
    policy = None if args.random else SAC.load(str(args.model), env=env, device="cpu")

    frames = []
    successes = 0

    try:
        if args.video is not None:
            for ep in range(args.episodes):
                obs, _ = env.reset(seed=ep)
                ep_reward = 0.0
                info = {}
                for _ in range(env.max_steps):
                    action = env.action_space.sample() if policy is None else policy.predict(obs, deterministic=True)[0]
                    obs, reward, terminated, truncated, info = env.step(action)
                    ep_reward += reward
                    frame = env.render()
                    if frame is not None:
                        frames.append(frame)
                    if terminated or truncated:
                        break
                successes += int(info.get("is_success", False))
                print(f"Episode {ep + 1}: reward={ep_reward:.2f}, success={info.get('is_success', False)}")
            imageio.mimsave(args.video, frames, fps=env.metadata["render_fps"])
            print(f"Saved evaluation video to {args.video}")
        else:
            with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
                for ep in range(args.episodes):
                    if not viewer.is_running():
                        break
                    obs, _ = env.reset(seed=ep)
                    ep_reward = 0.0
                    info = {}
                    for _ in range(env.max_steps):
                        if not viewer.is_running():
                            break
                        t0 = time.time()
                        action = env.action_space.sample() if policy is None else policy.predict(obs, deterministic=True)[0]
                        obs, reward, terminated, truncated, info = env.step(action)
                        ep_reward += reward
                        viewer.sync()
                        dt = env.model.opt.timestep * env.frame_skip - (time.time() - t0)
                        if dt > 0:
                            time.sleep(dt)
                        if terminated or truncated:
                            break
                    successes += int(info.get("is_success", False))
                    print(f"Episode {ep + 1}: reward={ep_reward:.2f}, success={info.get('is_success', False)}")
    finally:
        print(f"Success rate: {successes}/{args.episodes}")
        del policy
        env.close()
        gc.collect()


if __name__ == "__main__":
    main()
