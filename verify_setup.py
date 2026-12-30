"""Verify LeRobot, MuJoCo, Gymnasium, PyTorch/CUDA, and the SO-100 setup."""

from __future__ import annotations

import os
from pathlib import Path

# Use headless EGL rendering if no DISPLAY is set
if not os.environ.get("DISPLAY"):
    os.environ["MUJOCO_GL"] = "egl"

import gymnasium as gym
import imageio.v2 as imageio
import lerobot
import mujoco
import numpy as np
import torch

from so100_gym_env import SO100Env

OUTPUT_PNG = Path(__file__).parent / "so100_verify.png"


def main() -> None:
    print("=== Package Versions ===")
    print(f"lerobot   : {lerobot.__version__}")
    print(f"mujoco    : {mujoco.__version__}")
    print(f"gymnasium : {gym.__version__}")
    print(f"torch     : {torch.__version__}")
    print(f"CUDA avail: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU       : {torch.cuda.get_device_name(0)}")
        x = torch.randn(1024, 1024, device="cuda")
        _ = (x @ x).sum().item()
        print("CUDA matmul smoke test: OK")

    print("\n=== SO-100 MuJoCo & Gymnasium Check ===")
    env = SO100Env(render_mode="rgb_array")
    obs, _ = env.reset(seed=0)
    print(f"Model nq={env.model.nq}, nv={env.model.nv}, nu={env.model.nu}")
    joints = [
        mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_JOINT, i)
        for i in range(env.model.njnt)
    ]
    print(f"Joints: {joints}")
    print(f"Initial obs shape: {obs.shape}")

    for _ in range(25):
        action = env.action_space.sample() * 0.25
        obs, reward, terminated, truncated, _ = env.step(action)

    assert np.all(np.isfinite(obs)), "Non-finite observation encountered!"
    print(f"After 25 steps: obs finite=True, qpos={np.round(env.data.qpos, 3)}")

    frame = env.render()
    assert frame is not None and frame.shape == (480, 640, 3)
    imageio.imwrite(OUTPUT_PNG, frame)
    print(f"Saved rendered snapshot to: {OUTPUT_PNG}")

    env.close()
    print("\nAll checks passed!")


if __name__ == "__main__":
    main()
