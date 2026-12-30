"""Collect randomized pick-and-place demonstrations using a Jacobian-IK expert."""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np

from so100_ball_glass_env import DEFAULT_SCENE_XML, SO100BallGlassEnv

DEFAULT_OUT = Path(__file__).parent / "data" / "ik_demos_cube_glass.npz"


def ik_delta_action(
    env: SO100BallGlassEnv,
    target_xyz: np.ndarray,
    jaw_target: float,
    gain: float = 0.45,
    max_step_frac: float = 0.65,
    hold_arm: bool = False,
) -> tuple[np.ndarray, float]:
    """Compute a smooth normalized 6-D delta action in [-1, 1] using midpoint jaw Jacobian."""
    gp, _ = env._gripper_pos_and_gap()
    err = target_xyz - gp
    if hold_arm:
        dq = np.zeros(5, dtype=np.float64)
    else:
        jp_fix = np.zeros((3, env.model.nv))
        jp_mov = np.zeros((3, env.model.nv))
        mujoco.mj_jacGeom(env.model, env.data, jp_fix, None, env._fixed_pad_id)
        mujoco.mj_jacGeom(env.model, env.data, jp_mov, None, env._moving_pad_id)
        J = 0.5 * (jp_fix[:, :5] + jp_mov[:, :5])
        dq = gain * np.linalg.lstsq(J, err, rcond=1e-2)[0]
        lim = env.max_delta * max_step_frac
        dq = np.clip(dq, -lim, lim)

    jaw_err = jaw_target - float(env._target_ctrl[5])
    djaw = float(np.clip(jaw_err, -env.max_delta, env.max_delta))

    raw = np.concatenate([dq, [djaw]]) / env.max_delta
    return np.clip(raw, -1.0, 1.0).astype(np.float32), float(np.linalg.norm(err))


def rollout_expert_episode(
    env: SO100BallGlassEnv, seed: int
) -> tuple[list[np.ndarray], list[np.ndarray], bool]:
    obs, _ = env.reset(seed=seed)
    cube_start = env.data.site_xpos[env._ball_site_id].copy()
    glass_center = env.data.site_xpos[env._glass_center_id].copy()

    # Waypoints: (target_xyz, jaw_ctrl, max_steps, tol, max_step_frac, hold_arm)
    waypoints = [
        (cube_start + np.array([0.0, 0.0, 0.08]), 1.15, 28, 0.015, 0.85, False),   # 1. Hover above cube
        (cube_start + np.array([0.0, 0.0, 0.002]), 1.15, 28, 0.010, 0.65, False),  # 2. Descend onto cube
        (cube_start + np.array([0.0, 0.0, 0.002]), -0.10, 26, None, 0.0, True),    # 3. Squeeze cleanly (hold arm)
        (cube_start + np.array([0.0, 0.0, 0.165]), -0.10, 38, 0.018, 0.45, False), # 4. Smooth lift above rim
        (glass_center + np.array([0.0, 0.0, 0.095]), -0.10, 48, 0.016, 0.50, False), # 5. Smooth carry over glass
        (glass_center + np.array([0.0, 0.0, 0.095]), 1.15, 32, None, 0.0, True),   # 6. Release into bowl
    ]

    ep_obs: list[np.ndarray] = []
    ep_act: list[np.ndarray] = []
    info: dict = {}

    for target_xyz, jaw_target, max_w_steps, tol, frac, hold_arm in waypoints:
        for _ in range(max_w_steps):
            act, err_norm = ik_delta_action(
                env, target_xyz, jaw_target, max_step_frac=frac, hold_arm=hold_arm
            )
            ep_obs.append(obs.copy())
            ep_act.append(act.copy())
            obs, _, terminated, truncated, info = env.step(act)
            if terminated or truncated:
                return ep_obs, ep_act, bool(info.get("is_success", False))
            if tol is not None and err_norm < tol and abs(jaw_target - float(env._target_ctrl[5])) < 0.08:
                break

    in_glass = bool(info.get("in_glass", False) or info.get("is_success", False))
    return ep_obs, ep_act, in_glass


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect IK expert demos for SO-100 cube-in-glass.")
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE_XML)
    parser.add_argument("--episodes", type=int, default=100, help="Number of successful demos to collect.")
    parser.add_argument("--noise", type=float, default=0.025, help="Cube spawn XY randomization (m).")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    env = SO100BallGlassEnv(xml_path=args.scene, ball_xy_noise=args.noise, max_steps=200)

    all_obs: list[np.ndarray] = []
    all_act: list[np.ndarray] = []
    successes = 0
    attempts = 0
    max_attempts = args.episodes * 3

    while successes < args.episodes and attempts < max_attempts:
        ep_obs, ep_act, ok = rollout_expert_episode(env, seed=1000 + attempts)
        attempts += 1
        if ok:
            all_obs.extend(ep_obs)
            all_act.extend(ep_act)
            successes += 1
            if successes % 10 == 0 or successes == args.episodes:
                print(f"Collected {successes}/{args.episodes} successful demos (attempts={attempts})")

    env.close()

    obs_arr = np.asarray(all_obs, dtype=np.float32)
    act_arr = np.asarray(all_act, dtype=np.float32)
    np.savez_compressed(args.out, obs=obs_arr, actions=act_arr)
    print(f"Saved {len(obs_arr)} transitions ({successes}/{attempts} successful) to {args.out}")


if __name__ == "__main__":
    main()
