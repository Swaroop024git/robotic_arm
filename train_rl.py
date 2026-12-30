"""Train a Soft Actor-Critic (SAC) policy for SO-100 red ball into wine glass."""

from __future__ import annotations

import argparse
from pathlib import Path

from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor

from so100_ball_glass_env import DEFAULT_SCENE_XML, SO100BallGlassEnv

OUTPUT_DIR = Path(__file__).parent / "runs" / "sac_cube_glass"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SAC on SO-100 ball-in-glass task.")
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE_XML, help="Path to MuJoCo XML scene.")
    parser.add_argument("--timesteps", type=int, default=400_000, help="Total training steps.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--device", type=str, default="auto", help="PyTorch device (auto/cuda/cpu).")
    parser.add_argument("--save-dir", type=Path, default=OUTPUT_DIR, help="Directory for logs & models.")
    parser.add_argument("--ball-noise", type=float, default=0.0, help="Cube spawn XY noise (m).")
    args = parser.parse_args()

    args.save_dir.mkdir(parents=True, exist_ok=True)
    log_dir = args.save_dir / "tb_logs"
    ckpt_dir = args.save_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    env = Monitor(SO100BallGlassEnv(xml_path=args.scene, ball_xy_noise=args.ball_noise))

    model = SAC(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        buffer_size=300_000,
        batch_size=256,
        tau=0.005,
        gamma=0.99,
        train_freq=1,
        gradient_steps=1,
        learning_starts=5_000,
        policy_kwargs=dict(net_arch=[256, 256]),
        tensorboard_log=str(log_dir),
        seed=args.seed,
        device=args.device,
        verbose=1,
    )

    ckpt_cb = CheckpointCallback(
        save_freq=max(20_000, args.timesteps // 10),
        save_path=str(ckpt_dir),
        name_prefix="sac_so100",
    )

    print(f"Training SAC on {args.scene} for {args.timesteps:,} timesteps (device={model.device})...")
    model.learn(total_timesteps=args.timesteps, callback=ckpt_cb, progress_bar=False)

    final_path = args.save_dir / "sac_so100_final"
    model.save(str(final_path))
    print(f"Saved final model to {final_path}.zip")
    env.close()


if __name__ == "__main__":
    main()
