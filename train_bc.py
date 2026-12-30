"""Train a Behavior Cloning (BC) MLP policy on collected IK demonstrations."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

DEFAULT_DATA = Path(__file__).parent / "data" / "ik_demos_cube_glass.npz"
DEFAULT_OUT = Path(__file__).parent / "runs" / "bc_cube_glass" / "bc_policy.pt"


class BCPolicy(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, act_dim),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a BC policy on SO-100 demos.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw = np.load(args.data)
    obs = raw["obs"].astype(np.float32)
    actions = raw["actions"].astype(np.float32)

    obs_mean = obs.mean(axis=0)
    obs_std = obs.std(axis=0) + 1e-6
    obs_norm = (obs - obs_mean) / obs_std

    ds = TensorDataset(torch.from_numpy(obs_norm), torch.from_numpy(actions))
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True)

    model = BCPolicy(obs.shape[1], actions.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    print(f"Training BC policy on {len(obs):,} transitions ({device}) for {args.epochs} epochs...")
    for ep in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for bx, by in dl:
            bx, by = bx.to(device), by.to(device)
            pred = model(bx)
            loss = loss_fn(pred, by)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(bx)
        if ep == 1 or ep % 10 == 0 or ep == args.epochs:
            print(f"Epoch {ep:3d}/{args.epochs}: mse={total / len(obs):.6f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "obs_dim": obs.shape[1],
            "act_dim": actions.shape[1],
            "obs_mean": obs_mean,
            "obs_std": obs_std,
        },
        args.out,
    )
    print(f"Saved BC policy to {args.out}")


if __name__ == "__main__":
    main()
