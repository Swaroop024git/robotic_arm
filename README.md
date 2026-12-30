# SO-100 Robotic Arm in MuJoCo — RL, Behavior Cloning & Custom Room Simulation

A hands-on robotics simulation project built around the **SO-100 (Standard Open Arm-100)** 6-DOF manipulator in **MuJoCo**, integrated with **Gymnasium**, **Stable-Baselines3 (SAC)**, **PyTorch Behavior Cloning**, and **Hugging Face LeRobot**.

The robot learns to pick up a **red cube** and drop it into a **translucent wine glass** with physically simulated hollow bowl walls — both in a clean tabletop scene and inside a **recreated 3D bedroom environment** built from real photos.

---

## Visual Demos

| IK Expert Pick-and-Place (`ik_demo_test`) | Trained Behavior Cloning Policy (`bc_eval`) |
| :---: | :---: |
| ![IK Demo](docs/ik_demo_test.gif) | ![BC Policy Eval](docs/bc_eval.gif) |
| Scripted midpoint Jacobian-IK expert | Neural network policy on unseen cube positions |

### Custom Room Recreation (`room_scene.xml`)

The SO-100 arm, red cube, and wine glass are mounted directly on the desk inside a MuJoCo recreation of a real bedroom (procedural textures for floor tiles, plaster walls, geometric window cloth, plaid towel, fleece blanket, wood desk, and heater grille).

| Desk Workspace (`desk_cam`) | From Door (`cam_from_door`) | From Window (`cam_from_window`) |
| :---: | :---: | :---: |
| ![Desk Cam](room_previews/desk_cam.png) | ![Door View](room_previews/cam_from_door.png) | ![Window View](room_previews/cam_from_window.png) |

---

## Architecture

```mermaid
flowchart TD
    A["train_rl.py (SAC) / train_bc.py (PyTorch BC)"] -->|"reset() / step(action)"| B["SO100BallGlassEnv (so100_ball_glass_env.py)"]
    B -->|"data.ctrl[:], mj_step()"| C["MuJoCo Physics Engine"]
    C -->|"loads robot, glass, cube, contacts"| D["scene_ball_glass.xml / room_scene.xml"]
    D -->|"includes"| E["mujoco_menagerie/trs_so_arm100/so_arm100.xml"]
    B -->|"returns (obs[29], reward, terminated, truncated, info)"| A
```

- **State-based observations (`29-D`):** Arm joint angles (`6`) & velocities (`6`), gripper midpoint (`3`), cube position (`3`) & linear velocity (`3`), relative vectors `cube - gripper` (`3`) & `glass_center - cube` (`3`), jaw gap (`1`), and `in_glass` flag (`1`).
- **Action space (`6-D`):** Normalized delta joint position commands in `[-1, 1]` scaled by `max_delta = 0.06` rad/step at `50 Hz` (`frame_skip = 10`).
- **Exact contact-based grasp detection:** Queries `self.data.contact` directly — `is_grasped` is `True` only when **both** `fixed_jaw_pad_*` and `moving_jaw_pad_*` physically contact the cube.
- **Hollow wine glass physics:** Built from 12 angled convex `box` wall panels + 12 rim `capsule` segments so the cube physically drops, bounces, and settles inside the bowl.

---

## Robot Model — SO-100 Joints & Actuators

Loaded from [`google-deepmind/mujoco_menagerie`](https://github.com/google-deepmind/mujoco_menagerie) (`trs_so_arm100`, Apache-2.0):

| # | Joint Name | Axis | Range (rad) | Description |
|---|------------|------|-------------|-------------|
| 0 | `Rotation` | Y | `[-1.92, 1.92]` | Base yaw |
| 1 | `Pitch` | X | `[-3.32, 0.174]` | Shoulder pitch |
| 2 | `Elbow` | X | `[-0.174, 3.14]` | Elbow bend |
| 3 | `Wrist_Pitch` | X | `[-1.66, 1.66]` | Wrist tilt |
| 4 | `Wrist_Roll` | Y | `[-2.79, 2.79]` | Wrist roll |
| 5 | `Jaw` | Z | `[-0.174, 1.75]` | Gripper (`~0.6–13.3 cm` gap) |

All 6 joints use MuJoCo position actuators (`kp=50`, `dampratio=1`, `forcerange=[-3.5, 3.5]`).

---

## Key Findings & Results

| Iteration | Approach | Object | Issue / Insight | Eval Success |
|-----------|----------|--------|-----------------|--------------|
| `sac_ball_glass` | SAC (from scratch) | Red sphere (`3.6 cm`) | Reward hacking: held ball on floor (`+2.59/step`) instead of lifting | `0/5` |
| `sac_ball_glass_v2` | SAC + gated lift reward | Red sphere (`3.6 cm`) | Sphere slipped out of flat jaw pads (`gap` collapsed to `1.2 cm`) | `0/5` |
| `sac_cube_glass` | SAC + real contact check | Red cube (`3.4 cm`) | Exploration bottleneck in 6-DOF joint space (`tf=0, tm=0`, bumped cube) | `0/5` |
| `ik_demo_test` | Midpoint Jacobian-IK | Red cube (`3.4 cm`) | Verified gripper pinch, lift (`15.3 cm`), carry, and drop in glass | **Pass** |
| **`bc_cube_glass`** | **Behavior Cloning (100 IK demos)** | **Red cube (`3.4 cm`)** | Trained 100 epochs on CUDA (`MSE = 0.0021`) with `±2.5 cm` XY noise | **`4/10`** |

> **Why Behavior Cloning beat pure RL here:** Raw 6-DOF joint-space exploration rarely discovers the simultaneous sequence *hover → descend → pinch both pads → lift over rim → release*. Switching to a flat-sided cube enabled reliable surface contact, and bootstrapping with Jacobian-IK demonstrations produced immediate end-to-end generalization on unseen cube positions.

---

## Project Structure

```text
.
├── scene_ball_glass.xml       # Clean tabletop scene (SO-100 + red cube + wine glass)
├── room_scene.xml             # Recreated bedroom scene with SO-100 mounted on the desk
├── generate_room_textures.py  # Procedural texture generator for room materials
├── room_assets/               # Generated PNG textures (tiles, plaster, plaid, wood, etc.)
├── room_previews/             # Rendered multi-angle snapshots of room_scene.xml
├── docs/                      # Optimized GIF previews for this README
├── mujoco_menagerie/          # Sparse checkout of trs_so_arm100 model & STL meshes
├── so100_gym_env.py           # Minimal baseline Gymnasium wrapper
├── so100_ball_glass_env.py    # Pick-and-place RL/BC env with real contact detection
├── collect_demos.py           # Midpoint Jacobian-IK demonstration collector
├── train_bc.py                # PyTorch Behavior Cloning policy trainer
├── eval_bc.py                 # BC policy evaluator (interactive viewer or MP4 export)
├── train_rl.py                # Stable-Baselines3 SAC trainer
├── eval_rl.py                 # SAC policy evaluator (CPU-safe viewer teardown)
├── view_arm.py                # Interactive MuJoCo viewer for the arm / tabletop scene
├── view_room.py               # Interactive MuJoCo viewer for the recreated room
├── verify_setup.py            # Environment, CUDA, MuJoCo, and LeRobot smoke test
└── ik_demo_test.mp4           # Raw MP4 of the scripted IK pick-and-place test
```

---

## Quick Start

### 1. Create Environment & Install Dependencies

```bash
uv venv .venv --python 3.10
source .venv/bin/activate
uv pip install lerobot "gymnasium[mujoco]" mujoco stable-baselines3 tensorboard imageio pillow
```

### 2. Fetch the SO-100 Model (Sparse Checkout)

```bash
git clone --filter=blob:none --no-checkout --depth 1 https://github.com/google-deepmind/mujoco_menagerie.git
cd mujoco_menagerie
git sparse-checkout init --cone
git sparse-checkout set trs_so_arm100
git checkout
cd ..
```

### 3. Verify Installation & CUDA

```bash
python verify_setup.py
```

### 4. Explore the Scenes

```bash
# Clean tabletop scene
python view_arm.py --xml scene_ball_glass.xml

# Recreated bedroom scene (press [ / ] to cycle cameras)
python view_room.py
```

---

## Running the Pipelines

### Behavior Cloning (Recommended)

```bash
# 1. Collect 100 randomized IK expert demonstrations
python collect_demos.py --episodes 100 --noise 0.025

# 2. Train the MLP BC policy on GPU
python train_bc.py --epochs 100

# 3. Evaluate interactively (clean scene or inside your room)
python eval_bc.py --episodes 5
python eval_bc.py --scene room_scene.xml --episodes 5

# Export evaluation video
python eval_bc.py --episodes 10 --noise 0.025 --video bc_eval.mp4
```

### Reinforcement Learning (SAC)

```bash
# Train SAC (add --scene room_scene.xml to train inside the room)
python train_rl.py --timesteps 400000

# Monitor metrics
tensorboard --logdir runs/sac_cube_glass/tb_logs

# Evaluate trained SAC policy
python eval_rl.py --model runs/sac_cube_glass/sac_so100_final.zip --episodes 5
```

---

## Roadmap

- [ ] Scale IK demonstration dataset (`300–500` demos) to push BC success rate toward `90–100%`
- [ ] Add operational-space (`dx, dy, dz, jaw`) action wrapper for pure RL fine-tuning
- [ ] Record RGB camera observations (`desk_cam`) in **LeRobot** dataset format
- [ ] Train a vision-based **ACT** or **Diffusion Policy** / lightweight **VLA** directly from pixels
- [ ] Randomize wine glass position and lighting for sim-to-real robustness

---

## Acknowledgements

- [MuJoCo](https://mujoco.org/) — Physics engine
- [MuJoCo Menagerie (`trs_so_arm100`)](https://github.com/google-deepmind/mujoco_menagerie/tree/main/trs_so_arm100) — Tuned SO-100 MJCF model (Apache-2.0)
- [Hugging Face LeRobot](https://github.com/huggingface/lerobot) — Robotics dataset & policy ecosystem
- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) — RL algorithms (SAC)
