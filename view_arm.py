"""Launch the interactive MuJoCo viewer for the SO-100 robotic arm."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import mujoco
import mujoco.viewer

SCENE_XML = Path(__file__).parent / "mujoco_menagerie" / "trs_so_arm100" / "scene.xml"


def main() -> None:
    parser = argparse.ArgumentParser(description="View the SO-100 arm in MuJoCo.")
    parser.add_argument(
        "--xml",
        type=Path,
        default=SCENE_XML,
        help="Path to the MuJoCo XML scene file.",
    )
    parser.add_argument(
        "--keyframe",
        type=str,
        default="home",
        choices=["home", "rest"],
        help="Initial keyframe pose.",
    )
    parser.add_argument(
        "--demo-motion",
        action="store_true",
        help="Run a gentle sinusoidal joint motion demo.",
    )
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(str(args.xml))
    data = mujoco.MjData(model)

    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, args.keyframe)
    if key_id >= 0:
        mujoco.mj_resetDataKeyframe(model, data, key_id)
    base_ctrl = data.ctrl.copy()

    print(f"Loaded: {args.xml}")
    print(f"Joints ({model.njnt}): {[mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(model.njnt)]}")
    print(f"Actuators ({model.nu}): {[mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(model.nu)]}")
    print("Controls: Left-drag = orbit, Right-drag = pan, Scroll = zoom, Esc = quit.")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        start = time.time()
        while viewer.is_running():
            step_start = time.time()

            if args.demo_motion:
                t = step_start - start
                data.ctrl[:] = base_ctrl
                data.ctrl[0] = base_ctrl[0] + 0.6 * math.sin(0.8 * t)   # Rotation
                data.ctrl[1] = base_ctrl[1] + 0.25 * math.sin(0.6 * t)  # Pitch
                data.ctrl[2] = base_ctrl[2] + 0.25 * math.sin(0.6 * t)  # Elbow
                data.ctrl[3] = base_ctrl[3] + 0.35 * math.sin(1.0 * t)  # Wrist_Pitch
                data.ctrl[4] = base_ctrl[4] + 0.5 * math.sin(0.7 * t)   # Wrist_Roll
                data.ctrl[5] = 0.5 * (1.0 - math.cos(1.2 * t))          # Jaw

            mujoco.mj_step(model, data)
            viewer.sync()

            elapsed = time.time() - step_start
            sleep_time = model.opt.timestep - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)


if __name__ == "__main__":
    main()
