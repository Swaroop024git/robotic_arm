"""Open the interactive MuJoCo viewer inside your recreated room with the SO-100 arm."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import mujoco.viewer
import numpy as np

SCENE_XML = Path(__file__).parent / "room_scene.xml"
HOME_QPOS = np.array([0.0, -1.57, 1.57, 1.57, -1.57, 0.8], dtype=np.float64)


def set_home(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    data.qpos[:6] = HOME_QPOS
    data.ctrl[:] = HOME_QPOS
    mujoco.mj_forward(model, data)


def render_views(model: mujoco.MjModel, data: mujoco.MjData, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    renderer = mujoco.Renderer(model, height=480, width=640)
    cams = ["cam_from_door", "cam_from_window", "cam_bed_wall", "desk_cam"]
    for cam in cams:
        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam)
        renderer.update_scene(data, camera=cam_id)
        out = out_dir / f"{cam}.png"
        imageio.imwrite(out, renderer.render())
        print(f"Saved {out}")
    renderer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="View your MuJoCo room with SO-100 on the desk.")
    parser.add_argument("--render-only", action="store_true", help="Render PNG previews headlessly.")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).parent / "room_previews")
    args = parser.parse_args()

    if args.render_only and not os.environ.get("DISPLAY"):
        os.environ["MUJOCO_GL"] = "egl"

    model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    data = mujoco.MjData(model)
    set_home(model, data)

    if args.render_only:
        render_views(model, data, args.out_dir)
        return

    print("Controls: Left-drag = orbit, Right-drag = pan, Scroll = zoom, [ / ] = switch camera, Esc = quit.")
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            t0 = time.time()
            mujoco.mj_step(model, data)
            viewer.sync()
            dt = model.opt.timestep - (time.time() - t0)
            if dt > 0:
                time.sleep(dt)


if __name__ == "__main__":
    main()
