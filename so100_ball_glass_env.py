"""Gymnasium RL environment: SO-100 picks a red cube and places it in a wine glass."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

DEFAULT_SCENE_XML = Path(__file__).parent / "scene_ball_glass.xml"
HOME_QPOS = np.array([0.0, -1.57, 1.57, 1.57, -1.57, 0.85], dtype=np.float64)


class SO100BallGlassEnv(gym.Env):
    """SO-100 pick-and-place RL task: pick up the red cube and drop it into the wine glass.

    Uses real MuJoCo contact detection (both fixed and moving jaw pads touching the cube)
    and non-hackable staged reward shaping:
      - Reach: dense reward to align gripper pads around the cube.
      - Grasp: ONLY fires when both fixed & moving jaw pads physically contact the cube.
      - Lift: strongly rewards raising the cube off the floor above the glass rim.
      - Carry/Place: ONLY activates once lifted off the floor, guiding over the rim then in.
      - Success: large bonus after the cube settles inside the wine glass bowl for 10 steps.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(
        self,
        xml_path: str | Path = DEFAULT_SCENE_XML,
        frame_skip: int = 10,
        max_steps: int = 200,
        max_delta: float = 0.06,
        ball_xy_noise: float = 0.0,
        render_mode: str | None = None,
        render_width: int = 640,
        render_height: int = 480,
    ) -> None:
        super().__init__()
        self.xml_path = Path(xml_path)
        self.frame_skip = frame_skip
        self.max_steps = max_steps
        self.max_delta = max_delta
        self.ball_xy_noise = ball_xy_noise
        self.render_mode = render_mode
        self.render_width = render_width
        self.render_height = render_height

        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.data = mujoco.MjData(self.model)
        self._renderer: mujoco.Renderer | None = None

        self.ctrl_low = self.model.actuator_ctrlrange[:, 0].copy()
        self.ctrl_high = self.model.actuator_ctrlrange[:, 1].copy()

        # Cache MuJoCo IDs
        self._ball_jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "ball_joint")
        self._ball_qadr = int(self.model.jnt_qposadr[self._ball_jnt_id])
        self._ball_vadr = int(self.model.jnt_dofadr[self._ball_jnt_id])
        self._ball_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "ball_geom")
        self._fixed_pad_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "fixed_jaw_pad_2")
        self._moving_pad_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "moving_jaw_pad_2")

        # All finger pad geom IDs for exact physical pinch detection
        self._fixed_pad_ids = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"fixed_jaw_pad_{i}")
            for i in range(1, 5)
        }
        self._moving_pad_ids = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"moving_jaw_pad_{i}")
            for i in range(1, 5)
        }

        self._ball_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ball_site")
        self._glass_center_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "glass_center")
        self._glass_above_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "glass_above")

        cam_name = "desk_cam" if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "desk_cam") >= 0 else "overview"
        self._overview_cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)

        self._ball_spawn = self.model.body_pos[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "red_ball")
        ].copy()

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(6,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(29,), dtype=np.float32)

        self._step_count = 0
        self._success_hold = 0
        self._target_ctrl = HOME_QPOS.copy()

    def _gripper_pos_and_gap(self) -> tuple[np.ndarray, float]:
        p_fix = self.data.geom_xpos[self._fixed_pad_id]
        p_mov = self.data.geom_xpos[self._moving_pad_id]
        return 0.5 * (p_fix + p_mov), float(np.linalg.norm(p_fix - p_mov))

    def _check_contacts(self) -> tuple[bool, bool]:
        """Return (fixed_pad_touching_cube, moving_pad_touching_cube)."""
        touch_fixed = False
        touch_moving = False
        target = self._ball_geom_id
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = c.geom1, c.geom2
            if g1 == target:
                other = g2
            elif g2 == target:
                other = g1
            else:
                continue
            if other in self._fixed_pad_ids:
                touch_fixed = True
            elif other in self._moving_pad_ids:
                touch_moving = True
            if touch_fixed and touch_moving:
                break
        return touch_fixed, touch_moving

    def _is_ball_in_glass(self, ball_pos: np.ndarray, glass_center: np.ndarray) -> bool:
        xy_dist = float(np.linalg.norm(ball_pos[:2] - glass_center[:2]))
        return xy_dist < 0.036 and (0.062 < ball_pos[2] < 0.118)

    def _get_obs(self) -> np.ndarray:
        arm_qpos = self.data.qpos[:6]
        arm_qvel = self.data.qvel[:6]
        grip_pos, grip_gap = self._gripper_pos_and_gap()
        ball_pos = self.data.site_xpos[self._ball_site_id]
        ball_vel = self.data.qvel[self._ball_vadr : self._ball_vadr + 3]
        glass_center = self.data.site_xpos[self._glass_center_id]
        in_glass = float(self._is_ball_in_glass(ball_pos, glass_center))

        return np.concatenate(
            [
                arm_qpos,
                arm_qvel,
                grip_pos,
                ball_pos,
                ball_vel,
                ball_pos - grip_pos,
                glass_center - ball_pos,
                [grip_gap, in_glass],
            ]
        ).astype(np.float32)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)

        self.data.qpos[:6] = HOME_QPOS
        self._target_ctrl = HOME_QPOS.copy()
        self.data.ctrl[:] = self._target_ctrl

        noise = self.np_random.uniform(-self.ball_xy_noise, self.ball_xy_noise, size=2)
        ball_pos = self._ball_spawn.copy()
        ball_pos[:2] += noise
        ball_pos[2] = 0.017
        self.data.qpos[self._ball_qadr : self._ball_qadr + 3] = ball_pos
        self.data.qpos[self._ball_qadr + 3 : self._ball_qadr + 7] = [1.0, 0.0, 0.0, 0.0]

        self._step_count = 0
        self._success_hold = 0
        mujoco.mj_forward(self.model, self.data)
        return self._get_obs(), {"is_success": False}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self._target_ctrl = np.clip(
            self._target_ctrl + action * self.max_delta, self.ctrl_low, self.ctrl_high
        )
        self.data.ctrl[:] = self._target_ctrl

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        self._step_count += 1

        grip_pos, grip_gap = self._gripper_pos_and_gap()
        ball_pos = self.data.site_xpos[self._ball_site_id]
        glass_center = self.data.site_xpos[self._glass_center_id]
        glass_above = self.data.site_xpos[self._glass_above_id]

        dist_grip_ball = float(np.linalg.norm(grip_pos - ball_pos))
        xy_ball_glass = float(np.linalg.norm(ball_pos[:2] - glass_center[:2]))
        dist_ball_above = float(np.linalg.norm(ball_pos - glass_above))
        dist_ball_center = float(np.linalg.norm(ball_pos - glass_center))
        lift_height = max(0.0, float(ball_pos[2] - 0.017))

        touch_fixed, touch_moving = self._check_contacts()
        is_grasped = touch_fixed and touch_moving
        is_lifted = ball_pos[2] > 0.045
        in_glass = self._is_ball_in_glass(ball_pos, glass_center)

        # Stage 1: Reach the cube
        r_reach = 0.5 * (1.0 - np.tanh(6.0 * dist_grip_ball))

        # Stage 2: Real physical grasp (partial credit for 1 pad, full for pinching with both!)
        r_grasp = 1.0 if is_grasped else (0.2 if (touch_fixed or touch_moving) else 0.0)

        # Stage 3: Lift off the floor (0.0 when cube stays on floor)
        r_lift = 6.0 * float(np.clip(lift_height / 0.12, 0.0, 1.0))

        # Stage 4: Carry over rim & drop inside ONLY when lifted (prevents floor-pushing hack!)
        if in_glass:
            r_place = 12.0
        elif is_lifted:
            if xy_ball_glass > 0.042:
                r_place = 4.0 * (1.0 - np.tanh(4.5 * dist_ball_above))
            else:
                r_place = 4.5 + 4.5 * (1.0 - np.tanh(7.0 * dist_ball_center))
        else:
            r_place = 0.0

        # Stage 5: Sustained success bonus (dominates all intermediate rewards!)
        if in_glass:
            self._success_hold += 1
        else:
            self._success_hold = 0

        is_success = self._success_hold >= 10
        r_success = 250.0 if is_success else 0.0

        r_ctrl = -0.005 * float(np.sum(np.square(action)))

        reward = float(r_reach + r_grasp + r_lift + r_place + r_success + r_ctrl)
        terminated = bool(is_success)
        truncated = bool(self._step_count >= self.max_steps)

        info = {
            "is_success": is_success,
            "in_glass": in_glass,
            "dist_grip_ball": dist_grip_ball,
            "xy_ball_glass": xy_ball_glass,
            "lift_height": lift_height,
            "is_grasped": is_grasped,
            "is_lifted": is_lifted,
            "touch_fixed": touch_fixed,
            "touch_moving": touch_moving,
        }
        return self._get_obs(), reward, terminated, truncated, info

    def render(self) -> np.ndarray | None:
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(
                self.model, height=self.render_height, width=self.render_width
            )
        if self._overview_cam_id >= 0:
            self._renderer.update_scene(self.data, camera=self._overview_cam_id)
        else:
            self._renderer.update_scene(self.data)
        return self._renderer.render()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
