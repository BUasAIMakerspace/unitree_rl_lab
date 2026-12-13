"""Happy round 3 (2026-12-12): pushes in the robot's heading frame, and the recovery window that lets it step after one.

The MuJoCo acceptance test (scripts/mujoco/happy_mujoco.py) found that 2B falls from every forward push, even at
0.5 m/s. Training pushed only up to 0.4 m/s, and the feet-planted penalties forbade the catch step that Jason's
episodic policy uses to survive 1.0 m/s. push_in_heading_frame draws the push direction relative to the robot's
heading, with a share aimed forward, and records the global step of each push. The *_unless_recovering rewards
(rewards.py) drop the feet-planted and stay-in-place terms for window_s after a push.

The two helpers at the top are plain torch, so tests/test_contract_cpu.py checks them without Isaac Lab.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

_PUSH_STEP_ATTR = "_happy_push_step"
_NEVER = -(10**9)


def sample_push_xy(
    heading: torch.Tensor,
    speed_max: float,
    min_share: float = 0.3,
    forward_share: float = 0.3,
    forward_cone: float = 0.5,
    generator: torch.Generator | None = None,
    side_share: float = 0.0,
    side_cone: float = 0.5,
) -> torch.Tensor:
    """World-frame push velocities (n, 2) for robots with yaw `heading` (n,).

    Speed ~ U(min_share * speed_max, speed_max). Direction in the heading frame: with probability forward_share inside
    +-forward_cone rad of straight ahead (+x), with probability side_share inside +-side_cone rad of left or right
    (+-pi/2, each half of it), else uniform over the circle.
    """
    n = heading.shape[0]
    dev = heading.device
    u = torch.rand(4, n, device=dev, generator=generator)
    speed = speed_max * (min_share + (1.0 - min_share) * u[0])
    w = 2.0 * u[2] - 1.0
    side = torch.where(u[3] < 0.5, 0.5 * math.pi, -0.5 * math.pi) + w * side_cone
    ang = torch.where(u[1] < forward_share + side_share, side, w * math.pi)
    ang = torch.where(u[1] < forward_share, w * forward_cone, ang)
    ang = ang + heading
    return torch.stack((speed * torch.cos(ang), speed * torch.sin(ang)), dim=1)


def recovering(step_now: int, push_step: torch.Tensor, window_steps: int) -> torch.Tensor:
    """True where the last push happened less than window_steps policy steps ago."""
    return (step_now - push_step) < window_steps


def push_in_heading_frame(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | slice,
    speed_max: float,
    min_share: float = 0.3,
    forward_share: float = 0.3,
    forward_cone: float = 0.5,
    asset_name: str = "robot",
    side_share: float = 0.0,
    side_cone: float = 0.5,
):
    """Interval event: add a horizontal velocity to the root (as Isaac Lab's push_by_setting_velocity), direction from
    sample_push_xy. speed_max is set by curriculums.dr_ramp. Records env.common_step_counter per pushed env."""
    asset = env.scene[asset_name]
    if isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=asset.device)
    if len(env_ids) == 0 or speed_max <= 0.0:
        return
    vel_w = asset.data.root_vel_w.torch[env_ids].clone()
    heading = asset.data.heading_w.torch[env_ids]
    vel_w[:, :2] += sample_push_xy(
        heading, speed_max, min_share, forward_share, forward_cone, side_share=side_share, side_cone=side_cone
    )
    asset.write_root_velocity_to_sim_index(root_velocity=vel_w, env_ids=env_ids)
    push_step = push_steps(env)
    push_step[env_ids] = int(env.common_step_counter)


def push_steps(env) -> torch.Tensor:
    """Per-env global step of the last push (_NEVER before the first one)."""
    buf = getattr(env, _PUSH_STEP_ATTR, None)
    if buf is None:
        buf = torch.full((env.num_envs,), _NEVER, dtype=torch.long, device=env.device)
        setattr(env, _PUSH_STEP_ATTR, buf)
    return buf


def recovery_mask(env, window_s: float) -> torch.Tensor:
    """True for envs pushed less than window_s ago (policy steps of env.step_dt)."""
    return recovering(int(env.common_step_counter), push_steps(env), max(1, round(window_s / env.step_dt)))
