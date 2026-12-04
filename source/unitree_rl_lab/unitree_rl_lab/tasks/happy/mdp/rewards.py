"""Happy-mode rewards: track the eased reference, stand on both feet, keep knee / hip-roll torque in budget."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

from .observations import _ref
from .reference import _t

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def track_joint_pos_exp(
    env: ManagerBasedRLEnv, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """exp(-mean squared joint error / std^2) over the selected joints."""
    ref = _ref(env)
    q = _t(ref.robot.data.joint_pos)[:, asset_cfg.joint_ids]
    err = torch.mean(torch.square(ref.ref_joint_pos[:, asset_cfg.joint_ids] - q), dim=1)
    return torch.exp(-err / std**2)


def track_joint_vel_exp(
    env: ManagerBasedRLEnv, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    ref = _ref(env)
    dq = _t(ref.robot.data.joint_vel)[:, asset_cfg.joint_ids]
    err = torch.mean(torch.square(ref.ref_joint_vel[:, asset_cfg.joint_ids] - dq), dim=1)
    return torch.exp(-err / std**2)


def feet_off_ground(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, threshold: float = 5.0) -> torch.Tensor:
    """Number of feet without ground contact (Happy v0 has no steps or jumps: both feet stay down)."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    fz = torch.abs(_t(sensor.data.net_forces_w)[:, sensor_cfg.body_ids, 2])
    return torch.sum(fz < threshold, dim=1).float()


def feet_drift_xy(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Horizontal foot speed squared (stepping or sliding); pushes may still need a step, so keep the weight small."""
    asset = env.scene[asset_cfg.name]
    v = _t(asset.data.body_lin_vel_w)[:, asset_cfg.body_ids, :2]
    return torch.sum(torch.sum(torch.square(v), dim=2), dim=1)


def torque_over_budget(
    env: ManagerBasedRLEnv, budget_nm: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Sum of squared torque above the budget (|tau| - budget)_+^2 on the selected joints.

    George's knees reached 132-141 Nm under hand pushes (16 + 23 Nov, limit 139); the budget keeps training below it.
    """
    asset = env.scene[asset_cfg.name]
    tau = torch.abs(_t(asset.data.applied_torque)[:, asset_cfg.joint_ids])
    return torch.sum(torch.square(torch.clamp(tau - budget_nm, min=0.0)), dim=1)


def base_lin_vel_xy_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Stay in place (Happy v0 does not walk)."""
    asset = env.scene[asset_cfg.name]
    return torch.sum(torch.square(_t(asset.data.root_lin_vel_b)[:, :2]), dim=1)
