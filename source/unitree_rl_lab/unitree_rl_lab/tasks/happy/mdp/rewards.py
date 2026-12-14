"""Happy-mode rewards: track the eased reference, stand on both feet, keep knee / hip-roll torque in budget."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

from .events import recovery_mask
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


# -- round 3 (2026-12-12): the feet-planted and stay-in-place terms pause for window_s after a push (events.py), so the
# policy may take a catch step. Leg tracking pays full reward in that window: no gradient pulls the legs back mid-step.


def feet_off_ground_unless_recovering(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, window_s: float, threshold: float = 5.0
) -> torch.Tensor:
    return feet_off_ground(env, sensor_cfg, threshold) * (~recovery_mask(env, window_s)).float()


def feet_drift_xy_unless_recovering(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, window_s: float) -> torch.Tensor:
    return feet_drift_xy(env, asset_cfg) * (~recovery_mask(env, window_s)).float()


def base_lin_vel_xy_l2_unless_recovering(
    env: ManagerBasedRLEnv, window_s: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    return base_lin_vel_xy_l2(env, asset_cfg) * (~recovery_mask(env, window_s)).float()


# -- round 5 (2026-12-13): round 4 caught every push but stood with 32-39 Nm on both hip rolls (idle limit 30 Nm) and
# reached 113 Nm on a knee in the 10 min clip chain: a flat 80 / 100 Nm budget costs nothing below it. Outside the
# catch window the budget drops to the calm value and leg effort costs tau^2.


def torque_over_budget_unless_recovering(
    env: ManagerBasedRLEnv,
    budget_nm: float,
    budget_recovering_nm: float,
    window_s: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """(|tau| - budget)_+^2 summed over the joints; budget_nm normally, budget_recovering_nm for window_s after a push."""
    asset = env.scene[asset_cfg.name]
    tau = torch.abs(_t(asset.data.applied_torque)[:, asset_cfg.joint_ids])
    calm = torch.full((tau.shape[0], 1), budget_nm, device=tau.device, dtype=tau.dtype)
    budget = torch.where(recovery_mask(env, window_s).unsqueeze(1), torch.full_like(calm, budget_recovering_nm), calm)
    return torch.sum(torch.square(torch.clamp(tau - budget, min=0.0)), dim=1)


def joint_torque_l2_unless_recovering(
    env: ManagerBasedRLEnv, window_s: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Sum of tau^2 on the selected joints, 0 for window_s after a push."""
    asset = env.scene[asset_cfg.name]
    tau = _t(asset.data.applied_torque)[:, asset_cfg.joint_ids]
    return torch.sum(torch.square(tau), dim=1) * (~recovery_mask(env, window_s)).float()


# -- round 6 (2026-12-13): every round-5 MuJoCo chain (16 seeds, 600 s) fell at 79-244 s after the left ankle-roll
# target sat past its joint limit for 400-1600 steps; single gestures and idle had none. Training episodes were 30 s,
# so the creep never showed. The joint stop holds the robot for free in the actuator torque terms; this charges the
# target's excess past the limit instead.


def target_past_limit_unless_recovering(
    env: ManagerBasedRLEnv,
    window_s: float,
    action_name: str = "JointPositionAction",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Sum over the selected joints of how far the joint position target lies past the joint limit (rad, L1);
    0 for window_s after a push (catch steps may need the stops)."""
    term = env.action_manager.get_term(action_name)
    asset = env.scene[asset_cfg.name]
    lim = _t(asset.data.joint_pos_limits)  # [N, J, 2] articulation order
    tgt = term.processed_actions  # the target before the action delay, in the term's joint order
    if isinstance(term._joint_ids, slice):
        full = tgt
    else:
        full = lim[..., 0].clone()
        full[:, term._joint_ids] = tgt
    t = full[:, asset_cfg.joint_ids]
    lo, hi = lim[:, asset_cfg.joint_ids, 0], lim[:, asset_cfg.joint_ids, 1]
    excess = torch.clamp(lo - t, min=0.0) + torch.clamp(t - hi, min=0.0)
    return torch.sum(excess, dim=1) * (~recovery_mask(env, window_s)).float()


def track_joint_pos_exp_unless_recovering(
    env: ManagerBasedRLEnv, std: float, window_s: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    r = track_joint_pos_exp(env, std, asset_cfg)
    return torch.where(recovery_mask(env, window_s), torch.ones_like(r), r)
