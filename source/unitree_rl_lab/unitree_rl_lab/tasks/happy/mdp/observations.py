"""Episodic observation terms with the names g1_ctrl registers (observations.h / State_RLBase.cpp).

No params on purpose: export_deploy_cfg copies term params into deploy.yaml, and the deploy terms take none.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .reference import HappyReferenceCommand, _t

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

COMMAND_NAME = "reference"


def _ref(env: ManagerBasedRLEnv) -> HappyReferenceCommand:
    return env.command_manager.get_term(COMMAND_NAME)


def clip_phase(env: ManagerBasedRLEnv) -> torch.Tensor:
    return _ref(env).clip_phase


def clip_selection(env: ManagerBasedRLEnv) -> torch.Tensor:
    return _ref(env).clip_selection.clone()


def ease_out_phase(env: ManagerBasedRLEnv) -> torch.Tensor:
    return _ref(env).ease_out_phase


def reference_pose(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Eased reference minus measured joint position (articulation order = policy order)."""
    ref = _ref(env)
    return ref.ref_joint_pos - _t(ref.robot.data.joint_pos)


def reference_joint_vel(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Critic only: the reference's joint velocity."""
    return _ref(env).ref_joint_vel
