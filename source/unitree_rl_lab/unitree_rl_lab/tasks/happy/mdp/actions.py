"""Joint position action with a per-episode action delay of 0..max_delay_ms (sim only; the deploy has the real one).

Same idea as Dean's DelayedJointPositionAction (g1-stairs) and g1-training's delayed_action.py: after a new policy
action, the previous targets stay in force for the first k physics substeps, k drawn per episode. k may be longer
than one policy step (40 ms = 8 substeps at 5 ms, decimation 4), so the last few processed targets are kept.
On reset the history is filled with the default-pose target. Exported to deploy.yaml as a plain JointPositionAction.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class DelayedJointPositionAction(JointPositionAction):
    cfg: DelayedJointPositionActionCfg

    def __init__(self, cfg: DelayedJointPositionActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._decimation = env.cfg.decimation
        physics_dt = env.cfg.sim.dt
        self._max_k = int(round(cfg.max_delay_ms / 1000.0 / physics_dt))
        hist = self._max_k // self._decimation + 2
        offset = self._offset if isinstance(self._offset, torch.Tensor) else torch.full_like(self._raw_actions, self._offset)
        self._default_target = offset.clone()
        self._hist = self._default_target.unsqueeze(0).repeat(hist, 1, 1)  # [H, N, J], 0 = newest
        self._delay_k = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._substep = 0
        self._env_idx = torch.arange(self.num_envs, device=self.device)
        # 0..1, set by curriculums.dr_ramp (the delay grows with training); 1.0 = the full 0..max_delay_ms
        self.delay_scale = 1.0

    def process_actions(self, actions: torch.Tensor):
        super().process_actions(actions)
        self._hist = torch.roll(self._hist, 1, dims=0)
        self._hist[0] = self._processed_actions
        self._substep = 0

    def apply_actions(self):
        # substep s of this policy step; a delay of k substeps means the target posted k substeps ago
        back = torch.clamp((self._delay_k - self._substep + self._decimation - 1) // self._decimation, min=0)
        back = torch.clamp(back, max=self._hist.shape[0] - 1)
        target = self._hist[back, self._env_idx]
        self._asset.set_joint_position_target_index(target=target, joint_ids=self._joint_ids)
        self._substep += 1

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            env_ids = slice(None)
        self._hist[:, env_ids] = self._default_target[env_ids]
        n = self.num_envs if isinstance(env_ids, slice) else len(env_ids)
        k = int(round(self._max_k * self.delay_scale))
        self._delay_k[env_ids] = torch.randint(0, k + 1, (n,), device=self.device)


@configclass
class DelayedJointPositionActionCfg(JointPositionActionCfg):
    class_type: type = DelayedJointPositionAction
    max_delay_ms: float = 40.0
