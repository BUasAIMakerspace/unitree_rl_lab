"""Push curriculum: widen the push velocity range when the robot survives its episodes.

Like Dean's DR ramp (g1-stairs dr_ramp.py): levels only go up, in fixed steps, and the gate window closes pass or fail
(counting on after a failed check kept early failures in the average and stalled his ramp, 2026-11-01).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import CurriculumTermCfg


class push_levels(ManagerTermBase):
    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.level = float(cfg.params["start"])
        self.window_resets = 0
        self.window_timeouts = 0
        self._apply(env, cfg.params["term_name"])

    def _apply(self, env: ManagerBasedRLEnv, term_name: str):
        term = env.event_manager.get_term_cfg(term_name)
        term.params["velocity_range"] = {"x": (-self.level, self.level), "y": (-self.level, self.level)}
        env.event_manager.set_term_cfg(term_name, term)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: Sequence[int] | slice | None,
        term_name: str,
        start: float,
        end: float,
        step: float,
        survive_threshold: float,
        window: int = 20000,
    ) -> torch.Tensor:
        # Isaac Lab 3.0 passes slice(None) for env.reset() of all envs at start: no episode ended, so nothing to count
        # (T11 run 4 crashed here with "object of type 'slice' has no len()", 7 Dec)
        if env_ids is not None and not isinstance(env_ids, slice) and len(env_ids) > 0:
            time_outs = env.termination_manager.time_outs[env_ids]
            self.window_resets += len(env_ids)
            self.window_timeouts += int(time_outs.sum().item())
            if self.window_resets >= window:
                if self.window_timeouts / self.window_resets >= survive_threshold and self.level < end:
                    self.level = min(end, self.level + step)
                    self._apply(env, term_name)
                self.window_resets = 0
                self.window_timeouts = 0
        return torch.tensor(self.level, device=env.device)
