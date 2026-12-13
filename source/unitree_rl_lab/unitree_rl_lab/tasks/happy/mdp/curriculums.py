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


class dr_ramp(ManagerTermBase):
    """Disturbances grow from 0 to full with training (variants Happy-*-Ramp, 2026-12-09; Dean's dr_ramp idea, but by
    step count, not a survival gate: run 1 of Happy v1 never timed out, so push_levels' 80 % gate never opened).

    scale s = min(1, env.common_step_counter / steps_full); every call sets the push velocity range to +-s*push_max,
    the torso force / torque ranges to +-s*force_max / +-s*torque_max and the action delay to 0..s*max_delay_ms
    (DelayedJointPositionAction.delay_scale, drawn per episode at reset). Returns s (logged as Curriculum/dr_ramp).
    """

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.scale = -1.0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: Sequence[int] | slice | None,
        steps_full: int,
        push_term: str = "push_robot",
        push_max: float = 0.5,
        force_term: str = "torso_force",
        force_max: float = 20.0,
        torque_max: float = 2.0,
        action_name: str = "JointPositionAction",
        delay_max: float = 1.0,
        push_start: float = 0.0,
        force_start: float = 0.0,
        torque_start: float = 0.0,
        delay_start: float = 0.0,
    ) -> torch.Tensor:
        # delay_max: share of the action term's max_delay_ms at s = 1 (Happy-*-Soft: 0.75 = 0..30 ms of 40, 2026-12-10)
        # *_start: the value at s = 0 (round 3 warm-starts from 2B, so its ramp begins at 2B's levels, 2026-12-12).
        # A push term with a speed_max param (events.push_in_heading_frame) gets the speed, others a velocity_range box.
        s = min(1.0, float(env.common_step_counter) / float(max(1, steps_full)))
        if abs(s - self.scale) >= 0.01 or (s == 1.0 and self.scale != 1.0):
            self.scale = s
            push = push_start + s * (push_max - push_start)
            force = force_start + s * (force_max - force_start)
            torque = torque_start + s * (torque_max - torque_start)
            names = env.event_manager.active_terms.get("interval", [])
            if push_term in names:
                t = env.event_manager.get_term_cfg(push_term)
                if "speed_max" in t.params:
                    t.params["speed_max"] = push
                else:
                    t.params["velocity_range"] = {"x": (-push, push), "y": (-push, push)}
                env.event_manager.set_term_cfg(push_term, t)
            if force_term in names:
                t = env.event_manager.get_term_cfg(force_term)
                t.params["force_range"] = (-force, force)
                t.params["torque_range"] = (-torque, torque)
                env.event_manager.set_term_cfg(force_term, t)
            term = env.action_manager.get_term(action_name)
            if hasattr(term, "delay_scale"):
                term.delay_scale = delay_start + s * (delay_max - delay_start)
        return torch.tensor(s, device=env.device)
