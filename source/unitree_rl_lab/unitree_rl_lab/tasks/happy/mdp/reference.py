"""Happy-mode reference clips as a command term, matching g1_ctrl's episodic contract (Jason's Episodic-v15 deploy).

Deploy side (unitree_rl_lab deploy, State_RLBase.cpp + observations.h, branch velocity-episodic 832b8be), per clip:
    t          = clip time = (episode_length - 1) * step_dt, 0 on the first policy step
    end        = cancel_time if cancelled (back button) else dur
    ease_in    = clamp(t / ease_in_time, 0, 1)
    ease_out   = clamp(1 - (t - end) / ease_out_time, 0, 1)
    ref        = default + ease_in * ease_out * (clip(min(t, end) * 30 fps, linear) - default)
    clip_phase = min(min(t, end) / dur, 1)
    ease_out_phase = clamp((t - end) / (ease_out_time + hold_time), 0, 1)
    after end + ease_out_time + hold_time the FSM switches back to the Velocity policy.

Training reproduces that per clip and then starts the next clip at t = 0 in the same episode (a chain), which is
what George sees when the Velocity policy hands back to Happy for the next gesture. Episodes start at t = 0 from the
default pose, or (random_phase_prob) at a random clip time with the robot put on the eased reference.

Joint order: the clip file is in POLICY order (the deploy.yaml joint order). The term maps it to the articulation by
joint name, and the observations are returned in articulation order, so training must run where the articulation
order is the policy order (PhysX, as Jason's episodic v0; checked in __init__).
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import re

import numpy as np
import torch
import warp as wp
import yaml

from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

CLIP_FPS = 30.0

# deploy.yaml joint order (Isaac Lab PhysX order) = SDK index JOINT_IDS_MAP[i]
SDK_JOINT_NAMES = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]
JOINT_IDS_MAP = [0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10, 16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28]
POLICY_JOINT_NAMES = [SDK_JOINT_NAMES[i] for i in JOINT_IDS_MAP]


def _t(x) -> torch.Tensor:
    """Isaac Lab 3.0 data buffers (warp array / proxy) as a torch view."""
    return x.torch if hasattr(x, "torch") else wp.to_torch(x)


class HappyReferenceCommand(CommandTerm):
    cfg: HappyReferenceCommandCfg

    def __init__(self, cfg: HappyReferenceCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.robot: Articulation = env.scene[cfg.asset_name]
        self.step_dt = env.step_dt

        names = list(self.robot.joint_names)
        if cfg.require_policy_order and names != POLICY_JOINT_NAMES:
            raise RuntimeError(
                "HappyReferenceCommand: articulation joint order is not the deploy (policy) order; the episodic deploy "
                f"expects {POLICY_JOINT_NAMES}, got {names}. Train with the PhysX backend (as Jason's episodic v0)."
            )
        col = [POLICY_JOINT_NAMES.index(n) for n in names]  # articulation joint k <- clip column col[k]

        with open(cfg.clips_yaml) as f:
            meta = yaml.safe_load(f)
        self.clip_names = [c["name"] for c in meta["clips"]]
        self.ease_in_time = float(meta.get("ease_in_time", 1.0))
        self.ease_out_time = float(meta.get("ease_out_time", 1.0))
        self.hold_time = float(meta.get("hold_time", 1.0))
        self.tail = self.ease_out_time + self.hold_time

        raw = np.loadtxt(cfg.clips_csv, delimiter=",", ndmin=2)
        self.num_clips = len(self.clip_names)
        frames = [raw[raw[:, 0] == i, 1:][:, col] for i in range(self.num_clips)]
        if any(len(fr) == 0 for fr in frames):
            raise RuntimeError(f"HappyReferenceCommand: a clip in {cfg.clips_csv} has no frames")
        fmax = max(len(fr) for fr in frames)
        clips = np.stack([np.concatenate([fr, np.repeat(fr[-1:], fmax - len(fr), 0)]) for fr in frames])
        self.clips = torch.tensor(clips, dtype=torch.float, device=self.device)  # [C, F, J]
        self.last_frame = torch.tensor([len(fr) - 1 for fr in frames], dtype=torch.float, device=self.device)
        # duration in the deploy = frames / 30 (Jason's clip_durations; the C++ indexes frames by t * 30)
        self.durations = torch.tensor([len(fr) / CLIP_FPS for fr in frames], dtype=torch.float, device=self.device)

        w = torch.ones(self.num_clips, device=self.device)
        if cfg.idle_clip is not None:
            idle = self.clip_names.index(cfg.idle_clip)
            w[idle] = 0.0
            w = w / w.sum() * (1.0 - cfg.idle_prob)
            w[idle] = cfg.idle_prob
        self.clip_weights = w / w.sum()

        n = self.num_envs
        self.clip_id = torch.zeros(n, dtype=torch.long, device=self.device)
        self.t = torch.zeros(n, device=self.device)
        self.end = torch.ones(n, device=self.device)
        self.extra_hold = torch.zeros(n, device=self.device)
        self.default_joint_pos = _t(self.robot.data.default_joint_pos)
        if cfg.fixed_legs:
            # legs follow the default stand, not the actor's legs (variant Happy-*-Legs, 2026-12-09): the gesture is the
            # upper body; a deploy of such a policy needs the same legs in its reference_clips.csv (export_deploy_cfg)
            legs = [k for k, nm in enumerate(names) if re.search(r"_(hip|knee|ankle)_", nm)]
            self.clips[:, :, legs] = self.default_joint_pos[0, legs]
        self.ref_joint_pos = self.default_joint_pos.clone()
        self.ref_joint_vel = torch.zeros_like(self.ref_joint_pos)
        self._one_hot = torch.zeros(n, self.num_clips, device=self.device)

        self.metrics["joint_err"] = torch.zeros(n, device=self.device)
        self.metrics["clips_done"] = torch.zeros(n, device=self.device)
        # per-clip fall rate (round 2, 2026-12-10): which clips make the robot fall
        self._clip_starts = torch.zeros(self.num_clips, device=self.device)
        self._clip_falls = torch.zeros(self.num_clips, device=self.device)
        self._fall_rate: torch.Tensor | None = None  # last completed window

    # ---- contract quantities ----
    @property
    def command(self) -> torch.Tensor:
        return torch.cat([self.clip_phase, self.clip_selection, self.ease_out_phase, self.ref_joint_pos], dim=1)

    @property
    def dur(self) -> torch.Tensor:
        return self.durations[self.clip_id]

    @property
    def clip_phase(self) -> torch.Tensor:
        return torch.clamp(torch.minimum(self.t, self.end) / self.dur, max=1.0).unsqueeze(1)

    @property
    def clip_selection(self) -> torch.Tensor:
        self._one_hot.zero_()
        self._one_hot.scatter_(1, self.clip_id.unsqueeze(1), 1.0)
        return self._one_hot

    @property
    def ease_out_phase(self) -> torch.Tensor:
        return torch.clamp((self.t - self.end) / max(self.tail, 1e-6), 0.0, 1.0).unsqueeze(1)

    @property
    def in_gesture(self) -> torch.Tensor:
        """1 while the reference is away from the default pose (ease-in .. ease-out), 0 in the hold."""
        return (self.t < self.end + self.ease_out_time).float()

    # ---- sampling ----
    def _start_clips(self, env_ids: torch.Tensor, random_phase: bool):
        k = len(env_ids)
        self.clip_id[env_ids] = torch.multinomial(self.clip_weights, k, replacement=True)
        self._clip_starts.index_add_(0, self.clip_id[env_ids], torch.ones(k, device=self.device))
        dur = self.durations[self.clip_id[env_ids]]
        cancel = torch.rand(k, device=self.device) < self.cfg.cancel_prob
        cancel_t = 1.0 + torch.rand(k, device=self.device) * torch.clamp(dur - 1.0, min=0.0)
        self.end[env_ids] = torch.where(cancel, torch.minimum(cancel_t, dur), dur)
        self.extra_hold[env_ids] = torch.empty(k, device=self.device).uniform_(*self.cfg.extra_hold_range_s)
        self.t[env_ids] = 0.0
        if random_phase:
            rp = torch.rand(k, device=self.device) < self.cfg.random_phase_prob
            t0 = torch.rand(k, device=self.device) * (self.end[env_ids] + self.ease_out_time)
            self.t[env_ids] = torch.where(rp, t0, self.t[env_ids])

    def reset(self, env_ids: Sequence[int] | slice | None = None) -> dict[str, torch.Tensor]:
        """CommandTerm.reset + the per-clip fall rate, logged as Metrics/<term>/fall/<clip name>.

        A fall = an episode that ended terminated (not timed out) while that clip was playing. Rate = falls / starts of
        the clip over a window of clip_fall_window starts (all clips); before the first window ends, the running rate.
        The falls are counted before super().reset(), which resamples clip_id.
        """
        if self.cfg.clip_fall_window <= 0:
            return super().reset(env_ids)
        tm = getattr(self._env, "termination_manager", None)
        ids = torch.arange(self.num_envs, device=self.device)
        if env_ids is not None:
            ids = ids[env_ids] if isinstance(env_ids, slice) else torch.as_tensor(env_ids, device=self.device).long()
        if tm is not None and len(ids) > 0:
            self._clip_falls.index_add_(0, self.clip_id[ids], tm.terminated[ids].float())
            if self._clip_starts.sum() >= self.cfg.clip_fall_window:
                self._fall_rate = self._clip_falls / torch.clamp(self._clip_starts, min=1.0)
                self._clip_starts.zero_()
                self._clip_falls.zero_()
        extras = super().reset(env_ids)
        rate = self._fall_rate
        if rate is None:
            rate = self._clip_falls / torch.clamp(self._clip_starts, min=1.0)
        for i, name in enumerate(self.clip_names):
            extras[f"fall/{name}"] = rate[i]
        return extras

    def _resample_command(self, env_ids: Sequence[int] | slice):
        """Episode reset only (resampling_time_range is effectively infinite): new clip, robot on the reference."""
        # Isaac Lab 3.0 passes slice(None) for a reset of all envs (env.reset() at start; T11 run 4, 7 Dec)
        if isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if len(env_ids) == 0:
            return
        self._start_clips(env_ids, random_phase=True)
        ref = self._reference_ids(env_ids)
        started = self.t[env_ids] > 0.0
        if started.any():
            ids = env_ids[started]
            q = ref[started]
            q = q + torch.empty_like(q).uniform_(-self.cfg.reset_joint_noise, self.cfg.reset_joint_noise)
            lim = _t(self.robot.data.soft_joint_pos_limits)[ids]
            q = torch.clamp(q, lim[..., 0], lim[..., 1])
            self.robot.write_joint_position_to_sim_index(position=q, env_ids=ids)
            self.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q), env_ids=ids)
        self.ref_joint_pos[env_ids] = ref
        self.ref_joint_vel[env_ids] = 0.0

    def _reference_ids(self, env_ids: torch.Tensor) -> torch.Tensor:
        cid, t, end = self.clip_id[env_ids], self.t[env_ids], self.end[env_ids]
        pos = torch.minimum(torch.minimum(t, end) * CLIP_FPS, self.last_frame[cid])
        lo = pos.floor().long()
        hi = torch.minimum(lo + 1, self.last_frame[cid].long())
        f = (pos - lo.float()).unsqueeze(1)
        q = self.clips[cid, lo] * (1.0 - f) + self.clips[cid, hi] * f
        ease = (torch.clamp(t / self.ease_in_time, 0.0, 1.0) * torch.clamp(1.0 - (t - end) / self.ease_out_time, 0.0, 1.0))
        d = self.default_joint_pos[env_ids]
        return d + ease.unsqueeze(1) * (q - d)

    def _update_command(self):
        self.t += self.step_dt
        done = self.t >= self.end + self.tail + self.extra_hold
        if done.any():
            ids = done.nonzero().flatten()
            self.metrics["clips_done"][ids] += 1.0
            self._start_clips(ids, random_phase=False)
        all_ids = torch.arange(self.num_envs, device=self.device)
        ref = self._reference_ids(all_ids)
        self.ref_joint_vel = (ref - self.ref_joint_pos) / self.step_dt
        self.ref_joint_vel[done] = 0.0
        self.ref_joint_pos = ref

    def _update_metrics(self):
        q = _t(self.robot.data.joint_pos)
        self.metrics["joint_err"] = torch.sqrt(torch.mean(torch.square(self.ref_joint_pos - q), dim=1))

    # ---- deploy ----
    def episodic_deploy_cfg(self) -> dict:
        """The `episodic:` block of deploy.yaml (read by g1_ctrl's State_RLBase)."""
        return {
            "num_clips": self.num_clips,
            "clip_names": list(self.clip_names),
            "clip_durations": [float(d) for d in self.durations.cpu().tolist()],
            "ease_in_time": self.ease_in_time,
            "ease_out_time": self.ease_out_time,
            "hold_time": self.hold_time,
            "fixed_legs": bool(self.cfg.fixed_legs),  # informational; g1_ctrl reads only the keys above
        }

    def write_deploy_clips(self, path: str):
        """reference_clips.csv for g1_ctrl as the policy was trained on it: with fixed_legs, every leg column = the
        default stand (the deploy reads the file as is, so a plain copy would show the policy the clip's own legs).
        Policy order = articulation order here (require_policy_order)."""
        raw = np.loadtxt(self.cfg.clips_csv, delimiter=",", ndmin=2)
        if self.cfg.fixed_legs:
            d = self.default_joint_pos[0].detach().cpu().numpy()
            names = list(self.robot.joint_names)
            for k, nm in enumerate(POLICY_JOINT_NAMES):
                if re.search(r"_(hip|knee|ankle)_", nm):
                    raw[:, 1 + k] = d[names.index(nm)]
        np.savetxt(path, raw, delimiter=",", fmt="%.6f")


@configclass
class HappyReferenceCommandCfg(CommandTermCfg):
    class_type: type = HappyReferenceCommand
    asset_name: str = "robot"
    clips_csv: str = MISSING
    """reference_clips.csv (col 0 clip id, 29 joints policy order, 30 fps); copied next to deploy.yaml."""
    clips_yaml: str = MISSING
    """clips.yaml from build_happy_clips.py (names, ease times)."""
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)
    idle_clip: str | None = "happy_idle"
    idle_prob: float = 0.2
    random_phase_prob: float = 0.3
    """Share of episodes that start mid-clip with the robot on the eased reference."""
    cancel_prob: float = 0.1
    """Share of clips cut short like the deploy's cancel (back) button."""
    extra_hold_range_s: tuple[float, float] = (0.0, 2.0)
    """Standing on the default pose after the deploy's hold, before the next clip (the Velocity policy's turn)."""
    reset_joint_noise: float = 0.05
    fixed_legs: bool = False  # legs of every clip = the default stand (see HappyReferenceCommand.__init__)
    clip_fall_window: int = 25000
    """Clip starts per window of the per-clip fall rate (HappyReferenceCommand.reset); 0 = off."""
    require_policy_order: bool = True


HERE = os.path.dirname(os.path.abspath(__file__))
HAPPY_V0_DIR = os.path.join(os.path.dirname(HERE), "clips", "happy_v0")
