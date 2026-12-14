"""Happy-mode acceptance in MuJoCo (SPEC_happy_mode.md "Acceptance in MuJoCo"), stage 1: Python sim2sim, no g1_ctrl/DDS.

Runs a Happy policy the way g1_ctrl's episodic deploy feeds it (deploy/include/isaaclab/... + robots/g1_29dof/src/
State_RLBase.cpp, branch velocity-episodic 832b8be): the observation terms, scales and history of deploy.yaml, the
reference of reference_clips.csv (clip id + 29 joints, POLICY order, 30 fps) with the same ease-in / ease-out / hold,
actions = raw * scale + offset as joint position targets. The robot is George's MJCF (unitree_mujoco, g1_mjcf/ here).

Physics: 2 ms steps, motor PD at every step (500 Hz, as the robot's lowcmd), tau = kp (q* - q) - kd dq clipped to the
MJCF motor range, policy every 20 ms. A delay of d ms = a new target reaches the motors d ms after the policy posted
it (the training's DelayedJointPositionAction). Clips are chained as in training (HappyReferenceCommand): each clip
starts at t = 0, the observation history runs on; after end + ease-out + hold (+ extra_hold) the next clip starts.

Scenarios (the spec's four checks, at each delay in --delays):
  idle    happy_idle chained for --idle-s seconds: no fall, pelvis drift < 0.3 m, leg torque < 30 Nm
  gesture per clip: idle (cut at 3 s) -> clip -> idle -> clip -> idle -> clip -> idle: no fall, no target past a
          joint limit, knee torque < 110 Nm, tracking RMS of the clip's 5 most active joints <= 0.05 rad
  push    per clip x speed x direction (front/back/left/right, robot frame): the clip once, a base velocity kick of
          that speed halfway through the clip, then the hold: pass = survive >= 0.8 m/s everywhere at 40 ms
  chain   --chain-s seconds of random clips (idle 20 %, as training) at the largest delay: no fall; reports sum tau^2

A fall = pelvis below 0.5 m or tilt above 0.8 rad (the training's terminations).

Usage:
  python happy_mujoco.py --policy-dir <run dir with params/deploy.yaml, params/reference_clips.csv, exported/policy.onnx>
      [--clips <reference_clips.csv>] [--fixed-legs auto|on|off] [--delays 0,20,40] [--scenarios idle,gesture,push,chain]
      [--workers N] --out <dir>
Writes <out>/mujoco_eval.json (every run) and <out>/mujoco_summary.txt (the acceptance table); prints [mujoco] lines.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from collections import deque

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MJCF = os.path.join(HERE, "g1_mjcf", "scene_29dof.xml")

# deploy.yaml joint order (policy order) = SDK index JOINT_IDS_MAP[i]; same tables as tasks/happy/mdp/reference.py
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
CLIP_FPS = 30.0
PHYS_DT = 0.002
FALL_HEIGHT = 0.5
FALL_TILT = 0.8
IDLE_CUT_S = 3.0      # idle between gestures in the gesture scenario: cancelled at 3 s, as the deploy's cancel
EXTRA_HOLD_S = 0.5    # standing on the default pose after the hold, before the next clip (training: 0..2 s)
PUSH_DIRS = {"front": (1.0, 0.0), "back": (-1.0, 0.0), "left": (0.0, 1.0), "right": (0.0, -1.0)}

# acceptance limits (SPEC_happy_mode.md)
IDLE_DRIFT_M = 0.3
IDLE_LEG_TAU = 30.0
KNEE_TAU = 110.0
TRACK_RMS = 0.05
PUSH_PASS_SPEED = 0.8


def _yaml_load(path: str) -> dict:
    """deploy.yaml / env.yaml carry python tags (slices) from Isaac Lab's dump: read them as None."""
    class Loader(yaml.SafeLoader):
        pass
    Loader.add_multi_constructor("tag:yaml.org,2002:python/", lambda loader, suffix, node: None)
    with open(path) as f:
        return yaml.load(f, Loader=Loader)


def _fixed_legs_from_env_yaml(policy_dir: str) -> bool:
    p = os.path.join(policy_dir, "params", "env.yaml")
    if not os.path.exists(p):
        return False
    env = _yaml_load(p)
    try:
        return bool(env["commands"]["reference"]["fixed_legs"])
    except (KeyError, TypeError):
        return False


class Contract:
    """deploy.yaml + reference_clips.csv, as g1_ctrl's State_RLBase reads them."""

    def __init__(self, policy_dir: str, clips_csv: str | None, fixed_legs: str):
        d = _yaml_load(os.path.join(policy_dir, "params", "deploy.yaml"))
        self.step_dt = float(d["step_dt"])
        self.joint_ids_map = list(d["joint_ids_map"])
        self.policy_names = [SDK_JOINT_NAMES[i] for i in self.joint_ids_map]
        # stiffness / damping are in SDK (motor) order (export_deploy_cfg, articulation.h "sdk order"); everything else
        # here is in policy order
        self.kp = np.array(d["stiffness"], dtype=np.float64)[self.joint_ids_map]
        self.kd = np.array(d["damping"], dtype=np.float64)[self.joint_ids_map]
        self.default = np.array(d["default_joint_pos"], dtype=np.float64)
        act = d["actions"]["JointPositionAction"]
        self.act_scale = np.array(act["scale"], dtype=np.float32)
        self.act_offset = np.array(act["offset"], dtype=np.float32)
        self.act_clip = None if act.get("clip") is None else np.array(act["clip"], dtype=np.float32)
        self.obs_terms = []  # (name, scale or None, clip or None, history)
        for name, t in d["observations"].items():
            if not isinstance(t, dict):
                continue
            sc = t.get("scale")
            cl = t.get("clip")
            self.obs_terms.append((name, None if sc is None else np.array(sc, dtype=np.float32),
                                   None if cl is None else tuple(cl), int(t.get("history_length", 1))))
        ep = d["episodic"]
        self.num_clips = int(ep["num_clips"])
        self.clip_names = list(ep.get("clip_names") or [str(i) for i in range(self.num_clips)])
        self.durations = [float(x) for x in ep["clip_durations"]]
        self.ease_in = float(ep.get("ease_in_time", 1.0))
        self.ease_out = float(ep["ease_out_time"])
        self.hold = float(ep["hold_time"])

        csv = clips_csv or os.path.join(policy_dir, "params", "reference_clips.csv")
        raw = np.loadtxt(csv, delimiter=",", ndmin=2)
        self.clips = []
        for i in range(self.num_clips):
            fr = raw[np.round(raw[:, 0]).astype(int) == i, 1:]
            if len(fr) == 0:
                raise RuntimeError(f"{csv}: clip {i} has no frames (g1_ctrl exits on this too)")
            self.clips.append(fr.astype(np.float64))
        self.fixed_legs = {"on": True, "off": False}.get(fixed_legs, None)
        if self.fixed_legs is None:
            self.fixed_legs = _fixed_legs_from_env_yaml(policy_dir)
        if self.fixed_legs:
            legs = [k for k, n in enumerate(self.policy_names) if any(s in n for s in ("_hip_", "_knee_", "_ankle_"))]
            for c in self.clips:
                c[:, legs] = self.default[legs]
        self.idle = self.clip_names.index("happy_idle") if "happy_idle" in self.clip_names else 0


class Sim:
    """One MuJoCo robot + one ONNX policy + the episodic state of g1_ctrl."""

    def __init__(self, contract: Contract, mjcf: str, onnx_path: str):
        import mujoco
        import onnxruntime as ort
        self.mj = mujoco
        self.c = contract
        self.model = mujoco.MjModel.from_xml_path(mjcf)
        self.model.opt.timestep = PHYS_DT
        self.data = mujoco.MjData(self.model)
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(onnx_path, sess_options=so, providers=["CPUExecutionProvider"])
        self.in_name = self.sess.get_inputs()[0].name
        m = self.model
        self.qadr = np.zeros(29, dtype=int)
        self.vadr = np.zeros(29, dtype=int)
        self.act = np.zeros(29, dtype=int)
        self.lo = np.zeros(29)
        self.hi = np.zeros(29)
        self.tau_lim = np.zeros(29)
        jnt_to_act = {int(m.actuator_trnid[a, 0]): a for a in range(m.nu)}
        for i, n in enumerate(contract.policy_names):
            j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
            if j < 0:
                raise RuntimeError(f"MJCF has no joint {n}")
            self.qadr[i] = m.jnt_qposadr[j]
            self.vadr[i] = m.jnt_dofadr[j]
            self.act[i] = jnt_to_act[j]
            self.lo[i], self.hi[i] = m.jnt_range[j]
            self.tau_lim[i] = m.actuator_ctrlrange[self.act[i], 1]
        self.knee = [i for i, n in enumerate(contract.policy_names) if "knee" in n]
        self.legs = [i for i, n in enumerate(contract.policy_names) if any(s in n for s in ("_hip_", "_knee_", "_ankle_"))]
        self.substeps = int(round(contract.step_dt / PHYS_DT))

    # ---- state ----
    def q(self):
        return self.data.qpos[self.qadr]

    def dq(self):
        return self.data.qvel[self.vadr]

    def gravity_b(self):
        w, x, y, z = self.data.qpos[3:7]
        r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        return r.T @ np.array([0.0, 0.0, -1.0])

    def yaw(self):
        w, x, y, z = self.data.qpos[3:7]
        return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    # ---- episodic reference (State_RLBase.cpp reference_pose) ----
    def reference(self, clip: int, t: float, end: float) -> np.ndarray:
        c = self.c
        fr = c.clips[clip]
        last = len(fr) - 1
        pos = min(min(t, end) * CLIP_FPS, float(last))
        lo = int(pos)
        hi = min(lo + 1, last)
        f = pos - lo
        ref = fr[lo] * (1.0 - f) + fr[hi] * f
        ease = min(max(t / c.ease_in, 0.0), 1.0) * min(max(1.0 - (t - end) / c.ease_out, 0.0), 1.0)
        return c.default + ease * (ref - c.default)

    def term(self, name: str, clip: int, t: float, end: float, last_action: np.ndarray) -> np.ndarray:
        c = self.c
        if name == "base_ang_vel":
            return self.data.qvel[3:6].copy()  # free joint: angular velocity in the pelvis frame (the IMU's gyro)
        if name == "projected_gravity":
            return self.gravity_b()
        if name == "joint_pos_rel":
            return self.q() - c.default
        if name == "joint_vel_rel":
            return self.dq().copy()
        if name == "last_action":
            return last_action.astype(np.float64)
        dur = c.durations[clip]
        if name == "clip_phase":
            return np.array([min(min(t, end) / dur, 1.0)])
        if name == "clip_selection":
            o = np.zeros(c.num_clips)
            o[clip] = 1.0
            return o
        if name == "ease_out_phase":
            return np.array([min(max((t - end) / max(c.ease_out + c.hold, 1e-6), 0.0), 1.0)])
        if name == "reference_pose":
            return self.reference(clip, t, end) - self.q()
        raise RuntimeError(f"observation term {name} not implemented")

    # ---- one run ----
    def run(self, spec: dict) -> dict:
        """spec: name, delay_ms, plan = [(clip, end_s or None)], max_s, push = (at_s, speed, dir) or None, seed."""
        mj, m, d, c = self.mj, self.model, self.data, self.c
        mj.mj_resetData(m, d)
        d.qpos[2] = 0.80
        d.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
        d.qpos[self.qadr] = c.default
        mj.mj_forward(m, d)
        # the policy from the first step, as a training reset (default pose, feet 1.6 cm above the floor). No PD-only
        # settle: PD to the default pose alone tips the robot forward (5 s: fallen), and 2B could not catch the
        # 0.34 rad/s pitch a 0.5 s settle left (11 Dec); on George a standing policy hands over a balanced robot.
        start_xy = d.qpos[0:2].copy()

        rng = np.random.default_rng(spec.get("seed", 0))
        plan = list(spec["plan"])
        delay_sub = int(round(spec["delay_ms"] / 1000.0 / PHYS_DT))
        steps_total = int(round(spec["max_s"] / c.step_dt))
        push = spec.get("push")

        hist = {}
        last_action = np.zeros(29, dtype=np.float32)
        pending = deque()  # (substep at which it takes effect, target)
        target = c.default.copy()
        sub = 0
        clip_k = 0
        clip, end = self._next(plan, rng, clip_k)
        clip_start_step = 0
        t = 0.0
        fell, fall_t, fall_clip = False, None, None
        tau_max = np.zeros(29)
        tau2 = 0.0
        over_limit_steps = 0
        over_n = np.zeros(29, dtype=np.int64)  # steps with this joint's target past its limit
        over_rad = np.zeros(29)  # largest excess past the limit, rad
        clip_err = {}  # clip k -> [sum sq err per joint, n, ref samples]
        pushed = False
        for step in range(steps_total):
            if t >= end + c.ease_out + c.hold + EXTRA_HOLD_S:
                clip_k += 1
                if clip_k >= len(plan) and spec.get("stop_after_plan", True):
                    break
                clip, end = self._next(plan, rng, clip_k)
                clip_start_step = step
                t = 0.0
            # observation, as observation_manager->compute(): every term, history oldest -> newest
            parts = []
            for name, scale, clp, h in c.obs_terms:
                o = self.term(name, clip, t, end, last_action)
                if clp is not None:
                    o = np.clip(o, clp[0], clp[1])
                if scale is not None:
                    o = o * scale
                if name not in hist:
                    hist[name] = deque([o] * h, maxlen=h)
                else:
                    hist[name].append(o)
                parts.extend(hist[name])
            obs = np.concatenate(parts).astype(np.float32)[None, :]
            raw = self.sess.run(None, {self.in_name: obs})[0][0]
            last_action = raw.astype(np.float32)
            tgt = raw.astype(np.float64) * c.act_scale + c.act_offset
            if c.act_clip is not None:
                tgt = np.clip(tgt, c.act_clip[:, 0], c.act_clip[:, 1])
            excess = np.maximum(self.lo - tgt, tgt - self.hi)
            if np.any(excess > 0):
                over_limit_steps += 1
                over_n += excess > 0
                over_rad = np.maximum(over_rad, excess)
            pending.append((sub + delay_sub, tgt))
            ref = self.reference(clip, t, end)
            if push and not pushed and clip_k == push[3] and t >= push[0]:
                yaw = self.yaw()
                fx, fy = PUSH_DIRS[push[2]]
                d.qvel[0] += push[1] * (math.cos(yaw) * fx - math.sin(yaw) * fy)
                d.qvel[1] += push[1] * (math.sin(yaw) * fx + math.cos(yaw) * fy)
                pushed = True
            for _ in range(self.substeps):
                while pending and pending[0][0] <= sub:
                    target = pending.popleft()[1]
                tau = self._pd(target)
                tau_max = np.maximum(tau_max, np.abs(tau))
                tau2 += float(np.sum(tau * tau)) * PHYS_DT
                mj.mj_step(m, d)
                sub += 1
            # tracking: reference at this step vs joint position after it (the eased reference, the policy's target)
            e = clip_err.setdefault(clip_k, [np.zeros(29), 0, [], clip])
            if t <= end + c.ease_out:
                e[0] += (ref - self.q()) ** 2
                e[1] += 1
                e[2].append(ref)
            g = self.gravity_b()
            tilt = math.acos(max(-1.0, min(1.0, -g[2])))
            if d.qpos[2] < FALL_HEIGHT or tilt > FALL_TILT or not np.all(np.isfinite(d.qpos)):
                fell, fall_t = True, (step + 1) * c.step_dt
                fall_clip = c.clip_names[clip]
                break
            t += c.step_dt

        track = {}
        for k, (sq, n, refs, cl) in clip_err.items():
            if n == 0 or cl == c.idle and spec["kind"] == "gesture":
                continue
            refs = np.array(refs)
            active = np.argsort(-np.std(refs, axis=0))[:5]
            rms = np.sqrt(sq[active] / n)
            track[k] = {"clip": c.clip_names[cl], "rms_top5": float(np.sqrt(np.mean(rms ** 2))),
                        "joints": [c.policy_names[i] for i in active]}
        sim_s = sub * PHYS_DT
        return {
            **{k: v for k, v in spec.items() if k not in ("plan",)},
            "fell": fell, "fall_t": fall_t, "sim_s": sim_s,
            "drift_m": float(np.linalg.norm(d.qpos[0:2] - start_xy)) if np.all(np.isfinite(d.qpos)) else None,
            "tau_knee_max": float(tau_max[self.knee].max()), "tau_leg_max": float(tau_max[self.legs].max()),
            "tau_max": {c.policy_names[i]: float(tau_max[i]) for i in range(29)},
            "tau2_per_s": tau2 / max(sim_s, 1e-6), "over_limit_steps": over_limit_steps,
            "over_limit_joints": {c.policy_names[i]: {"steps": int(over_n[i]), "max_rad": float(over_rad[i])}
                                  for i in np.flatnonzero(over_n)},
            "fall_clip": fall_clip,
            "track": list(track.values()), "clips_played": clip_k + 1,
        }

    def _next(self, plan, rng, k):
        c = self.c
        if k < len(plan):
            clip, end = plan[k]
        else:  # random chain: idle 20 %, the rest uniform (HappyReferenceCommand weights)
            w = np.full(c.num_clips, 0.8 / (c.num_clips - 1))
            w[c.idle] = 0.2
            clip, end = int(rng.choice(c.num_clips, p=w)), None
        dur = c.durations[clip]
        return clip, (dur if end is None else min(end, dur))

    def _pd(self, target: np.ndarray) -> np.ndarray:
        c = self.c
        tau = c.kp * (target - self.q()) - c.kd * self.dq()
        tau = np.clip(tau, -self.tau_lim, self.tau_lim)
        self.data.ctrl[self.act] = tau
        return tau


# ---- scenarios ----
def build_specs(c: Contract, scenarios: list[str], delays: list[int], idle_s: float, chain_s: float,
                speeds: list[float], clips: list[int] | None, chain_seeds: list[int] = (1,)) -> list[dict]:
    specs = []
    tail = c.ease_out + c.hold + EXTRA_HOLD_S
    gestures = [i for i in range(c.num_clips) if i != c.idle] if clips is None else [i for i in clips if i != c.idle]
    for dl in delays:
        if "idle" in scenarios:
            n = int(math.ceil(idle_s / (c.durations[c.idle] + tail)))
            specs.append({"kind": "idle", "name": f"idle_{dl}ms", "delay_ms": dl, "plan": [(c.idle, None)] * n,
                          "max_s": idle_s})
        if "gesture" in scenarios:
            for g in gestures:
                plan = []
                for _ in range(3):
                    plan += [(c.idle, IDLE_CUT_S), (g, None)]
                plan += [(c.idle, IDLE_CUT_S)]
                max_s = sum(min(e or c.durations[k], c.durations[k]) + tail for k, e in plan) + 1.0
                specs.append({"kind": "gesture", "name": f"gesture_{c.clip_names[g]}_{dl}ms", "delay_ms": dl,
                              "clip": c.clip_names[g], "plan": plan, "max_s": max_s})
        if "push" in scenarios:
            for g in ([c.idle] + gestures):
                dur = c.durations[g]
                for sp in speeds:
                    for dr in PUSH_DIRS:
                        specs.append({"kind": "push", "name": f"push_{c.clip_names[g]}_{sp}_{dr}_{dl}ms",
                                      "delay_ms": dl, "clip": c.clip_names[g], "speed": sp, "dir": dr,
                                      "plan": [(g, None)], "max_s": dur + tail + 1.0,
                                      "push": (dur / 2.0, sp, dr, 0)})
    if "chain" in scenarios:
        dl = max(delays)
        for sd in chain_seeds:
            specs.append({"kind": "chain", "name": f"chain_{dl}ms" + (f"_s{sd}" if len(chain_seeds) > 1 else ""),
                          "delay_ms": dl, "plan": [], "max_s": chain_s, "stop_after_plan": False, "seed": sd})
    return specs


_SIM: Sim | None = None


def _init(args):
    global _SIM
    c = Contract(args.policy_dir, args.clips, args.fixed_legs)
    _SIM = Sim(c, args.mjcf, os.path.join(args.policy_dir, "exported", "policy.onnx"))


def _work(spec):
    t0 = time.time()
    r = _SIM.run(spec)
    r["wall_s"] = time.time() - t0
    return r


def summarize(c: Contract, results: list[dict], delays: list[int]) -> tuple[str, dict]:
    lines, verdict = [], {}
    by = lambda kind: [r for r in results if r["kind"] == kind]
    idle = by("idle")
    if idle:
        lines.append("1. idle (no fall, drift < 0.3 m, leg tau < 30 Nm)")
        ok = True
        for r in sorted(idle, key=lambda r: r["delay_ms"]):
            p = (not r["fell"]) and (r["drift_m"] or 9) < IDLE_DRIFT_M and r["tau_leg_max"] < IDLE_LEG_TAU
            ok &= p
            lines.append(f"   {r['delay_ms']:>2} ms: {'PASS' if p else 'FAIL'}  fell={r['fell']} drift={r['drift_m']:.3f} m "
                         f"leg tau max={r['tau_leg_max']:.1f} Nm  knee={r['tau_knee_max']:.1f} Nm  sim {r['sim_s']:.0f} s")
        verdict["idle"] = ok
    ges = by("gesture")
    if ges:
        lines.append("2. gestures 3x from idle (no fall, no target past a limit, knee tau < 110 Nm, top-5 RMS <= 0.05 rad)")
        ok = True
        for dl in delays:
            rs = [r for r in ges if r["delay_ms"] == dl]
            if not rs:
                continue
            fails = []
            for r in rs:
                rms = max([x["rms_top5"] for x in r["track"]] or [0.0])
                r["rms_worst"] = rms
                p = (not r["fell"]) and r["over_limit_steps"] == 0 and r["tau_knee_max"] < KNEE_TAU and rms <= TRACK_RMS
                r["pass"] = p
                if not p:
                    why = []
                    if r["fell"]:
                        why.append(f"fell@{r['fall_t']:.1f}s")
                    if r["over_limit_steps"]:
                        why.append(f"limit x{r['over_limit_steps']}")
                    if r["tau_knee_max"] >= KNEE_TAU:
                        why.append(f"knee {r['tau_knee_max']:.0f} Nm")
                    if rms > TRACK_RMS:
                        why.append(f"rms {rms:.3f}")
                    fails.append(f"{r['clip']} ({', '.join(why)})")
            ok &= not fails
            falls = sum(r["fell"] for r in rs)
            lines.append(f"   {dl:>2} ms: {len(rs) - len(fails)}/{len(rs)} pass, {falls} falls, knee max "
                         f"{max(r['tau_knee_max'] for r in rs):.0f} Nm, worst rms "
                         f"{max(r['rms_worst'] for r in rs):.3f}")
            for f in fails:
                lines.append(f"        FAIL {f}")
        verdict["gesture"] = ok
    pu = by("push")
    if pu:
        lines.append("3. pushes halfway through each clip, front/back/left/right (pass: survive >= 0.8 m/s everywhere at 40 ms)")
        speeds = sorted({r["speed"] for r in pu})
        for dl in delays:
            row = []
            for sp in speeds:
                rs = [r for r in pu if r["delay_ms"] == dl and r["speed"] == sp]
                if rs:
                    row.append(f"{sp} m/s {sum(not r['fell'] for r in rs)}/{len(rs)}")
            lines.append(f"   {dl:>2} ms: survived " + ", ".join(row))
            worst = {}
            for r in pu:
                if r["delay_ms"] == dl and r["fell"]:
                    worst[r["clip"]] = worst.get(r["clip"], 0) + 1
            if worst:
                top = sorted(worst.items(), key=lambda kv: -kv[1])[:6]
                lines.append("        most falls: " + ", ".join(f"{k} {v}" for k, v in top))
            dirs = {}
            for r in pu:
                if r["delay_ms"] == dl and r["fell"]:
                    dirs[r["dir"]] = dirs.get(r["dir"], 0) + 1
            if dirs:
                lines.append("        falls by direction: " + ", ".join(f"{k} {v}" for k, v in sorted(dirs.items())))
        dl = max(delays)
        need = [r for r in pu if r["delay_ms"] == dl and r["speed"] <= PUSH_PASS_SPEED + 1e-9]
        verdict["push"] = bool(need) and not any(r["fell"] for r in need)
    ch = by("chain")
    if ch:
        for r in sorted(ch, key=lambda r: r["seed"]):
            fell = f"FELL at {r['fall_t']:.1f} s in {r.get('fall_clip')}" if r["fell"] else "no fall"
            lines.append(f"4. chain {r['max_s']:.0f} s of random clips at {r['delay_ms']} ms, seed {r['seed']}: "
                         f"{fell}, {r['clips_played']} clips, knee max {r['tau_knee_max']:.0f} Nm, "
                         f"sum tau^2 {r['tau2_per_s']:.0f} Nm^2 per s, targets past a limit {r['over_limit_steps']} steps")
            top = sorted(r.get("over_limit_joints", {}).items(), key=lambda kv: -kv[1]["steps"])[:4]
            if top:
                lines.append("        past a limit: " + ", ".join(
                    f"{k} {v['steps']} (max {v['max_rad']:.3f} rad)" for k, v in top))
        verdict["chain"] = not any(r["fell"] for r in ch)
    head = (f"Happy MuJoCo acceptance: {len(results)} runs, fixed legs = {c.fixed_legs}; verdict "
            + ", ".join(f"{k} {'PASS' if v else 'FAIL'}" for k, v in verdict.items()))
    return "\n".join([head] + lines), verdict


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy-dir", required=True)
    ap.add_argument("--clips", default=None, help="reference_clips.csv (default <policy-dir>/params/reference_clips.csv)")
    ap.add_argument("--mjcf", default=DEFAULT_MJCF)
    ap.add_argument("--fixed-legs", default="auto", choices=["auto", "on", "off"],
                    help="legs of every clip = the default stand (the Happy-*-Legs variants); auto = from params/env.yaml")
    ap.add_argument("--delays", default="0,20,40")
    ap.add_argument("--scenarios", default="idle,gesture,push,chain")
    ap.add_argument("--speeds", default="0.5,0.8,1.0")
    ap.add_argument("--idle-s", type=float, default=60.0)
    ap.add_argument("--chain-s", type=float, default=600.0)
    ap.add_argument("--chain-seeds", default="1", help="comma list: one chain run per seed")
    ap.add_argument("--only-clips", default=None, help="comma list of clip names (gesture/push); default all")
    ap.add_argument("--workers", type=int, default=0, help="0 = the CPUs this process may use")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    c = Contract(args.policy_dir, args.clips, args.fixed_legs)
    delays = [int(x) for x in args.delays.split(",")]
    only = None if not args.only_clips else [c.clip_names.index(n) for n in args.only_clips.split(",")]
    specs = build_specs(c, args.scenarios.split(","), delays, args.idle_s, args.chain_s,
                        [float(x) for x in args.speeds.split(",")], only, [int(x) for x in args.chain_seeds.split(",")])
    workers = args.workers or len(os.sched_getaffinity(0))
    workers = max(1, min(workers, len(specs)))
    os.makedirs(args.out, exist_ok=True)
    print(f"[mujoco] {len(specs)} runs on {workers} workers, {c.num_clips} clips, fixed legs {c.fixed_legs}, "
          f"delays {delays} ms, policy {args.policy_dir}", flush=True)
    # the longest runs first, so the pool does not end on one long chain
    specs.sort(key=lambda s: -s["max_s"])
    t0 = time.time()
    results = []
    ctx = mp.get_context("fork")
    with ctx.Pool(workers, initializer=_init, initargs=(args,)) as pool:
        for i, r in enumerate(pool.imap_unordered(_work, specs), 1):
            results.append(r)
            if i % max(1, len(specs) // 20) == 0 or i == len(specs):
                print(f"[mujoco] {i}/{len(specs)} done ({time.time() - t0:.0f} s)", flush=True)
    results.sort(key=lambda r: r["name"])
    text, verdict = summarize(c, results, delays)
    with open(os.path.join(args.out, "mujoco_eval.json"), "w") as f:
        json.dump({"policy_dir": args.policy_dir, "fixed_legs": c.fixed_legs, "delays": delays, "verdict": verdict,
                   "runs": results}, f, indent=1, default=float)
    with open(os.path.join(args.out, "mujoco_summary.txt"), "w") as f:
        f.write(text + "\n")
    for line in text.splitlines():
        print(f"[mujoco] {line}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
