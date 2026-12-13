# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Evaluate a Happy-mode checkpoint: survival per disturbance level and fall rate per clip (2026-12-11).

Training logs measure the policy WITH its exploration noise (rsl_rl samples actions); this runs the deterministic
policy (the one the deploy runs), and for comparison the stochastic one. One Isaac Sim start, several phases:

    det_none    deterministic, no interval disturbances (push, torso force) and no action delay
    det_full    deterministic, the task's dr_ramp maxima at full strength (what training ended on)
    det_hard    deterministic, round-1 maxima: push 0.5 m/s, torso 20 N / 2 Nm, delay 0..40 ms
    stoch_full  stochastic actions (as in training), full strength: should match the training log

Each phase resets all envs and runs one episode length + a few steps, so every env finishes exactly one first episode:
survival = share of envs whose first episode timed out (= training's Episode_Termination/time_out, without the
ended-episode bias). Per clip: falls / starts of that clip within the phase (HappyReferenceCommand counters).
Startup randomizations (friction, mass, com, gains) stay as the task sets them.

    isaaclab.sh -p scripts/rsl_rl/eval_happy.py --task Unitree-G1-29dof-Happy-Loose-Ramp-Legs-Soft \
        --checkpoint <run>/model_7998.pt --num_envs 4096 --out eval.json [--phases det_full,det_none]
"""

import argparse
import sys

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Evaluate a Happy-mode checkpoint.")
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
parser.add_argument("--out", type=str, default="eval_happy.json")
parser.add_argument("--phases", type=str, default="det_none,det_full,det_hard,stoch_full")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(visualizer="none")
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import json  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402
from isaaclab.utils.assets import retrieve_file_path  # noqa: E402
import importlib.metadata as metadata  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402

try:
    from isaaclab_tasks.utils.hydra import hydra_task_config
except ImportError:  # Isaac Lab v3.0.0 (SPIKE-A)
    from unitree_rl_lab.utils.compat import hydra_task_config

import unitree_rl_lab.tasks  # noqa: F401, E402

HARD = {"push_max": 0.5, "force_max": 20.0, "torque_max": 2.0, "delay_max": 1.0}
NONE = {"push_max": 0.0, "force_max": 0.0, "torque_max": 0.0, "delay_max": 0.0}


def set_disturbance(env, p: dict, names: dict):
    """The dr_ramp settings at s = 1 for maxima p (same terms as curriculums.dr_ramp)."""
    em = env.event_manager
    active = em.active_terms.get("interval", [])
    if names["push_term"] in active:
        t = em.get_term_cfg(names["push_term"])
        v = p["push_max"]
        if "speed_max" in t.params:  # events.push_in_heading_frame (round 3)
            t.params["speed_max"] = v
        else:
            t.params["velocity_range"] = {"x": (-v, v), "y": (-v, v)}
        em.set_term_cfg(names["push_term"], t)
    if names["force_term"] in active:
        t = em.get_term_cfg(names["force_term"])
        t.params["force_range"] = (-p["force_max"], p["force_max"])
        t.params["torque_range"] = (-p["torque_max"], p["torque_max"])
        em.set_term_cfg(names["force_term"], t)
    term = env.action_manager.get_term(names["action_name"])
    if hasattr(term, "delay_scale"):
        term.delay_scale = p["delay_max"]


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg, agent_cfg):
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))  # as play.py
    env_cfg.scene.num_envs = args_cli.num_envs
    # the eval sets the disturbance itself: take the variant's maxima from its dr_ramp, then switch the ramp off
    ramp = getattr(env_cfg.curriculum, "dr_ramp", None)
    rp = dict(ramp.params) if ramp is not None else {}
    full = {"push_max": rp.get("push_max", 0.5), "force_max": rp.get("force_max", 20.0),
            "torque_max": rp.get("torque_max", 2.0), "delay_max": rp.get("delay_max", 1.0)}
    names = {"push_term": rp.get("push_term", "push_robot"), "force_term": rp.get("force_term", "torso_force"),
             "action_name": rp.get("action_name", "JointPositionAction")}
    env_cfg.curriculum.dr_ramp = None
    if getattr(env_cfg.curriculum, "push_levels", None) is not None:
        env_cfg.curriculum.push_levels = None
    env_cfg.commands.reference.clip_fall_window = 10**12  # count, never roll the window

    resume_path = retrieve_file_path(args_cli.checkpoint)
    env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    base = env.unwrapped
    ref = base.command_manager.get_term("reference")
    steps = int(base.max_episode_length) + 5
    levels = {"none": NONE, "full": full, "hard": HARD}
    result = {"task": args_cli.task, "checkpoint": resume_path, "num_envs": base.num_envs, "steps": steps,
              "full": full, "hard": HARD, "phases": {}}
    print(f"[eval] {args_cli.task} {resume_path}: {base.num_envs} envs, {steps} steps per phase, full = {full}")

    # one inference mode for all phases: env.reset() inside it too (the action term's reset writes buffers that
    # env.step() created in inference mode; preflight 11 Dec: 'Inplace update to inference tensor')
    with torch.inference_mode():
        for phase in args_cli.phases.split(","):
            mode, level = phase.split("_")
            set_disturbance(base, levels[level], names)
            ref._clip_falls.zero_()
            ref._clip_starts.zero_()
            obs, _ = env.reset()
            ref._clip_falls.zero_()  # falls counted by this reset belong to the previous phase
            first = torch.full((base.num_envs,), -1, dtype=torch.long, device=base.device)  # -1 open, 1 time-out, 0 fell
            t0 = time.time()
            for _ in range(steps):
                actions = policy(obs, stochastic_output=(mode == "stoch"))
                obs, _, dones, extras = env.step(actions)
                policy.reset(dones)
                d = dones.bool()
                if d.any():
                    tout = extras["time_outs"].bool()
                    new = d & (first < 0)
                    first[new] = tout[new].long()
            done = first >= 0
            surv = float((first == 1).sum()) / max(1, int(done.sum()))
            starts = ref._clip_starts.cpu()
            falls = ref._clip_falls.cpu()
            per_clip = {n: {"starts": int(starts[i]), "falls": int(falls[i]), "rate": float(falls[i] / max(1.0, starts[i]))}
                        for i, n in enumerate(ref.clip_names)}
            result["phases"][phase] = {"survival": surv, "envs_done": int(done.sum()), "per_clip": per_clip,
                                       "seconds": round(time.time() - t0, 1)}
            worst = sorted(per_clip.items(), key=lambda kv: -kv[1]["rate"])[:5]
            print(f"[eval] {phase}: survival {surv:.3f} ({int(done.sum())}/{base.num_envs} envs done), worst: "
                  + ", ".join(f"{n} {v['rate']:.3f}" for n, v in worst), flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args_cli.out)), exist_ok=True)
    with open(args_cli.out, "w") as f:
        json.dump(result, f, indent=1)
    print(f"[eval] wrote {args_cli.out}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
