"""Build the Happy-mode reference clips for the episodic contract of g1_ctrl (Jason's Episodic-v15 deploy).

Output (in --out):
  reference_clips.csv   col 0 = clip id, then 29 joint positions (rad) in POLICY order (Isaac Lab PhysX order), 30 fps.
                        This is the file g1_ctrl's State_RLBase loads (params/reference_clips.csv); training reads the same.
  clips.yaml            names, durations (s), sources, windows: the `episodic:` block of deploy.yaml is written from it.
  check/<name>.csv      root xyz, quat xyzw, 29 joints SDK order at 30 fps, for tools/performer/ref_check.py.

Sources are George's own recordings (g1-workspace/data/motions: 801 gestures 15 Oct, custom actions 1 Dec) plus Jason's
dance_arm_wave (ran on George 23 Nov) and a synthetic happy idle. George already performed every recorded clip while
standing, so they are physically possible for him; the policy still has to learn to do them itself.

The contract eases the reference from the default pose (1 s ease-in) and back to it (1 s ease-out, 1 s hold), so clips
do not need to start or end at the default pose.

Usage:
  python build_happy_clips.py --motions ~/g1-workspace/data/motions --jason <reference_clips.csv> --out happy_v0
Numpy only.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

FPS = 30.0

# Policy index i <-> SDK motor JOINT_IDS_MAP[i] (Jason's episodic deploy.yaml, PhysX BFS order).
JOINT_IDS_MAP = [0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10, 16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28]

# Default joint pose in POLICY order (deploy.yaml default_joint_pos == UNITREE_G1_29DOF_CFG init_state).
DEFAULT_POLICY = np.array(
    [-0.1, -0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.3, 0.3, 0.3, 0.3, -0.2, -0.2,
     0.25, -0.25, 0.0, 0.0, 0.0, 0.0, 0.97, 0.97, 0.15, -0.15, 0.0, 0.0, 0.0, 0.0]
)

SDK_NAMES = [
    "left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee", "left_ankle_pitch", "left_ankle_roll",
    "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee", "right_ankle_pitch", "right_ankle_roll",
    "waist_yaw", "waist_roll", "waist_pitch",
    "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw", "left_elbow",
    "left_wrist_roll", "left_wrist_pitch", "left_wrist_yaw",
    "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow",
    "right_wrist_roll", "right_wrist_pitch", "right_wrist_yaw",
]
SDK = {n: i for i, n in enumerate(SDK_NAMES)}

# Happy set v0. (name, kind, source file relative to --motions, window in s after the padding is cut or None)
HAPPY_V0 = [
    ("happy_idle", "synthetic", None, None),
    ("wave_above_head", "take", "gestures/S4_fsm801_26_wave_above_head_rep2.csv", None),
    ("clap", "take", "gestures/S4_fsm801_17_clap_rep1.csv", None),
    ("both_hands_up", "take", "gestures/S4_fsm801_15_both_hands_up_rep1.csv", None),
    ("make_heart_both_hands", "take", "gestures/S4_fsm801_20_make_heart_with_both_hands_rep2.csv", None),
    ("high_five", "take", "gestures/S4_fsm801_18_high_five_rep2.csv", None),
    ("blow_kiss_both_hands", "take", "gestures/S4_fsm801_11_blow_kiss_with_both_hands_rep2.csv", None),
    ("air_hearts", "take", "customs/custom.air_hearts.csv", None),
    ("floss", "take", "customs/custom.floss.csv", None),
    ("shake_pump", "take", "customs/custom.shake_pump.csv", None),
    ("dance_arm_wave", "jason", 2, None),
]


VMAX_RAD_S = 10.0  # reference speed cap (PLAN_performer D2: <= ~15 rad/s after resampling)


def rate_limit(q: np.ndarray, vmax: float = VMAX_RAD_S, fps: float = FPS) -> np.ndarray:
    """Zero-lag-ish speed cap: a forward and a backward rate-limited pass, averaged, then capped once more.

    Only clips with jumps change (Jason's dance_arm_wave: AMASS frames clamped at the limits, up to 28 rad/s).
    """
    step = vmax / fps

    def one_pass(x: np.ndarray) -> np.ndarray:
        y = x.copy()
        for k in range(1, len(y)):
            y[k] = y[k - 1] + np.clip(x[k] - y[k - 1], -step, step)
        return y

    y = 0.5 * (one_pass(q) + one_pass(q[::-1])[::-1])
    return one_pass(y)


def sdk_to_policy(q_sdk: np.ndarray) -> np.ndarray:
    return q_sdk[..., JOINT_IDS_MAP]


def policy_to_sdk(q_pol: np.ndarray) -> np.ndarray:
    out = np.empty_like(q_pol)
    out[..., JOINT_IDS_MAP] = q_pol
    return out


def resample(a: np.ndarray, fps_in: float, fps_out: float = FPS) -> np.ndarray:
    """Linear resample of every column (quaternions are re-normalised afterwards by the caller if needed)."""
    t_in = np.arange(len(a)) / fps_in
    t_out = np.arange(0.0, t_in[-1] + 1e-9, 1.0 / fps_out)
    return np.stack([np.interp(t_out, t_in, a[:, c]) for c in range(a.shape[1])], axis=1)


def load_take(path: str, window: tuple[float, float] | None) -> np.ndarray:
    """Recorded take (root xyz, quat xyzw, 29 SDK joints) -> padding cut, optional window, 30 fps."""
    a = np.loadtxt(path, delimiter=",", ndmin=2)
    meta_path = os.path.splitext(path)[0] + ".json"
    fps, pad = 60.0, (0, 0)
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        fps = float(meta.get("fps", fps))
        pad = tuple(meta.get("pad_frames", pad))
    a = a[pad[0]: len(a) - pad[1] if pad[1] else None]
    if window is not None:
        a = a[int(window[0] * fps): int(window[1] * fps)]
    a = resample(a, fps)
    a[:, 3:7] /= np.linalg.norm(a[:, 3:7], axis=1, keepdims=True)
    return a


def synth_happy_idle(duration_s: float = 16.0) -> np.ndarray:
    """A light happy idle around the default pose, looping every 4 s (whole number of periods in 16 s).

    Knee bounce of 0.06 rad at 1 Hz with hip and ankle pitch at -half each (feet stay flat, pelvis bobs ~1 cm),
    arms relaxed a little wider and swinging out of phase at 0.5 Hz, a slow waist yaw look-around at 0.25 Hz.
    Small on purpose: the idle is where George spends most of his time.
    """
    t = np.arange(0.0, duration_s, 1.0 / FPS)
    q = np.tile(policy_to_sdk(DEFAULT_POLICY), (len(t), 1))
    bounce = 0.03 * (1.0 - np.cos(2 * np.pi * 1.0 * t))  # 0 .. 0.06 rad, starts at 0
    for side in ("left", "right"):
        q[:, SDK[f"{side}_knee"]] += bounce
        q[:, SDK[f"{side}_hip_pitch"]] -= 0.5 * bounce
        q[:, SDK[f"{side}_ankle_pitch"]] -= 0.5 * bounce
    swing = np.sin(2 * np.pi * 0.5 * t)
    q[:, SDK["left_shoulder_pitch"]] += 0.15 * swing
    q[:, SDK["right_shoulder_pitch"]] -= 0.15 * swing
    q[:, SDK["left_shoulder_roll"]] += 0.10
    q[:, SDK["right_shoulder_roll"]] -= 0.10
    q[:, SDK["left_elbow"]] += -0.10 + 0.10 * np.sin(2 * np.pi * 1.0 * t)
    q[:, SDK["right_elbow"]] += -0.10 + 0.10 * np.sin(2 * np.pi * 1.0 * t)
    q[:, SDK["waist_yaw"]] += 0.12 * np.sin(2 * np.pi * 0.25 * t)
    root = np.zeros((len(t), 7))
    root[:, 2] = 0.78
    root[:, 6] = 1.0
    return np.concatenate([root, q], axis=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--motions", required=True, help="g1-workspace/data/motions")
    ap.add_argument("--jason", required=True, help="Jason's episodic reference_clips.csv (policy order, 30 fps)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, "check"), exist_ok=True)

    jason = np.loadtxt(args.jason, delimiter=",", ndmin=2)
    rows, entries = [], []
    for cid, (name, kind, src, window) in enumerate(HAPPY_V0):
        if kind == "synthetic":
            full = synth_happy_idle()
            q_pol = sdk_to_policy(full[:, 7:])
        elif kind == "take":
            full = load_take(os.path.join(args.motions, src), window)
            q_pol = sdk_to_policy(full[:, 7:])
        elif kind == "jason":
            q_pol = jason[jason[:, 0] == src, 1:]
            root = np.zeros((len(q_pol), 7))
            root[:, 2], root[:, 6] = 0.78, 1.0
            full = np.concatenate([root, policy_to_sdk(q_pol)], axis=1)
        else:
            raise ValueError(kind)
        q_pol = rate_limit(q_pol)
        full[:, 7:] = policy_to_sdk(q_pol)
        np.savetxt(os.path.join(args.out, "check", f"{name}.csv"), full, delimiter=",", fmt="%.6f")
        rows.append(np.concatenate([np.full((len(q_pol), 1), cid), q_pol], axis=1))
        vmax = np.abs(np.diff(q_pol, axis=0)).max() * FPS
        entries.append({"id": cid, "name": name, "kind": kind, "source": str(src), "window_s": window,
                        "frames": len(q_pol), "duration_s": round(len(q_pol) / FPS, 4), "vmax_rad_s": round(vmax, 2)})
        print(f"{cid:2d} {name:24s} {len(q_pol)/FPS:6.2f} s  vmax {vmax:5.1f} rad/s  ({kind}: {src})")

    np.savetxt(os.path.join(args.out, "reference_clips.csv"), np.concatenate(rows), delimiter=",", fmt="%.6f")
    with open(os.path.join(args.out, "clips.yaml"), "w") as f:
        f.write("# written by build_happy_clips.py; ids = clip_selection one-hot index\n")
        f.write(f"fps: {FPS}\nease_in_time: 1.0\nease_out_time: 1.0\nhold_time: 1.0\nclips:\n")
        for e in entries:
            f.write(f"- id: {e['id']}\n  name: {e['name']}\n  kind: {e['kind']}\n  source: {e['source']}\n"
                    f"  window_s: {e['window_s']}\n  frames: {e['frames']}\n  duration_s: {e['duration_s']}\n"
                    f"  vmax_rad_s: {e['vmax_rad_s']}\n")


if __name__ == "__main__":
    main()
