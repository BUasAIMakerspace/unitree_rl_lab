"""Build Happy set v1 (SPEC_happy_mode.md, picked by the user 2026-12-08): BONES-SEED takes + Kimodo-G1 generations.

Same outputs as build_happy_clips.py (v0): reference_clips.csv (clip id + 29 joints, POLICY order, rad, 30 fps),
clips.yaml, check/<name>.csv (root xyz, quat xyzw, 29 joints SDK order, 30 fps, for tools/performer/ref_check.py).

BONES-SEED is academic/non-commercial and may not be redistributed: run this on cluster storage and write --out there,
never into this repo (the clips/happy_v1 output is not committed). Training picks the set via HAPPY_CLIPS_DIR.

Inputs
  --bones <dir>        BONES-SEED root (g1/csv/**.csv: header, 120 fps, root_translateX/Y/Z in cm,
                       root_rotateX/Y/Z euler xyz in degrees, joints as "<joint name>_dof" in degrees)
  --families <tsv>     T12's happy_families.tsv (family -> best_take)
  --kimodo <dir>       Kimodo-G1 CSVs (MuJoCo qpos: root xyz, quat wxyz, 29 joints G1/SDK order, rad, 30 fps),
                       one chosen file per prompt: <dir>/chosen/<name>.csv (picked by t13 after ref_check)
  --out <dir>
Clip 0 is the idle: Kimodo's happy_idle if present, else the synthetic one from v0. Numpy only.
"""

from __future__ import annotations

import argparse
import csv
import glob
import os

import numpy as np

from build_happy_clips import FPS, SDK_NAMES, policy_to_sdk, rate_limit, resample, sdk_to_policy, synth_happy_idle

BONES_FPS = 120.0

# The user's pick, 2026-12-08 (order = clip id after the idle)
BONES_FAMILIES = [
    "victory_dance_beyonce_moves_side_90", "victory_dance_beyonce_moves_front", "triumph_two_handed",
    "triumph_one_handed", "triumph", "clap_enthusiastic", "m_cheering_stadium", "crowd_cheer", "bravo", "neutral_laugh",
    "point_laugh_head_arm_high", "point_laugh_head_arm_low", "point_laugh_head_arm_135", "point_laugh_head_arm_225",
    "wave_two_hands", "casual_greeting", "m_kissing_hands_thanks_stadium", "head_banger",
    "dance_retro_disco_finger_hips_variation", "dance_retro_disco_finger_down_up_R_fast",
    "dance_retro_disco_finger_up_down_R_fast", "show_bicep", "chefs_kiss",
]
# Kimodo prompts (t13_happy_v1.sh generates them; name -> prompt, duration s). Idle first.
KIMODO_PROMPTS = [
    ("happy_idle", "A happy person stands in place with feet still, gently bouncing on their knees, swaying with relaxed "
     "arms and looking around with a smile.", 10.0),
    ("thumbs_up_both", "A happy person standing in place gives an enthusiastic thumbs up with both hands.", 5.0),
    ("raise_the_roof", "A happy person standing in place pumps both palms up above their head, raise the roof.", 6.0),
    ("jazz_hands", "A cheerful person standing in place shakes jazz hands next to their face.", 5.0),
    ("shoulder_shimmy", "A happy person standing in place shimmies their shoulders with a smile, feet still.", 6.0),
    ("double_fist_pump", "An excited person standing in place pumps both fists at chest height, celebrating.", 5.0),
    ("sway_arms_overhead", "A joyful person standing in place sways side to side with both arms raised overhead.", 7.0),
    ("heart_then_open_arms", "A happy person standing in place puts both hands on their heart, then opens their arms "
     "wide.", 6.0),
    ("clap_then_point", "A cheerful person standing in place claps twice and then points forward with a smile.", 5.0),
    ("happy_shrug", "A happy person standing in place does a playful shrug with open palms and a little bounce.", 5.0),
]


def _euler_xyz_deg_to_quat_xyzw(rx, ry, rz):
    """Isaac Lab quat_from_euler_xyz convention (R = Rz Ry Rx), degrees -> quaternion xyzw."""
    hx, hy, hz = (np.radians(a) / 2 for a in (rx, ry, rz))
    cx, sx, cy, sy, cz, sz = np.cos(hx), np.sin(hx), np.cos(hy), np.sin(hy), np.cos(hz), np.sin(hz)
    w = cz * cy * cx + sz * sy * sx
    x = cz * cy * sx - sz * sy * cx
    y = cz * sy * cx + sz * cy * sx
    z = sz * cy * cx - cz * sy * sx
    return np.stack([x, y, z, w], axis=1)


def load_bones(path: str) -> np.ndarray:
    """BONES-SEED G1 CSV -> (T, 36) root xyz (m), quat xyzw, 29 joints SDK order (rad), 30 fps."""
    with open(path, newline="") as f:
        r = csv.reader(f)
        head = next(r)
        a = np.array([[float(v) for v in row] for row in r])
    col = {h: i for i, h in enumerate(head)}
    jidx = []
    for n in SDK_NAMES:
        hit = [h for h in head if h in (f"{n}_joint_dof", f"{n}_dof")]
        if not hit:
            raise KeyError(f"{path}: no column for {n} (header: {head[:12]}...)")
        jidx.append(col[hit[0]])
    root = a[:, [col["root_translateX"], col["root_translateY"], col["root_translateZ"]]] * 0.01
    quat = _euler_xyz_deg_to_quat_xyzw(*(a[:, col[f"root_rotate{k}"]] for k in "XYZ"))
    full = np.concatenate([root, quat, np.radians(a[:, jidx])], axis=1)
    full = resample(full, BONES_FPS)
    full[:, 3:7] /= np.linalg.norm(full[:, 3:7], axis=1, keepdims=True)
    return full


def load_kimodo(path: str) -> np.ndarray:
    """Kimodo-G1 MuJoCo qpos CSV (root xyz, quat wxyz, 29 joints SDK order, 30 fps; header optional) -> xyzw."""
    with open(path) as f:
        first = f.readline()
    skip = 0 if first.replace(",", "").replace(".", "").replace("-", "").replace("e", "").strip().isdigit() else 1
    a = np.loadtxt(path, delimiter=",", ndmin=2, skiprows=skip)
    if a.shape[1] != 36:
        raise ValueError(f"{path}: {a.shape[1]} columns, expected 36")
    full = a.copy()
    full[:, 3:7] = a[:, [4, 5, 6, 3]]  # wxyz -> xyzw
    return full


def best_takes(families_tsv: str) -> dict[str, str]:
    with open(families_tsv, newline="") as f:
        return {r["family"]: r["best_take"] for r in csv.DictReader(f, delimiter="\t")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bones", required=True)
    ap.add_argument("--families", required=True)
    ap.add_argument("--kimodo", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, "check"), exist_ok=True)

    paths = {os.path.splitext(os.path.basename(p))[0]: p
             for p in glob.glob(os.path.join(args.bones, "g1", "csv", "**", "*.csv"), recursive=True)}
    takes = best_takes(args.families)
    chosen = os.path.join(args.kimodo, "chosen")
    plan = []  # (name, kind, source)
    idle = os.path.join(chosen, "happy_idle.csv")
    plan.append(("happy_idle", "kimodo", idle) if os.path.exists(idle) else ("happy_idle", "synthetic", None))
    for fam in BONES_FAMILIES:
        if fam not in takes:
            raise KeyError(f"{fam} not in {args.families}")
        plan.append((fam, "bones", paths[takes[fam]]))
    for name, _, _ in KIMODO_PROMPTS[1:]:
        p = os.path.join(chosen, f"{name}.csv")
        if os.path.exists(p):
            plan.append((name, "kimodo", p))
        else:
            print(f"   (no Kimodo clip for {name}: skipped)")

    rows, entries = [], []
    for cid, (name, kind, src) in enumerate(plan):
        full = {"synthetic": lambda _: synth_happy_idle(), "bones": load_bones, "kimodo": load_kimodo}[kind](src)
        q_pol = rate_limit(sdk_to_policy(full[:, 7:]))
        full[:, 7:] = policy_to_sdk(q_pol)
        np.savetxt(os.path.join(args.out, "check", f"{name}.csv"), full, delimiter=",", fmt="%.6f")
        rows.append(np.concatenate([np.full((len(q_pol), 1), cid), q_pol], axis=1))
        vmax = np.abs(np.diff(q_pol, axis=0)).max() * FPS
        entries.append({"id": cid, "name": name, "kind": kind, "source": os.path.basename(str(src)),
                        "frames": len(q_pol), "duration_s": round(len(q_pol) / FPS, 4), "vmax_rad_s": round(vmax, 2)})
        print(f"{cid:2d} {name:42s} {len(q_pol)/FPS:6.2f} s  vmax {vmax:5.1f} rad/s  ({kind})")

    np.savetxt(os.path.join(args.out, "reference_clips.csv"), np.concatenate(rows), delimiter=",", fmt="%.6f")
    with open(os.path.join(args.out, "clips.yaml"), "w") as f:
        f.write("# written by build_happy_v1.py; ids = clip_selection one-hot index; BONES-SEED derived: do not publish\n")
        f.write(f"fps: {FPS}\nease_in_time: 1.0\nease_out_time: 1.0\nhold_time: 1.0\nclips:\n")
        for e in entries:
            f.write(f"- id: {e['id']}\n  name: {e['name']}\n  kind: {e['kind']}\n  source: {e['source']}\n"
                    f"  window_s: None\n  frames: {e['frames']}\n  duration_s: {e['duration_s']}\n"
                    f"  vmax_rad_s: {e['vmax_rad_s']}\n")


if __name__ == "__main__":
    main()
