"""CPU check of the Happy task against g1_ctrl's episodic contract, without Isaac Lab.

Stubs the few Isaac Lab / warp names the term imports, drives HappyReferenceCommand with a fake robot, and compares
its observations every policy step with a Python port of the deploy's C++ (observations.h clip_phase /
ease_out_phase, State_RLBase.cpp reference_pose), including a cancelled clip. Also checks the action-delay indexing.

    python -I test_contract_cpu.py      # torch, numpy, pyyaml
"""

import importlib.util
import os
import sys
import types

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
HAPPY = os.path.dirname(HERE)


# ---- stubs ----
def _stub(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    sys.modules[name] = m
    return m


class _CommandTerm:
    def __init__(self, cfg, env):
        self.cfg, self._env = cfg, env
        self.num_envs, self.device = env.num_envs, "cpu"
        self.metrics = {}

    def reset(self, env_ids=None):  # Isaac Lab's: log metrics, then resample
        self._resample_command(slice(None) if env_ids is None else env_ids)
        return {}


def _configclass(cls):
    return cls  # the test builds its cfg as a SimpleNamespace


_stub("warp", to_torch=lambda x: x)
_stub("isaaclab")
_stub("isaaclab.assets", Articulation=object)
_stub("isaaclab.managers", CommandTerm=_CommandTerm, CommandTermCfg=object)
_stub("isaaclab.utils", configclass=_configclass)
spec = importlib.util.spec_from_file_location("reference", os.path.join(HAPPY, "mdp", "reference.py"))
ref_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref_mod)

DEFAULT = torch.tensor(
    [-0.1, -0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.3, 0.3, 0.3, 0.3, -0.2, -0.2,
     0.25, -0.25, 0.0, 0.0, 0.0, 0.0, 0.97, 0.97, 0.15, -0.15, 0.0, 0.0, 0.0, 0.0]
)


class FakeRobot:
    def __init__(self, n):
        self.joint_names = list(ref_mod.POLICY_JOINT_NAMES)
        self.data = types.SimpleNamespace(
            default_joint_pos=DEFAULT.repeat(n, 1),
            joint_pos=DEFAULT.repeat(n, 1) + 0.01 * torch.randn(n, 29),
            soft_joint_pos_limits=torch.stack([torch.full((n, 29), -3.0), torch.full((n, 29), 3.0)], -1),
        )

    def write_joint_position_to_sim_index(self, position, env_ids):
        self.data.joint_pos[env_ids] = position

    def write_joint_velocity_to_sim_index(self, velocity, env_ids):
        pass


class FakeEnv:
    def __init__(self, n):
        self.num_envs, self.step_dt = n, 0.02
        self.scene = {"robot": FakeRobot(n)}


# ---- port of the deploy's C++ ----
def deploy_obs(clip, dur, t, cancel, q, d, ease_in_time=1.0, ease_out_time=1.0, hold=1.0):
    end = min(cancel, dur) if cancel >= 0 else dur
    phase = min(min(t, end) / dur, 1.0)
    eo_phase = float(np.clip((t - end) / max(ease_out_time + hold, 1e-6), 0, 1))
    last = len(clip) - 1
    pos = min(min(t, end) * 30.0, float(last))
    lo = int(pos)
    hi = min(lo + 1, last)
    f = pos - lo
    ease_in = float(np.clip(t / ease_in_time, 0, 1))
    ease_out = float(np.clip(1.0 - (t - end) / ease_out_time, 0, 1))
    r = clip[lo] * (1 - f) + clip[hi] * f
    r = d + ease_in * ease_out * (r - d)
    return phase, eo_phase, r - q


def test_contract():
    torch.manual_seed(0)
    n = 4
    env = FakeEnv(n)
    cfg = types.SimpleNamespace(
        asset_name="robot",
        clips_csv=os.path.join(HAPPY, "clips", "happy_v0", "reference_clips.csv"),
        clips_yaml=os.path.join(HAPPY, "clips", "happy_v0", "clips.yaml"),
        idle_clip="happy_idle", idle_prob=0.2, random_phase_prob=0.0, cancel_prob=0.0,
        extra_hold_range_s=(0.0, 0.0), reset_joint_noise=0.0, require_policy_order=True, fixed_legs=False,
        clip_fall_window=0,
    )
    term = ref_mod.HappyReferenceCommand(cfg, env)
    raw = np.loadtxt(cfg.clips_csv, delimiter=",")
    clips = [raw[raw[:, 0] == i, 1:] for i in range(term.num_clips)]

    ids = torch.arange(n)
    term._resample_command(ids)
    # env 1: a cancelled clip, like the back button at 2.3 s
    term.clip_id[1] = 7
    term.end[1] = 2.3
    term.t[:] = 0.0
    term.ref_joint_pos = term._reference_ids(ids)
    cancel = [-1.0, 2.3, -1.0, -1.0]
    start_clip = term.clip_id.clone()
    worst = 0.0
    for step in range(int(25.0 / 0.02)):
        q = env.scene["robot"].data.joint_pos
        for e in range(n):
            if term.clip_id[e] != start_clip[e]:
                continue  # chained to the next clip; the deploy hands over to Velocity here
            cid = int(term.clip_id[e])
            t = float(term.t[e])
            ph, eo, rp = deploy_obs(clips[cid], len(clips[cid]) / 30.0, t, cancel[e], q[e].numpy(), DEFAULT.numpy())
            got_rp = (term.ref_joint_pos[e] - q[e]).numpy()
            worst = max(worst, abs(ph - float(term.clip_phase[e])), abs(eo - float(term.ease_out_phase[e])),
                        float(np.abs(rp - got_rp).max()))
        term._update_command()
    assert worst < 1e-4, f"contract mismatch {worst}"
    assert int(term.clip_selection.sum()) == n
    # the cancelled clip ended at 2.3 s + 2 s tail -> it chained long before 25 s
    assert term.metrics["clips_done"][1] >= 1
    print(f"contract ok: max |train - deploy| = {worst:.2e} over 25 s, {term.num_clips} clips")


def test_delay_index():
    # back = ceil((k - s) / D) for k > s else 0  -> target posted k substeps ago
    D = 4
    for k in range(0, 9):
        for s in range(D):
            back = max((k - s + D - 1) // D, 0)
            posted_at = -back * D  # substep index (relative to this step's start) of the target in force
            # the target in force must be the newest one posted at or before s - k
            assert posted_at <= s - k < posted_at + D or (back == 0 and s - k >= 0), (k, s, back)
    print("delay index ok")


def test_clip_falls():
    # falls are counted on the clip that was playing (before reset resamples), per start of that clip
    torch.manual_seed(0)
    n = 8
    env = FakeEnv(n)
    cfg = types.SimpleNamespace(
        asset_name="robot",
        clips_csv=os.path.join(HAPPY, "clips", "happy_v0", "reference_clips.csv"),
        clips_yaml=os.path.join(HAPPY, "clips", "happy_v0", "clips.yaml"),
        idle_clip="happy_idle", idle_prob=0.2, random_phase_prob=0.0, cancel_prob=0.0,
        extra_hold_range_s=(0.0, 0.0), reset_joint_noise=0.0, require_policy_order=True, fixed_legs=False,
        clip_fall_window=10**9,
    )
    term = ref_mod.HappyReferenceCommand(cfg, env)
    term._resample_command(torch.arange(n))
    term.clip_id[:] = 2
    term._clip_starts.zero_()
    term._clip_starts[2] = 4.0
    env.termination_manager = types.SimpleNamespace(terminated=torch.tensor([1, 0, 1, 0, 0, 0, 0, 0], dtype=torch.bool))
    ids = torch.tensor([0, 1, 2])
    out = term.reset(ids)
    name = term.clip_names[2]
    # 2 falls of clip 2 (envs 0, 2; env 1 timed out); starts = 4 + the 3 new starts that landed on clip 2
    starts2 = float(term._clip_starts[2])
    assert abs(float(out[f"fall/{name}"]) - 2.0 / starts2) < 1e-6, (out[f"fall/{name}"], starts2)
    assert len([k for k in out if k.startswith("fall/")]) == term.num_clips
    print("clip falls ok")


def test_deploy_clips_fixed_legs():
    # the exported reference_clips.csv carries the legs the policy was trained on: default stand with fixed_legs
    import tempfile
    env = FakeEnv(2)
    for fixed in (False, True):
        cfg = types.SimpleNamespace(
            asset_name="robot",
            clips_csv=os.path.join(HAPPY, "clips", "happy_v0", "reference_clips.csv"),
            clips_yaml=os.path.join(HAPPY, "clips", "happy_v0", "clips.yaml"),
            idle_clip="happy_idle", idle_prob=0.2, random_phase_prob=0.0, cancel_prob=0.0,
            extra_hold_range_s=(0.0, 0.0), reset_joint_noise=0.0, require_policy_order=True, fixed_legs=fixed,
            clip_fall_window=0,
        )
        term = ref_mod.HappyReferenceCommand(cfg, env)
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "reference_clips.csv")
            term.write_deploy_clips(out)
            got = np.loadtxt(out, delimiter=",", ndmin=2)
        raw = np.loadtxt(cfg.clips_csv, delimiter=",", ndmin=2)
        assert got.shape == raw.shape
        legs = [k for k, nm in enumerate(ref_mod.POLICY_JOINT_NAMES) if any(s in nm for s in ("_hip_", "_knee_", "_ankle_"))]
        arms = [k for k in range(29) if k not in legs]
        assert np.allclose(got[:, [0] + [1 + k for k in arms]], raw[:, [0] + [1 + k for k in arms]], atol=1e-6)
        d = term.default_joint_pos[0].numpy()
        if fixed:
            assert np.allclose(got[:, [1 + k for k in legs]], d[legs], atol=1e-6)
        else:
            assert np.allclose(got, raw, atol=1e-6)
        assert term.episodic_deploy_cfg()["fixed_legs"] is fixed
    print("deploy clips ok")


def test_push_and_recovery():
    # round 3: pushes in the heading frame (speed range, forward share) and the recovery window after a push
    spec = importlib.util.spec_from_file_location("events", os.path.join(HAPPY, "mdp", "events.py"))
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    g = torch.Generator().manual_seed(0)
    n = 200000
    heading = (torch.rand(n, generator=g) * 2 - 1) * np.pi
    v = ev.sample_push_xy(heading, 1.0, min_share=0.3, forward_share=0.3, forward_cone=0.5, generator=g)
    speed = v.norm(dim=1)
    assert speed.min() >= 0.3 - 1e-5 and speed.max() <= 1.0 + 1e-5, (speed.min(), speed.max())
    rel = torch.atan2(v[:, 1], v[:, 0]) - heading
    rel = torch.atan2(torch.sin(rel), torch.cos(rel))  # wrap to (-pi, pi]
    fwd = (rel.abs() <= 0.5).float().mean().item()
    expect = 0.3 + 0.7 * 0.5 / np.pi  # forward share + the uniform part that lands in the cone
    assert abs(fwd - expect) < 0.01, (fwd, expect)
    back = (rel.abs() >= np.pi - 0.5).float().mean().item()
    assert abs(back - 0.7 * 0.5 / np.pi) < 0.01, back
    # round 4: 20 % forward, 40 % sides (+-0.5 rad around +-pi/2), 40 % uniform; speed U(0.5, 1)
    v = ev.sample_push_xy(heading, 1.1, min_share=0.5, forward_share=0.2, forward_cone=0.5, generator=g,
                          side_share=0.4, side_cone=0.5)
    speed = v.norm(dim=1)
    assert speed.min() >= 0.55 - 1e-5 and speed.max() <= 1.1 + 1e-5, (speed.min(), speed.max())
    rel = torch.atan2(v[:, 1], v[:, 0]) - heading
    rel = torch.atan2(torch.sin(rel), torch.cos(rel))
    unif = 0.4 * 0.5 / np.pi  # the uniform part inside one 1-rad cone
    for centre, share in ((0.0, 0.2), (np.pi / 2, 0.2), (-np.pi / 2, 0.2), (np.pi, 0.0)):
        d = torch.atan2(torch.sin(rel - centre), torch.cos(rel - centre)).abs()
        got = (d <= 0.5).float().mean().item()
        assert abs(got - (share + unif)) < 0.01, (centre, got, share + unif)
    push = torch.tensor([ev._NEVER, 100, 50])
    m = ev.recovering(150, push, 100)
    assert m.tolist() == [False, True, False], m
    print("push + recovery ok")


if __name__ == "__main__":
    test_contract()
    test_delay_index()
    test_clip_falls()
    test_deploy_clips_fixed_legs()
    test_push_and_recovery()
