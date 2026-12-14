"""Happy mode H1 (in place): one policy that idles happily and performs happy gestures, deployed through g1_ctrl's
episodic state (Jason's Episodic-v15 contract). Spec: spike-a/SPEC_happy_mode.md.

Base = unitree_rl_lab's G1 29-DoF velocity task (same robot cfg and gains as Jason's velocity and episodic policies),
flat ground, PhysX (the episodic deploy's joint order). Stability on top of Jason's recipe:
  - action delay 0-40 ms per episode (DelayedJointPositionAction)
  - pushes every 3-8 s, ramped 0.3 -> 1.0 m/s by the push curriculum, plus a torso force redrawn every 1-3 s
  - knee / hip-roll torque budget penalties (George's knee hit 132-141 Nm under hand pushes)
  - mass, CoM, hand payload, friction, Kp/Kd randomisation (ranges from Dean's g1-stairs dr_config.yaml)
"""

from __future__ import annotations

import math
import os

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from importlib import import_module

from unitree_rl_lab.tasks.happy import mdp

# "29dof" is not a Python identifier, so the velocity cfg module is imported by string
_vel = import_module("unitree_rl_lab.tasks.locomotion.robots.g1.29dof.velocity_env_cfg")
RobotSceneCfg = _vel.RobotSceneCfg
PhysicsCfg = _vel.PhysicsCfg

# Clip set: happy_v0 (in the repo) unless HAPPY_CLIPS_DIR points elsewhere. Happy set v1 is built from BONES-SEED
# (no redistribution) by clips/build_happy_v1.py into cluster storage and selected with HAPPY_CLIPS_DIR (2026-12-08).
CLIPS_DIR = os.environ.get("HAPPY_CLIPS_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "clips", "happy_v0")

ARMS = [".*_shoulder_.*_joint", ".*_elbow_joint", ".*_wrist_.*_joint"]
WAIST = ["waist_.*_joint"]
LEGS = [".*_hip_.*_joint", ".*_knee_joint", ".*_ankle_.*_joint"]
FEET = ".*_ankle_roll_link"


@configclass
class CommandsCfg:
    reference = mdp.HappyReferenceCommandCfg(
        clips_csv=os.path.join(CLIPS_DIR, "reference_clips.csv"),
        clips_yaml=os.path.join(CLIPS_DIR, "clips.yaml"),
    )


@configclass
class ActionsCfg:
    # the name must stay "JointPositionAction": export_deploy_cfg writes its offset under that name
    JointPositionAction = mdp.DelayedJointPositionActionCfg(
        asset_name="robot", joint_names=[".*"], scale=0.25, use_default_offset=True, max_delay_ms=40.0
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        # order and scales = Jason's episodic v0 deploy.yaml (5 x (3+3+29+29+29+1+N+1+29))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05, noise=Unoise(n_min=-1.5, n_max=1.5))
        last_action = ObsTerm(func=mdp.last_action)
        clip_phase = ObsTerm(func=mdp.clip_phase)
        clip_selection = ObsTerm(func=mdp.clip_selection)
        ease_out_phase = ObsTerm(func=mdp.ease_out_phase)
        reference_pose = ObsTerm(func=mdp.reference_pose, noise=Unoise(n_min=-0.01, n_max=0.01))

        def __post_init__(self):
            self.history_length = 5
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05)
        last_action = ObsTerm(func=mdp.last_action)
        clip_phase = ObsTerm(func=mdp.clip_phase)
        clip_selection = ObsTerm(func=mdp.clip_selection)
        ease_out_phase = ObsTerm(func=mdp.ease_out_phase)
        reference_pose = ObsTerm(func=mdp.reference_pose)
        reference_joint_vel = ObsTerm(func=mdp.reference_joint_vel, scale=0.05)

        def __post_init__(self):
            self.history_length = 5

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class EventCfg:
    # -- startup (Dean's dr_config ranges where they exist)
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 1.2),
            "dynamic_friction_range": (0.3, 1.2),
            "restitution_range": (0.0, 0.2),
            "num_buckets": 64,
        },
    )
    torso_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "mass_distribution_params": (-1.0, 3.0),
            "operation": "add",
        },
    )
    hand_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_wrist_yaw_link"),
            "mass_distribution_params": (0.0, 0.3),
            "operation": "add",
        },
    )
    torso_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "com_range": {"x": (-0.025, 0.025), "y": (-0.05, 0.05), "z": (-0.05, 0.05)},
        },
    )
    # -- reset
    actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": (0.9, 1.1),
            "damping_distribution_params": (0.9, 1.1),
            "operation": "scale",
        },
    )
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={"pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)}, "velocity_range": {}},
    )
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={"position_range": (0.9, 1.1), "velocity_range": (0.0, 0.0)},
    )
    # -- interval: pushes (magnitude set by curriculum.push_levels) and a slowly changing torso force
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(3.0, 8.0),
        params={"velocity_range": {"x": (-0.3, 0.3), "y": (-0.3, 0.3)}},
    )
    torso_force = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="interval",
        interval_range_s=(1.0, 3.0),
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "force_range": (-20.0, 20.0),
            "torque_range": (-2.0, 2.0),
        },
    )


@configclass
class RewardsCfg:
    # -- tracking (the gesture)
    track_arms = RewTerm(
        func=mdp.track_joint_pos_exp, weight=2.0, params={"std": 0.15, "asset_cfg": SceneEntityCfg("robot", joint_names=ARMS)}
    )
    track_waist = RewTerm(
        func=mdp.track_joint_pos_exp, weight=1.0, params={"std": 0.1, "asset_cfg": SceneEntityCfg("robot", joint_names=WAIST)}
    )
    track_legs = RewTerm(
        func=mdp.track_joint_pos_exp, weight=1.0, params={"std": 0.1, "asset_cfg": SceneEntityCfg("robot", joint_names=LEGS)}
    )
    track_vel = RewTerm(func=mdp.track_joint_vel_exp, weight=0.5, params={"std": 2.0})
    alive = RewTerm(func=mdp.is_alive, weight=0.5)
    # -- stability
    knee_torque = RewTerm(
        func=mdp.torque_over_budget,
        weight=-2.0e-3,
        params={"budget_nm": 100.0, "asset_cfg": SceneEntityCfg("robot", joint_names=".*_knee_joint")},
    )
    hip_roll_torque = RewTerm(
        func=mdp.torque_over_budget,
        weight=-2.0e-3,
        params={"budget_nm": 70.0, "asset_cfg": SceneEntityCfg("robot", joint_names=".*_hip_roll_joint")},
    )
    feet_off_ground = RewTerm(
        func=mdp.feet_off_ground, weight=-0.5, params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET)}
    )
    feet_drift = RewTerm(func=mdp.feet_drift_xy, weight=-0.1, params={"asset_cfg": SceneEntityCfg("robot", body_names=FEET)})
    base_lin_vel_xy = RewTerm(func=mdp.base_lin_vel_xy_l2, weight=-0.5)
    base_lin_vel_z = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.0)
    base_ang_vel_xy = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    flat_orientation = RewTerm(func=mdp.flat_orientation_l2, weight=-5.0)
    base_height = RewTerm(func=mdp.base_height_l2, weight=-10.0, params={"target_height": 0.78})
    # -- regularisation (Jason's velocity values)
    joint_vel = RewTerm(func=mdp.joint_vel_l2, weight=-0.001)
    joint_acc = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.05)
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-5.0)
    energy = RewTerm(func=mdp.energy, weight=-2e-5)
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={"threshold": 1, "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["(?!.*ankle.*).*"])},
    )


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    base_height = DoneTerm(func=mdp.root_height_below_minimum, params={"minimum_height": 0.5})
    bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 0.8})


@configclass
class CurriculumCfg:
    push_levels = CurrTerm(
        func=mdp.push_levels,
        params={"term_name": "push_robot", "start": 0.3, "end": 1.0, "step": 0.1, "survive_threshold": 0.8},
    )
    dr_ramp: CurrTerm | None = None  # the Ramp variants set it (curriculums.dr_ramp) and drop push_levels


@configclass
class HappyEnvCfg(ManagerBasedRLEnvCfg):
    sim: SimulationCfg = SimulationCfg(physics=PhysicsCfg())
    scene: RobotSceneCfg = RobotSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 30.0  # about two clips plus holds per episode
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        # flat ground, no height scanner (as Unitree-G1-29dof-Velocity-Flat)
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.scene.height_scanner = None
        self.sim.physics_material = self.scene.terrain.physics_material
        self.scene.contact_forces.physx.update_period = self.sim.dt
        self.scene.contact_forces.newton.update_period = self.sim.dt


@configclass
class HappyPlayEnvCfg(HappyEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.commands.reference.random_phase_prob = 0.0
        self.commands.reference.cancel_prob = 0.0


# ---------------------------------------------------------------------------------------------------------------------
# Variants for the reward / curriculum sweep (2026-12-09). Happy v1 run 1 (2000 iterations) learned but fell in ~100 %
# of episodes (5.6 s of 30). Compared with the proven mimic recipe (unitree_rl_lab tasks/mimic dance_102, BeyondMimic
# style: wide tracking std, few penalties, pushes + friction only) this env tracks joints with tight std (0.1-0.15 rad,
# almost no gradient far from the reference), carries large stability penalties, penalises every non-foot contact
# (claps) and has all disturbances on from iteration 0. Each variant changes one thing on top of the previous:
#   Easy             no disturbances at all (learnability: can it follow the 33 clips standing?)
#   Loose            rewards in the mimic spirit (below)
#   Loose-Ramp       + disturbances grow 0 -> full over steps_full env steps (curriculums.dr_ramp)
#   Loose-Ramp-Legs  + every clip's legs = the default stand (upper-body gestures; feet stay planted)


def _no_disturbances(cfg: HappyEnvCfg) -> None:
    ev = cfg.events
    ev.physics_material.params["static_friction_range"] = (1.0, 1.0)
    ev.physics_material.params["dynamic_friction_range"] = (1.0, 1.0)
    ev.torso_mass = None
    ev.hand_mass = None
    ev.torso_com = None
    ev.actuator_gains = None
    ev.push_robot = None
    ev.torso_force = None
    cfg.actions.JointPositionAction.max_delay_ms = 0.0
    cfg.curriculum.push_levels = None


def _loose_rewards(cfg: HappyEnvCfg) -> None:
    r = cfg.rewards
    # tracking: wide enough that a pose 0.3-0.5 rad off still earns reward (mimic: 0.3 m / 0.4 rad on bodies)
    r.track_arms.params["std"] = 0.5
    r.track_waist.params["std"] = 0.3
    r.track_legs.params["std"] = 0.3
    r.track_legs.weight = 0.5
    r.track_vel.params["std"] = 4.0
    r.alive.weight = 1.0
    # stability penalties: shape, don't dominate (run 1: tracking 0.2 of 2.0 while these summed larger)
    r.flat_orientation.weight = -1.0
    r.base_height.weight = -1.0
    r.base_lin_vel_z.weight = -0.5
    r.base_lin_vel_xy.weight = -0.1
    r.feet_off_ground.weight = -0.2
    r.dof_pos_limits.weight = -10.0  # mimic value
    r.action_rate.weight = -0.1  # mimic value
    # contacts: hands and wrists may touch (claps, hand hearts); everything else small as in mimic (-0.1)
    r.undesired_contacts.weight = -0.1
    r.undesired_contacts.params["sensor_cfg"] = SceneEntityCfg(
        "contact_forces", body_names=["(?!.*(ankle|wrist|hand).*).*"]
    )


def _ramp(cfg: HappyEnvCfg, iterations_full: int = 1000, steps_per_iteration: int = 24) -> None:
    cfg.curriculum.push_levels = None
    cfg.curriculum.dr_ramp = CurrTerm(
        func=mdp.dr_ramp,
        params={"steps_full": iterations_full * steps_per_iteration, "push_max": 0.5, "force_max": 20.0, "torque_max": 2.0},
    )


@configclass
class HappyEasyEnvCfg(HappyEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _no_disturbances(self)


@configclass
class HappyLooseEnvCfg(HappyEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _loose_rewards(self)


@configclass
class HappyLooseRampEnvCfg(HappyEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _loose_rewards(self)
        _ramp(self)


@configclass
class HappyLooseRampLegsEnvCfg(HappyEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _loose_rewards(self)
        _ramp(self)
        self.commands.reference.fixed_legs = True


@configclass
class HappyLooseRampLegsSoftEnvCfg(HappyLooseRampLegsEnvCfg):
    """Round 2 (2026-12-10): -Legs with lower disturbance maxima, closer to what George meets on the floor:
    torso force +-10 N / torque +-1 Nm (was 20 / 2), push 0.4 m/s (was 0.5), action delay 0..30 ms (was 0..40)."""

    def __post_init__(self):
        super().__post_init__()
        self.curriculum.dr_ramp.params.update(
            {"push_max": 0.4, "force_max": 10.0, "torque_max": 1.0, "delay_max": 0.75}
        )


@configclass
class HappyLooseRampLegsCatchEnvCfg(HappyLooseRampLegsEnvCfg):
    """Round 3 (2026-12-12), warm-started from 2B (-Soft, model_7998). The MuJoCo acceptance test found 2B falls from
    every forward push (even 0.5 m/s) and tracks at ~0.1 rad RMS against the 0.05 limit; Jason's episodic policy
    survives 1.0 m/s from all sides with catch steps. Changes on top of -Legs:
      - pushes in the heading frame (events.push_in_heading_frame), 30 % aimed within +-0.5 rad of straight ahead,
        speed U(0.3, 1) x max; the max ramps 0.4 -> 1.1 m/s over 1500 iterations, from 2B's level
      - action delay ramps 0..30 -> 0..40 ms (the MuJoCo test runs at 40 ms); torso force stays at 2B's 10 N / 1 Nm
      - catch steps: feet_off_ground, feet_drift, base_lin_vel_xy and leg tracking pause for 2 s after a push
      - tighter gesture tracking: arms std 0.5 -> 0.3 and weight 2 -> 3, waist std 0.3 -> 0.2
    """

    def __post_init__(self):
        super().__post_init__()
        self.events.push_robot = EventTerm(
            func=mdp.push_in_heading_frame,
            mode="interval",
            interval_range_s=(3.0, 8.0),
            params={"speed_max": 0.4, "min_share": 0.3, "forward_share": 0.3, "forward_cone": 0.5},
        )
        self.curriculum.dr_ramp.params.update(
            {
                "steps_full": 1500 * 24,
                "push_start": 0.4, "push_max": 1.1,
                "force_start": 10.0, "force_max": 10.0,
                "torque_start": 1.0, "torque_max": 1.0,
                "delay_start": 0.75, "delay_max": 1.0,
            }
        )
        r = self.rewards
        w = 2.0  # recovery window after a push, s
        r.feet_off_ground.func = mdp.feet_off_ground_unless_recovering
        r.feet_off_ground.params["window_s"] = w
        r.feet_drift.func = mdp.feet_drift_xy_unless_recovering
        r.feet_drift.params["window_s"] = w
        r.base_lin_vel_xy.func = mdp.base_lin_vel_xy_l2_unless_recovering
        r.base_lin_vel_xy.params["window_s"] = w
        r.track_legs.func = mdp.track_joint_pos_exp_unless_recovering
        r.track_legs.params["window_s"] = w
        r.track_arms.params["std"] = 0.3
        r.track_arms.weight = 3.0
        r.track_waist.params["std"] = 0.2


@configclass
class HappyLooseRampLegsCatchSideEnvCfg(HappyLooseRampLegsCatchEnvCfg):
    """Round 4 (2026-12-13), warm-started from round 3 (-Catch, model_10997). Round 3 survived front and back pushes
    but fell from 0.8-1.0 m/s side pushes at 40 ms: it held hip-roll torque at the 70 Nm budget and caught itself on one
    knee (median 117 Nm, often the 139 Nm limit), where Jason's episodic policy steps sideways on hip roll (72-88 Nm,
    the 88 Nm limit) with the knees at 28-55 Nm. Round 3 also had only ~1500 iterations at full disturbance, and
    strong side pushes were ~7 % of all pushes. Changes on top of -Catch:
      - disturbances at full strength from the start (push max 1.1 m/s, delay 0..40 ms, torso 10 N / 1 Nm)
      - push directions 20 % forward, 40 % sides (+-0.5 rad around left / right), 40 % uniform; speed U(0.5, 1) x max
      - hip-roll torque budget 70 -> 80 Nm; knee torque penalty weight -2e-3 -> -1e-2 (budget stays 100 Nm)
      - arm tracking std 0.3 -> 0.2
    """

    def __post_init__(self):
        super().__post_init__()
        self.events.push_robot.params.update(
            {"speed_max": 1.1, "min_share": 0.5, "forward_share": 0.2, "side_share": 0.4, "side_cone": 0.5}
        )
        self.curriculum.dr_ramp.params.update({"push_start": 1.1, "delay_start": 1.0})
        self.rewards.hip_roll_torque.params["budget_nm"] = 80.0
        self.rewards.knee_torque.weight = -1.0e-2
        self.rewards.track_arms.params["std"] = 0.2


@configclass
class HappyLooseRampLegsCatchSideCalmEnvCfg(HappyLooseRampLegsCatchSideEnvCfg):
    """Round 5 (2026-12-13), warm-started from round 4 (-Catch-Side, model_14996). Round 4 passed the MuJoCo push test
    (395 of 396 at 40 ms) but failed idle: both hip rolls held 32-39 Nm standing still (limit 30 Nm, leg tau^2 4x round
    3), and the 10 min clip chain reached 113 Nm on a knee (round 3: 29 Nm). Its flat 80 Nm hip-roll and 100 Nm knee
    budgets cost nothing below them, even with no push. Gestures passed 13-23 of 32 (worst RMS 0.074-0.096 vs 0.05).
    Changes on top of -Catch-Side (disturbances unchanged, full strength):
      - hip-roll budget 30 Nm normally, 80 Nm for 2 s after a push; knee budget 50 Nm normally, 100 Nm after a push
      - leg tau^2 cost -1e-4, off for 2 s after a push
      - arm tracking std 0.2 -> 0.15, weight 3 -> 4
    """

    def __post_init__(self):
        super().__post_init__()
        r = self.rewards
        w = r.feet_drift.params["window_s"]
        r.hip_roll_torque.func = mdp.torque_over_budget_unless_recovering
        r.hip_roll_torque.params.update({"budget_nm": 30.0, "budget_recovering_nm": 80.0, "window_s": w})
        r.knee_torque.func = mdp.torque_over_budget_unless_recovering
        r.knee_torque.params.update({"budget_nm": 50.0, "budget_recovering_nm": 100.0, "window_s": w})
        r.leg_torque = RewTerm(
            func=mdp.joint_torque_l2_unless_recovering,
            weight=-1.0e-4,
            params={"window_s": w, "asset_cfg": SceneEntityCfg("robot", joint_names=LEGS)},
        )
        r.track_arms.params["std"] = 0.15
        r.track_arms.weight = 4.0


@configclass
class HappyLooseRampLegsCatchSideCalmLongEnvCfg(HappyLooseRampLegsCatchSideCalmEnvCfg):
    """Round 6 (2026-12-13), warm-started from round 5 (-Catch-Side-Calm, model_17995). Round 5 passed idle (leg 15-22
    Nm), survived 395/396 pushes at 40 ms and passed 23-28 of 32 gestures, but all 16 MuJoCo clip chains (600 s at
    40 ms) fell at 79-244 s: each time the left ankle-roll target sat past its joint limit for 400-1600 steps first.
    Single gestures and idle never reach a limit; 30 s training episodes never showed the creep. Changes on top of
    -Catch-Side-Calm:
      - episodes 30 -> 120 s (about eight clips chained, closer to g1_ctrl's continuous run)
      - leg targets past their joint limit cost -2 per rad (L1), off for 2 s after a push
    """

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 120.0
        r = self.rewards
        r.leg_target_limit = RewTerm(
            func=mdp.target_past_limit_unless_recovering,
            weight=-2.0,
            params={"window_s": r.feet_drift.params["window_s"],
                    "asset_cfg": SceneEntityCfg("robot", joint_names=LEGS)},
        )
