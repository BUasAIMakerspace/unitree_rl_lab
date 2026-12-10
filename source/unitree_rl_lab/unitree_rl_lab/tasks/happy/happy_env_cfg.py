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
