"""Happy mode for George (spike-a/SPEC_happy_mode.md): episodic gesture policy for g1_ctrl's episodic state."""

import gymnasium as gym

gym.register(
    id="Unitree-G1-29dof-Happy",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.happy_env_cfg:HappyEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.happy_env_cfg:HappyPlayEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:HappyPPORunnerCfg",
    },
)

# Reward / curriculum sweep variants (happy_env_cfg.py, 2026-12-09); same agent, same play config
for _suffix, _cfg in (("Easy", "HappyEasyEnvCfg"), ("Loose", "HappyLooseEnvCfg"), ("Loose-Ramp", "HappyLooseRampEnvCfg"),
                      ("Loose-Ramp-Legs", "HappyLooseRampLegsEnvCfg"),
                      ("Loose-Ramp-Legs-Soft", "HappyLooseRampLegsSoftEnvCfg"),
                      ("Loose-Ramp-Legs-Catch", "HappyLooseRampLegsCatchEnvCfg"),
                      ("Loose-Ramp-Legs-Catch-Side", "HappyLooseRampLegsCatchSideEnvCfg"),
                      ("Loose-Ramp-Legs-Catch-Side-Calm", "HappyLooseRampLegsCatchSideCalmEnvCfg"),
                      ("Loose-Ramp-Legs-Catch-Side-Calm-Long", "HappyLooseRampLegsCatchSideCalmLongEnvCfg")):
    gym.register(
        id=f"Unitree-G1-29dof-Happy-{_suffix}",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.happy_env_cfg:{_cfg}",
            "play_env_cfg_entry_point": f"{__name__}.happy_env_cfg:HappyPlayEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:HappyPPORunnerCfg",
        },
    )
