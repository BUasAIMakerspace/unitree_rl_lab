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
