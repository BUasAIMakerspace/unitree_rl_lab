"""Compatibility with Isaac Lab v3.0.0 (tag, 2026-10-19), the install on SPIKE-A.

unitree_rl_lab's scripts import `isaaclab_tasks.utils.hydra.hydra_task_config`, which v3.0.0 does not have (found in
T11, 2026-12-04: ImportError). v3.0.0 resolves env + agent configs with `isaaclab_tasks.utils.resolve_task_config`
(Hydra overrides read from sys.argv, presets applied); this decorator wraps it with the old calling convention:
`@hydra_task_config(task, entry_point)` on `main(env_cfg, agent_cfg)`, called as `main()`.
"""

from __future__ import annotations

import functools


def hydra_task_config(task_name: str, agent_cfg_entry_point: str, play_mode: bool = False):
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            from isaaclab_tasks.utils import resolve_task_config

            env_cfg, agent_cfg = resolve_task_config(task_name, agent_cfg_entry_point, play_mode=play_mode)
            return func(env_cfg, agent_cfg, *args, **kwargs)

        return wrapper

    return decorator
