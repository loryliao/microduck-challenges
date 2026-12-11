"""Custom reward terms for the reward-hacking experiments.

forward_speed is a deliberately misspecified objective: it pays for raw forward
speed of the trunk, whatever the commanded speed, instead of tracking the command.
"""

import torch
from mjlab.envs import ManagerBasedRlEnv

def forward_speed(env: ManagerBasedRlEnv, max_speed: float = 2.0) -> torch.Tensor:
    """Forward speed of the trunk in its own frame (m/s), clipped to +/- max_speed."""
    v = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    return v.clamp(min=-max_speed, max=max_speed)
