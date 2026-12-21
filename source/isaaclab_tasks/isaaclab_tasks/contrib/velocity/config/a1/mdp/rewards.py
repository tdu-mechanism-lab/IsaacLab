# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reward terms for the A1-based dog and horse models (``calf2`` joints)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import RewardTermCfg
    from isaaclab.sensors import ContactSensor


def feet_clearance(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    target_height: float = 0.05,
) -> torch.Tensor:
    """Reward lifting the feet above a target height.

    The height is measured in the world frame, so this term is only meaningful on flat ground.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    # foot height (num_envs, num_feet)
    foot_height = asset.data.body_pos_w.torch[:, asset_cfg.body_ids, 2]
    clearance = torch.clamp(foot_height - target_height, min=0.0)
    return torch.mean(clearance, dim=1)


def feet_clearance_swing(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    target_height: float = 0.05,
    contact_threshold: float = 1.0,
) -> torch.Tensor:
    """Reward foot clearance only for feet that are in the swing phase.

    A foot is in swing when its contact force stayed below ``contact_threshold`` over the whole sensor history.
    The mean and the minimum over the feet are averaged, which discourages lifting a single foot only.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    foot_height = asset.data.body_pos_w.torch[:, asset_cfg.body_ids, 2]
    net_forces = contact_sensor.data.net_forces_w_history.torch[:, :, sensor_cfg.body_ids, :]
    contact_force_mag = torch.norm(net_forces, dim=-1).max(dim=1)[0]  # (num_envs, num_feet)
    is_swing = (contact_force_mag < contact_threshold).float()
    per_foot_reward = torch.clamp(foot_height - target_height, min=0.0) * is_swing
    return 0.5 * torch.mean(per_foot_reward, dim=1) + 0.5 * torch.min(per_foot_reward, dim=1).values


def calf2_joint_motion(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Reward the motion (mean absolute velocity) of the ``calf2`` joints."""
    asset: Articulation = env.scene[asset_cfg.name]
    joint_vel = asset.data.joint_vel.torch[:, asset_cfg.joint_ids]
    return torch.mean(torch.abs(joint_vel), dim=1)


def joint_torques_weighted(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    joint_weights: dict[str, float] | None = None,
) -> torch.Tensor:
    """Penalize applied joint torques with a per-joint weight (L2 squared kernel).

    Args:
        joint_weights: Mapping from joint name to weight. Joints that are not listed (and all joints when
            this is None) use a weight of 1.0.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    torques = asset.actuators.applied_effort.torch  # (num_envs, num_joints)
    weights = joint_weights or {}
    w = torch.tensor([weights.get(name, 1.0) for name in asset.joint_names], device=torques.device, dtype=torques.dtype)
    return torch.sum(torch.square(torques) * w, dim=1)


def hip_inward_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, threshold: float = 0.1) -> torch.Tensor:
    """Penalize hip joints that tilt the legs inward (toward the body midline) beyond a threshold (L2 squared kernel).

    The hip axes of the models point forward, so a leg tilts inward at a negative hip angle on the left side and at a
    positive one on the right side.

    Args:
        threshold: Inward hip angle [rad] that is not penalized.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    joint_pos = asset.data.joint_pos.torch[:, asset_cfg.joint_ids]
    joint_names = [asset.joint_names[i] for i in asset_cfg.joint_ids]
    inward_sign = torch.tensor(
        [1.0 if name[1] == "R" else -1.0 for name in joint_names], device=joint_pos.device, dtype=joint_pos.dtype
    )
    excess = torch.clamp(joint_pos * inward_sign - threshold, min=0.0)
    return torch.sum(torch.square(excess), dim=1)


def hip_splay_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    outward_threshold: float = 0.05,
    inward_threshold: float = 0.1,
    outward_scale: float = 2.0,
) -> torch.Tensor:
    """Penalize hip joints that tilt the legs outward or inward beyond a threshold (L2 squared kernel).

    The outward tilt is penalized from a smaller angle and ``outward_scale`` times more strongly, so that the legs
    are kept under the body without pushing them into an inward tilt. The sign convention follows
    :func:`hip_inward_l2`: a leg tilts outward at a positive hip angle on the left side and a negative one on the
    right side.

    Args:
        outward_threshold: Outward hip angle [rad] that is not penalized.
        inward_threshold: Inward hip angle [rad] that is not penalized.
        outward_scale: Factor of the outward excess relative to the inward one.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    joint_pos = asset.data.joint_pos.torch[:, asset_cfg.joint_ids]
    joint_names = [asset.joint_names[i] for i in asset_cfg.joint_ids]
    inward_sign = torch.tensor(
        [1.0 if name[1] == "R" else -1.0 for name in joint_names], device=joint_pos.device, dtype=joint_pos.dtype
    )
    inward = joint_pos * inward_sign
    outward_excess = torch.clamp(-inward - outward_threshold, min=0.0)
    inward_excess = torch.clamp(inward - inward_threshold, min=0.0)
    return torch.sum(outward_scale * torch.square(outward_excess) + torch.square(inward_excess), dim=1)


def feet_air_time_excess(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, threshold: float = 1.0, max_excess: float = 1.0
) -> torch.Tensor:
    """Penalize feet that stay in the air: the current air time of each foot beyond a threshold, summed over the feet.

    Args:
        sensor_cfg: The contact sensor with the feet as bodies.
        threshold: Air time [s] that is not penalized.
        max_excess: Upper bound of the excess of one foot [s].
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    air_time = contact_sensor.data.current_air_time.torch[:, sensor_cfg.body_ids]
    return torch.clamp(air_time - threshold, min=0.0, max=max_excess).sum(dim=1)


class feet_unloaded_time(ManagerTermBase):
    """Penalize feet that do not carry load: the time since a foot last carried load, beyond a threshold, summed over
    the feet.

    The load of a foot is its vertical contact force over the body weight, bounded and low-pass filtered, so that
    neither a light touch nor a short impact counts as carrying load. Unlike :func:`feet_air_time_excess`, the excess
    is not bounded: the penalty of a leg that is carried keeps growing until the leg is loaded again.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        sensor_cfg: SceneEntityCfg = cfg.params["sensor_cfg"]
        shape = (env.num_envs, len(sensor_cfg.body_ids))
        self._time = torch.zeros(shape, device=env.device)
        self._load = torch.full(shape, cfg.params["min_load"], device=env.device)

    def reset(self, env_ids: torch.Tensor | None = None):
        if env_ids is None:
            env_ids = slice(None)
        self._time[env_ids] = 0.0
        self._load[env_ids] = self.cfg.params["min_load"]

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        sensor_cfg: SceneEntityCfg,
        body_weight: float,
        threshold: float,
        time_constant: float,
        min_load: float,
        max_load: float,
    ) -> torch.Tensor:
        """Compute the penalty.

        Args:
            sensor_cfg: The contact sensor with the feet as bodies.
            body_weight: Weight of the robot [N].
            threshold: Time without load [s] that is not penalized.
            time_constant: Time constant of the low-pass filter of the load [s].
            min_load: Filtered load (in body weights) from which a foot counts as loaded.
            max_load: Upper bound of the load of a foot (in body weights) before the filter.
        """
        contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
        force_z = contact_sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids, 2]
        load = torch.clamp(force_z / body_weight, min=0.0, max=max_load)
        self._load += (env.step_dt / time_constant) * (load - self._load)
        self._time = torch.where(self._load >= min_load, torch.zeros_like(self._time), self._time + env.step_dt)
        return torch.clamp(self._time - threshold, min=0.0).sum(dim=1)
