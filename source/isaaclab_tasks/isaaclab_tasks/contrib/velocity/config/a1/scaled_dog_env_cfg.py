# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Velocity-tracking environments for the scaled dog models of the morph scaling kit (``dog_model``).

* ``dog_ref``: the headless dog built from the model of Stark et al. (2021), 13.38 kg, fore leg 0.4 m, A1 actuators.
* ``dog_S``: the same shape, 48.12 kg: the real dog scaled up to a 0.4 m fore leg at constant density.
* ``dog_R``: the real dog (beagle, 13.8 kg, fore leg 0.264 m).

The tasks are those of the scaled horse models (:mod:`.scaled_horse_env_cfg`) with the dog assets: the same rewards,
terminations and conversions of the settings that carry a mass, length or time dimension. The actuator parameters
are those of the kit (``dog_model/report.md``, ``params.json``): the gains, the joint velocity limit and the
armature keep their dimensionless values, and the per-joint torque limits of R come from the muscle data of
Williams et al. (2008). The default pose is the pose of the source model (``dog_model/README.md``), in the joint
convention of the URDF (0 = straight leg).

The URDFs are converted to USD with the Isaac Sim URDF importer (floating base); ``<model>_fixed.usda`` gives the
massless ``base_link`` a small mass. Override the asset folder with the ``ISAACLAB_DOG_SCALE_USD_DIR`` environment
variable.
"""

import math
import os

import isaaclab.envs.mdp as base_mdp
from isaaclab.actuators import DCMotorCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass, replace

from . import mdp
from .legged_model_env_cfg import UnitreeA1HorseNoheadLimitsPPORunnerCfg, UnitreeA1HorseNoheadLimitsRoughEnvCfg
from .scaled_horse_env_cfg import _scale_length_time, _scale_mass, _scale_rewards

_USD_DIR = os.environ.get("ISAACLAB_DOG_SCALE_USD_DIR", "/home/t-yajima/ダウンロード/dog_model/usd")

# reference model (the anchor of the scaling)
_REF_MASS = 13.381004000379999
_REF_LEG = 0.4
_REF_STIFFNESS = 25.0
_REF_DAMPING = 0.5
_REF_VELOCITY_LIMIT = 21.0
_REF_EFFORT = 33.5
_REF_ARMATURE = 0.01
# S and R
_S_MASS = 48.12086980031521
_R_MASS = 13.8
_R_LEG = 0.26378

# per-joint torque limits of R [N m] (muscle moments of Williams et al. 2008; the hip abduction from the torque law)
_R_EFFORT = {
    ".*_hip_joint": 22.55,
    "F[L,R]_thigh_joint": 44.574,
    "F[L,R]_calf_joint": 29.946,
    "F[L,R]_calf2_joint": 15.732,
    "R[L,R]_thigh_joint": 71.208,
    "R[L,R]_calf_joint": 44.712,
    "R[L,R]_calf2_joint": 36.846,
}

_JOINT_POS = {
    ".*_hip_joint": 0.0,
    "F[L,R]_thigh_joint": math.radians(45.0),
    "F[L,R]_calf_joint": -math.radians(180.0 - 130.3),
    "F[L,R]_calf2_joint": -0.6178,
    "R[L,R]_thigh_joint": -math.radians(12.7),
    "R[L,R]_calf_joint": math.radians(180.0 - 146.3),
    "R[L,R]_calf2_joint": -math.radians(180.0 - 119.7),
}
"""Default pose [rad]: the pose of the source model. Upper arm 45.0 deg behind the vertical, elbow 130.3 deg, carpus
at its extension limit (35.4 deg of hyperextension), thigh 12.7 deg ahead of the vertical, stifle 146.3 deg and
tarsus 119.7 deg."""

_REF_SPAWN_HEIGHT = 0.47
"""Spawn height of the reference model and S [m]. In the default pose the foot bottoms are 0.44 m below the root."""


def _set_dog(cfg: UnitreeA1HorseNoheadLimitsRoughEnvCfg, model: str, mass: float, leg: float, effort):
    """Use the ``model`` asset with the kit's actuator parameters for a model of ``mass`` and fore leg ``leg``."""
    mu, lam = mass / _REF_MASS, leg / _REF_LEG
    tau = math.sqrt(lam)
    velocity_limit = _REF_VELOCITY_LIMIT / tau
    robot = cfg.scene.robot
    robot.spawn = replace(robot.spawn, usd_path=f"{_USD_DIR}/{model}/{model}/{model}_fixed.usda")
    robot.init_state = replace(robot.init_state, pos=(0.0, 0.0, _REF_SPAWN_HEIGHT * lam), joint_pos=dict(_JOINT_POS))
    robot.actuators = {
        "base_legs": DCMotorCfg(
            joint_names_expr=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint", ".*_calf2_joint"],
            actuator_effort_limit=effort,
            saturation_effort=effort,
            actuator_velocity_limit=velocity_limit,
            joint_velocity_limit=velocity_limit,
            stiffness=_REF_STIFFNESS * mu * lam,
            damping=_REF_DAMPING * mu * lam * tau,
            friction=0.0,
            armature=_REF_ARMATURE * mu * lam * lam,
        )
    }


@configclass
class UnitreeA1DogScaleRefRoughEnvCfg(UnitreeA1HorseNoheadLimitsRoughEnvCfg):
    """Reference model (``dog_ref``): the headless horse task with the dog asset and pose."""

    def __post_init__(self):
        super().__post_init__()

        _set_dog(self, "dog_ref", _REF_MASS, _REF_LEG, _REF_EFFORT)


@configclass
class UnitreeA1DogScaleSRoughEnvCfg(UnitreeA1HorseNoheadLimitsRoughEnvCfg):
    """0.4 m model S (``dog_S``): the shape of the reference model, 3.596 times its mass, scaled actuators."""

    def __post_init__(self):
        super().__post_init__()

        f = (_S_MASS / _R_MASS) * (_REF_LEG / _R_LEG)
        _set_dog(self, "dog_S", _S_MASS, _REF_LEG, {k: v * f for k, v in _R_EFFORT.items()})
        mu = _S_MASS / _REF_MASS
        _scale_mass(self, mu)
        for name in ("dof_torques_l2", "feet_torque"):
            getattr(self.rewards, name).weight /= mu * mu


@configclass
class UnitreeA1DogScaleRRoughEnvCfg(UnitreeA1HorseNoheadLimitsRoughEnvCfg):
    """Real-size model R (``dog_R``): 13.8 kg, fore leg 0.264 m, with the task converted to its size."""

    def __post_init__(self):
        super().__post_init__()

        mu, lam = _R_MASS / _REF_MASS, _R_LEG / _REF_LEG
        _set_dog(self, "dog_R", _R_MASS, _R_LEG, dict(_R_EFFORT))
        _scale_mass(self, mu)
        _scale_length_time(self, lam)
        _scale_rewards(self, mu, lam)


def _set_ref_strength(cfg: UnitreeA1HorseNoheadLimitsRoughEnvCfg, mass: float, leg: float):
    """Give every joint the torque limit of the reference model, scaled with ``M g L``."""
    effort = _REF_EFFORT * (mass / _REF_MASS) * (leg / _REF_LEG)
    cfg.scene.robot.actuators["base_legs"].actuator_effort_limit = effort
    cfg.scene.robot.actuators["base_legs"].saturation_effort = effort


@configclass
class UnitreeA1DogScaleSStrongRoughEnvCfg(UnitreeA1DogScaleSRoughEnvCfg):
    """S with the strength of the reference model in dimensionless terms (33.5 x 3.596 = 120.5 N m at every joint).

    The same torque limits as the ``Strong`` tasks of the scaled horse, for comparing the two species.
    """

    def __post_init__(self):
        super().__post_init__()

        _set_ref_strength(self, _S_MASS, _REF_LEG)


@configclass
class UnitreeA1DogScaleRStrongRoughEnvCfg(UnitreeA1DogScaleRRoughEnvCfg):
    """R with the strength of the reference model in dimensionless terms (33.5 x 1.031 x 0.659 = 22.8 N m at every
    joint).

    The same torque limits as the ``Strong`` tasks of the scaled horse, for comparing the two species.
    """

    def __post_init__(self):
        super().__post_init__()

        _set_ref_strength(self, _R_MASS, _R_LEG)


_WIDE_REAR_THIGH_UPPER = 0.35
"""Widened extension limit of the rear thigh joints [rad] (provisional): the thigh 20 deg behind the vertical."""
_WIDE_REAR_CALF_LOWER = 0.2
"""Widened extension limit of the rear calf joints [rad] (provisional): 22 deg beyond the default pose."""
_WIDE_FRONT_CALF2_POS = -0.44
"""Default angle of the front calf2 joints with the widened limits [rad] (provisional): 10 deg inside the extension
limit, and inside the soft limit of -0.485 rad."""
_LIMIT_PENALTY_WEIGHT = -2.0
"""Weight of the joint limit penalty (provisional)."""


def _widen_rear_limits(cfg: UnitreeA1HorseNoheadLimitsRoughEnvCfg):
    """Let the rear legs extend beyond the walking ranges of the kit and move the default pose off the limits.

    With the kit's limits every policy keeps the rear thigh joints on their extension limit (the thigh vertical) all
    the time and the rear calf joints on theirs for more than half of the time, so the rear legs do not push backward.
    The limits are overwritten at startup, the USD files keep the kit's values.
    """
    for name, joints, key, value in (
        ("rear_thigh_limits", "R[L,R]_thigh_joint", "upper_limit_distribution_params", _WIDE_REAR_THIGH_UPPER),
        ("rear_calf_limits", "R[L,R]_calf_joint", "lower_limit_distribution_params", _WIDE_REAR_CALF_LOWER),
    ):
        setattr(
            cfg.events,
            name,
            EventTerm(
                func=base_mdp.randomize_joint_parameters,
                mode="startup",
                params={
                    "asset_cfg": SceneEntityCfg("robot", joint_names=joints),
                    key: (value, value),
                    "operation": "abs",
                },
            ),
        )
    joint_pos = {**cfg.scene.robot.init_state.joint_pos, "F[L,R]_calf2_joint": _WIDE_FRONT_CALF2_POS}
    cfg.scene.robot.init_state = replace(cfg.scene.robot.init_state, joint_pos=joint_pos)


@configclass
class UnitreeA1DogScaleRefWideRoughEnvCfg(UnitreeA1DogScaleRefRoughEnvCfg):
    """Reference model with wider extension limits of the rear legs (:func:`_widen_rear_limits`)."""

    def __post_init__(self):
        super().__post_init__()

        _widen_rear_limits(self)


@configclass
class UnitreeA1DogScaleRefWideLimRoughEnvCfg(UnitreeA1DogScaleRefWideRoughEnvCfg):
    """:class:`UnitreeA1DogScaleRefWideRoughEnvCfg` with a penalty on joints beyond their soft limits.

    A joint resting on its limit carries the body without torque, which the torque penalties favor.
    """

    def __post_init__(self):
        super().__post_init__()

        self.rewards.dof_pos_limits.weight = _LIMIT_PENALTY_WEIGHT


_HORSE_USD_DIR = os.environ.get("ISAACLAB_HORSE_SCALE_USD_DIR", "/home/t-yajima/ダウンロード/horse_scale/usd")

_MAIN_RANGE_MARGIN = math.radians(20.0)
"""Angle by which both ends of the flexion joint ranges are widened in the main comparison [rad]."""
_MAIN_LIMIT_PENALTY = True
"""Whether the main comparison penalizes joints beyond their soft limits (weight :data:`_LIMIT_PENALTY_WEIGHT`)."""


def _apply_range_rule(cfg: UnitreeA1HorseNoheadLimitsRoughEnvCfg, limit_penalty: bool = _MAIN_LIMIT_PENALTY):
    """Range rule of the main comparison, the same for every species.

    Both ends of the ranges of the flexion joints (thigh, calf and calf2) of the four legs are widened by
    :data:`_MAIN_RANGE_MARGIN`. The hip abduction ranges and the default pose keep the kit's values. The limits are
    overwritten at startup, the USD files keep the kit's values.
    """
    cfg.events.flexion_limits = EventTerm(
        func=base_mdp.randomize_joint_parameters,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_thigh_joint", ".*_calf_joint", ".*_calf2_joint"]),
            "lower_limit_distribution_params": (-_MAIN_RANGE_MARGIN, -_MAIN_RANGE_MARGIN),
            "upper_limit_distribution_params": (_MAIN_RANGE_MARGIN, _MAIN_RANGE_MARGIN),
            "operation": "add",
        },
    )
    if limit_penalty:
        cfg.rewards.dof_pos_limits.weight = _LIMIT_PENALTY_WEIGHT


@configclass
class UnitreeA1DogScaleRefMainRoughEnvCfg(UnitreeA1DogScaleRefRoughEnvCfg):
    """Dog of the main comparison: the reference model with the range rule (:func:`_apply_range_rule`)."""

    def __post_init__(self):
        super().__post_init__()

        _apply_range_rule(self)


@configclass
class UnitreeA1HorseScaleRefMainRoughEnvCfg(UnitreeA1HorseNoheadLimitsRoughEnvCfg):
    """Horse of the main comparison: the task and the actuators of :class:`UnitreeA1DogScaleRefMainRoughEnvCfg`
    with the asset, the default pose and the spawn height of the horse reference model (``horse_ref``).

    Unlike :class:`.scaled_horse_env_cfg.UnitreeA1HorseScaleRefRoughEnvCfg` the armature is that of the dog (0.01).
    """

    def __post_init__(self):
        super().__post_init__()

        init_state = self.scene.robot.init_state
        _set_dog(self, "dog_ref", _REF_MASS, _REF_LEG, _REF_EFFORT)
        robot = self.scene.robot
        robot.spawn = replace(robot.spawn, usd_path=f"{_HORSE_USD_DIR}/horse_ref/horse_ref/horse_ref_fixed.usda")
        robot.init_state = init_state
        _apply_range_rule(self)


_AIR_EXCESS_WEIGHT = -1.0
"""Weight of the penalty on feet that stay in the air (:func:`mdp.feet_air_time_excess`)."""


def _add_air_penalty(cfg: UnitreeA1HorseNoheadLimitsRoughEnvCfg):
    """Penalize every foot by its current air time beyond 1 s (at most 1 s of excess per foot), the same for every
    species. A policy that carries one leg all the time loses 1.0 per second."""
    cfg.rewards.feet_air_excess = RewTerm(
        func=mdp.feet_air_time_excess,
        weight=_AIR_EXCESS_WEIGHT,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "threshold": 1.0,
            "max_excess": 1.0,
        },
    )


@configclass
class UnitreeA1DogScaleRefMainAirRoughEnvCfg(UnitreeA1DogScaleRefMainRoughEnvCfg):
    """Dog of the main comparison with the penalty on feet that stay in the air (:func:`_add_air_penalty`)."""

    def __post_init__(self):
        super().__post_init__()

        _add_air_penalty(self)


@configclass
class UnitreeA1HorseScaleRefMainAirRoughEnvCfg(UnitreeA1HorseScaleRefMainRoughEnvCfg):
    """Horse of the main comparison with the penalty on feet that stay in the air (:func:`_add_air_penalty`)."""

    def __post_init__(self):
        super().__post_init__()

        _add_air_penalty(self)


@configclass
class UnitreeA1DogScaleRefPPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_dog_scale_ref"


@configclass
class UnitreeA1DogScaleSPPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_dog_scale_s"


@configclass
class UnitreeA1DogScaleRPPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_dog_scale_r"


@configclass
class UnitreeA1DogScaleSStrongPPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_dog_scale_s_strong"


@configclass
class UnitreeA1DogScaleRStrongPPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_dog_scale_r_strong"


@configclass
class UnitreeA1DogScaleRefWidePPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_dog_scale_ref_wide"


@configclass
class UnitreeA1DogScaleRefWideLimPPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_dog_scale_ref_wide_lim"


@configclass
class UnitreeA1DogScaleRefMainPPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_dog_scale_ref_main"


@configclass
class UnitreeA1HorseScaleRefMainPPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_horse_scale_ref_main"


@configclass
class UnitreeA1DogScaleRefMainAirPPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_dog_scale_ref_main_air"


@configclass
class UnitreeA1HorseScaleRefMainAirPPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_horse_scale_ref_main_air"
