# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Velocity-tracking environments for the real-size dog and horse models (``real_4cond``).

The models are named ``<species>_Real_<torque>_<width>``:

* ``Real``: the real size (beagle 13.8 kg with a 0.264 m fore leg, horse 702 kg with a 1.071 m fore leg).
* Torque limits. ``A1Tq``: the 33.5 N m of the A1 motor scaled with ``M g L``, the same at every joint.
  ``RatioTq``: the sum of ``A1Tq`` distributed over the flexion joints in the ratio of the measured joint moments,
  so that the mean of the three flexion joints of the fore legs and that of the hind legs equal ``A1Tq``.
  ``BodyRatioTq``: the same with the mean taken over the six flexion joints. ``BioTq``: the measured peak joint
  moments. The hip abduction limit is that of ``A1Tq`` except in ``BioTq``.
* Leg width. ``AnatW``: the anatomical width. ``A1W``: with the lateral offsets of the A1 hip link.

The tasks are those of the main comparison (:class:`.scaled_dog_env_cfg.UnitreeA1DogScaleRefMainRoughEnvCfg` and
:class:`.scaled_dog_env_cfg.UnitreeA1HorseScaleRefMainRoughEnvCfg`, 13.38 kg with a 0.4 m fore leg) converted to the
size of the models with Froude scaling: with the length ratio ``lam`` and the mass ratio ``mu`` to the main
comparison, time and velocity scale with ``sqrt(lam)``, force with ``mu`` and torque with ``mu * lam``. The gains,
the armature and the joint velocity limit keep their dimensionless values, and the observations are scaled back to
the units of the main comparison. The hip splay penalty of the scaled horse tasks is added to every task.

The URDFs are converted to USD with the Isaac Sim URDF importer (floating base); ``<model>_fixed.usda`` gives the
massless ``base_link`` a small mass. Override the asset folder with the ``ISAACLAB_REAL_4COND_USD_DIR`` environment
variable.
"""

import math
import os

import isaaclab.envs.mdp as base_mdp
from isaaclab.actuators import DCMotorCfg
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass, replace

from . import mdp
from .legged_model_env_cfg import UnitreeA1HorseNoheadLimitsPPORunnerCfg, UnitreeA1HorseNoheadLimitsRoughEnvCfg
from .scaled_dog_env_cfg import (
    UnitreeA1DogScaleRefMainRoughEnvCfg,
    UnitreeA1HorseScaleRefMainRoughEnvCfg,
    _add_air_penalty,
)
from .scaled_horse_env_cfg import _add_hip_splay, _scale_length_time, _scale_mass, _scale_rewards

_USD_DIR = os.environ.get("ISAACLAB_REAL_4COND_USD_DIR", "/home/t-yajima/ダウンロード/real_4cond_2026-12-14/usd")

# main comparison (the anchor of the scaling): actuators of the A1
_MAIN_LEG = 0.4
_MAIN_STIFFNESS = 25.0
_MAIN_DAMPING = 0.5
_MAIN_VELOCITY_LIMIT = 21.0
_MAIN_ARMATURE = 0.01

_SIZE = {
    "Dog": {"mass": 13.8, "leg": 0.26378, "main_mass": 13.381004000379999},
    "Horse": {"mass": 702.0, "leg": 1.071034, "main_mass": 13.380002869571001},
}
"""Mass [kg] and fore leg length [m] of the real-size models and the mass of the main comparison model [kg]."""

_EFFORT = {
    ("Dog", "RatioTq"): {
        ".*_hip_joint": 22.783323,
        "F[L,R]_thigh_joint": 31.790683,
        "F[L,R]_calf_joint": 16.425186,
        "F[L,R]_calf2_joint": 20.134099,
        "R[L,R]_thigh_joint": 25.548289,
        "R[L,R]_calf_joint": 15.096716,
        "R[L,R]_calf2_joint": 27.704963,
    },
    ("Dog", "BodyRatioTq"): {
        ".*_hip_joint": 22.783323,
        "F[L,R]_thigh_joint": 15.160806,
        "F[L,R]_calf_joint": 7.833083,
        "F[L,R]_calf2_joint": 9.601844,
        "R[L,R]_thigh_joint": 38.912737,
        "R[L,R]_calf_joint": 22.99389,
        "R[L,R]_calf2_joint": 42.197578,
    },
    ("Dog", "A1Tq"): {
        ".*_hip_joint": 22.783323,
        "F[L,R]_thigh_joint": 22.783323,
        "F[L,R]_calf_joint": 22.783323,
        "F[L,R]_calf2_joint": 22.783323,
        "R[L,R]_thigh_joint": 22.783323,
        "R[L,R]_calf_joint": 22.783323,
        "R[L,R]_calf2_joint": 22.783323,
    },
    ("Dog", "BioTq"): {
        ".*_hip_joint": 22.550366,
        "F[L,R]_thigh_joint": 8.28,
        "F[L,R]_calf_joint": 4.278,
        "F[L,R]_calf2_joint": 5.244,
        "R[L,R]_thigh_joint": 21.252,
        "R[L,R]_calf_joint": 12.558,
        "R[L,R]_calf2_joint": 23.046,
    },
    ("Horse", "RatioTq"): {
        ".*_hip_joint": 4706.184824,
        "F[L,R]_thigh_joint": 5158.702596,
        "F[L,R]_calf_joint": 5430.213258,
        "F[L,R]_calf2_joint": 3529.638618,
        "R[L,R]_thigh_joint": 5521.923527,
        "R[L,R]_calf_joint": 3974.111629,
        "R[L,R]_calf2_joint": 4622.519316,
    },
    ("Horse", "BodyRatioTq"): {
        ".*_hip_joint": 4706.184824,
        "F[L,R]_thigh_joint": 4489.582175,
        "F[L,R]_calf_joint": 4725.875974,
        "F[L,R]_calf2_joint": 3071.819383,
        "R[L,R]_thigh_joint": 6238.156286,
        "R[L,R]_calf_joint": 4489.582175,
        "R[L,R]_calf2_joint": 5222.092951,
    },
    ("Horse", "A1Tq"): {
        ".*_hip_joint": 4706.184824,
        "F[L,R]_thigh_joint": 4706.184824,
        "F[L,R]_calf_joint": 4706.184824,
        "F[L,R]_calf2_joint": 4706.184824,
        "R[L,R]_thigh_joint": 4706.184824,
        "R[L,R]_calf_joint": 4706.184824,
        "R[L,R]_calf2_joint": 4706.184824,
    },
    ("Horse", "BioTq"): {
        ".*_hip_joint": 1257.115971,
        "F[L,R]_thigh_joint": 1333.8,
        "F[L,R]_calf_joint": 1404.0,
        "F[L,R]_calf2_joint": 912.6,
        "R[L,R]_thigh_joint": 1853.28,
        "R[L,R]_calf_joint": 1333.8,
        "R[L,R]_calf2_joint": 1551.42,
    },
}
"""Torque limits [N m] of every species and torque condition (``params_real_4cond.json``)."""

_PHYSX_LENGTHS = ("friction_offset_threshold", "friction_correlation_distance")
"""Lengths of the PhysX scene settings [m]."""


def _apply_real(cfg: UnitreeA1HorseNoheadLimitsRoughEnvCfg, species: str, torque: str, width: str):
    """Convert a task of the main comparison to the real-size model ``<species>_Real_<torque>_<width>``."""
    size = _SIZE[species]
    mu, lam = size["mass"] / size["main_mass"], size["leg"] / _MAIN_LEG
    tau = math.sqrt(lam)
    model = f"{species}_Real_{torque}_{width}"
    effort = dict(_EFFORT[species, torque])
    velocity_limit = _MAIN_VELOCITY_LIMIT / tau
    robot = cfg.scene.robot
    robot.spawn = replace(robot.spawn, usd_path=f"{_USD_DIR}/{model}/{model}/{model}_fixed.usda")
    robot.init_state = replace(robot.init_state, pos=tuple(v * lam for v in robot.init_state.pos))
    robot.actuators = {
        "base_legs": DCMotorCfg(
            joint_names_expr=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint", ".*_calf2_joint"],
            actuator_effort_limit=effort,
            saturation_effort=effort,
            actuator_velocity_limit=velocity_limit,
            joint_velocity_limit=velocity_limit,
            stiffness=_MAIN_STIFFNESS * mu * lam,
            damping=_MAIN_DAMPING * mu * lam * tau,
            friction=0.0,
            armature=_MAIN_ARMATURE * mu * lam * lam,
        )
    }
    _scale_mass(cfg, mu)
    _scale_length_time(cfg, lam)
    _scale_rewards(cfg, mu, lam)
    _add_hip_splay(cfg, lam)
    # sensors: updated at the physics and the control step of the model
    cfg.scene.contact_forces.update_period = cfg.sim.dt
    cfg.scene.height_scanner.update_period = cfg.decimation * cfg.sim.dt
    # contact settings of the PhysX scene with a length or velocity dimension
    physics = cfg.sim.physics
    scenes = [physics.default, physics.isaacsim_physx, physics.ovphysx, physics.physx.isaacsim_physx]
    scenes.append(physics.physx.ovphysx)
    for scene in {id(scene): scene for scene in scenes}.values():
        if hasattr(scene, "bounce_threshold_velocity"):
            scene.bounce_threshold_velocity *= tau
        for name in _PHYSX_LENGTHS:
            if hasattr(scene, name):
                setattr(scene, name, getattr(scene, name) * lam)


def _add_real_air_penalty(cfg: UnitreeA1HorseNoheadLimitsRoughEnvCfg, species: str, hip_splay: bool = True):
    """Add the penalty on feet that stay in the air (:func:`_add_air_penalty`) to a real-size model.

    The air time threshold and the bound of the excess [s] scale with the time factor ``sqrt(lam)``. The term has the
    dimension of a time, so its weight is divided by ``lam``: a policy that carries one leg all the time loses 1.0 per
    unit of the model's time, as in the main comparison.

    Args:
        hip_splay: Whether the hip splay penalty of the model is kept.
    """
    lam = _SIZE[species]["leg"] / _MAIN_LEG
    tau = math.sqrt(lam)
    _add_air_penalty(cfg)
    term = cfg.rewards.feet_air_excess
    term.params["threshold"] *= tau
    term.params["max_excess"] *= tau
    term.weight /= lam
    if not hip_splay:
        cfg.rewards.hip_splay = None


_GRAVITY = 9.81
"""Gravity [m/s^2] for the body weight of the models."""


def _add_real_load_penalty(cfg: UnitreeA1HorseNoheadLimitsRoughEnvCfg, species: str, pose: bool = False):
    """Add the penalty on feet that do not carry load (:func:`mdp.feet_unloaded_time`) to a real-size model.

    A foot counts as loaded while its vertical force (bounded by 0.5 body weights and low-pass filtered) is at least
    0.1 body weights. The time without load that is not penalized (0.5 s) and the time constant of the filter (0.25 s)
    are those of a model with the time of the main comparison and scale with ``sqrt(lam)``; the term has the
    dimension of a time, so its weight (-1.0 for the main comparison) is divided by ``lam``.

    Args:
        pose: Whether the joint positions are also pulled to the default ones (L1, all joints, weight -0.1 for a
            model with the time of the main comparison, divided by ``sqrt(lam)`` as a dimensionless term).
    """
    size = _SIZE[species]
    lam = size["leg"] / _MAIN_LEG
    tau = math.sqrt(lam)
    cfg.rewards.feet_unloaded = RewTerm(
        func=mdp.feet_unloaded_time,
        weight=-1.0 / lam,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "body_weight": size["mass"] * _GRAVITY,
            "threshold": 0.5 * tau,
            "time_constant": 0.25 * tau,
            "min_load": 0.1,
            "max_load": 0.5,
        },
    )
    if pose:
        cfg.rewards.joint_pose = RewTerm(func=base_mdp.joint_deviation_l1, weight=-0.1 / tau)


@configclass
class UnitreeA1DogRealRatioTqAnatWRoughEnvCfg(UnitreeA1DogScaleRefMainRoughEnvCfg):
    """Real-size model ``Dog_Real_RatioTq_AnatW`` (:func:`_apply_real`)."""

    def __post_init__(self):
        super().__post_init__()

        _apply_real(self, "Dog", "RatioTq", "AnatW")


@configclass
class UnitreeA1DogRealRatioTqA1WRoughEnvCfg(UnitreeA1DogScaleRefMainRoughEnvCfg):
    """Real-size model ``Dog_Real_RatioTq_A1W`` (:func:`_apply_real`)."""

    def __post_init__(self):
        super().__post_init__()

        _apply_real(self, "Dog", "RatioTq", "A1W")


@configclass
class UnitreeA1DogRealBodyRatioTqAnatWRoughEnvCfg(UnitreeA1DogScaleRefMainRoughEnvCfg):
    """Real-size model ``Dog_Real_BodyRatioTq_AnatW`` (:func:`_apply_real`)."""

    def __post_init__(self):
        super().__post_init__()

        _apply_real(self, "Dog", "BodyRatioTq", "AnatW")


@configclass
class UnitreeA1DogRealBodyRatioTqA1WRoughEnvCfg(UnitreeA1DogScaleRefMainRoughEnvCfg):
    """Real-size model ``Dog_Real_BodyRatioTq_A1W`` (:func:`_apply_real`)."""

    def __post_init__(self):
        super().__post_init__()

        _apply_real(self, "Dog", "BodyRatioTq", "A1W")


@configclass
class UnitreeA1DogRealA1TqAnatWRoughEnvCfg(UnitreeA1DogScaleRefMainRoughEnvCfg):
    """Real-size model ``Dog_Real_A1Tq_AnatW`` (:func:`_apply_real`)."""

    def __post_init__(self):
        super().__post_init__()

        _apply_real(self, "Dog", "A1Tq", "AnatW")


@configclass
class UnitreeA1DogRealA1TqA1WRoughEnvCfg(UnitreeA1DogScaleRefMainRoughEnvCfg):
    """Real-size model ``Dog_Real_A1Tq_A1W`` (:func:`_apply_real`)."""

    def __post_init__(self):
        super().__post_init__()

        _apply_real(self, "Dog", "A1Tq", "A1W")


@configclass
class UnitreeA1DogRealBioTqAnatWRoughEnvCfg(UnitreeA1DogScaleRefMainRoughEnvCfg):
    """Real-size model ``Dog_Real_BioTq_AnatW`` (:func:`_apply_real`)."""

    def __post_init__(self):
        super().__post_init__()

        _apply_real(self, "Dog", "BioTq", "AnatW")


@configclass
class UnitreeA1DogRealBioTqA1WRoughEnvCfg(UnitreeA1DogScaleRefMainRoughEnvCfg):
    """Real-size model ``Dog_Real_BioTq_A1W`` (:func:`_apply_real`)."""

    def __post_init__(self):
        super().__post_init__()

        _apply_real(self, "Dog", "BioTq", "A1W")


@configclass
class UnitreeA1HorseRealRatioTqAnatWRoughEnvCfg(UnitreeA1HorseScaleRefMainRoughEnvCfg):
    """Real-size model ``Horse_Real_RatioTq_AnatW`` (:func:`_apply_real`)."""

    def __post_init__(self):
        super().__post_init__()

        _apply_real(self, "Horse", "RatioTq", "AnatW")


@configclass
class UnitreeA1HorseRealRatioTqA1WRoughEnvCfg(UnitreeA1HorseScaleRefMainRoughEnvCfg):
    """Real-size model ``Horse_Real_RatioTq_A1W`` (:func:`_apply_real`)."""

    def __post_init__(self):
        super().__post_init__()

        _apply_real(self, "Horse", "RatioTq", "A1W")


@configclass
class UnitreeA1HorseRealBodyRatioTqAnatWRoughEnvCfg(UnitreeA1HorseScaleRefMainRoughEnvCfg):
    """Real-size model ``Horse_Real_BodyRatioTq_AnatW`` (:func:`_apply_real`)."""

    def __post_init__(self):
        super().__post_init__()

        _apply_real(self, "Horse", "BodyRatioTq", "AnatW")


@configclass
class UnitreeA1HorseRealBodyRatioTqA1WRoughEnvCfg(UnitreeA1HorseScaleRefMainRoughEnvCfg):
    """Real-size model ``Horse_Real_BodyRatioTq_A1W`` (:func:`_apply_real`)."""

    def __post_init__(self):
        super().__post_init__()

        _apply_real(self, "Horse", "BodyRatioTq", "A1W")


@configclass
class UnitreeA1HorseRealA1TqAnatWRoughEnvCfg(UnitreeA1HorseScaleRefMainRoughEnvCfg):
    """Real-size model ``Horse_Real_A1Tq_AnatW`` (:func:`_apply_real`)."""

    def __post_init__(self):
        super().__post_init__()

        _apply_real(self, "Horse", "A1Tq", "AnatW")


@configclass
class UnitreeA1HorseRealA1TqA1WRoughEnvCfg(UnitreeA1HorseScaleRefMainRoughEnvCfg):
    """Real-size model ``Horse_Real_A1Tq_A1W`` (:func:`_apply_real`)."""

    def __post_init__(self):
        super().__post_init__()

        _apply_real(self, "Horse", "A1Tq", "A1W")


@configclass
class UnitreeA1HorseRealBioTqAnatWRoughEnvCfg(UnitreeA1HorseScaleRefMainRoughEnvCfg):
    """Real-size model ``Horse_Real_BioTq_AnatW`` (:func:`_apply_real`)."""

    def __post_init__(self):
        super().__post_init__()

        _apply_real(self, "Horse", "BioTq", "AnatW")


@configclass
class UnitreeA1HorseRealBioTqA1WRoughEnvCfg(UnitreeA1HorseScaleRefMainRoughEnvCfg):
    """Real-size model ``Horse_Real_BioTq_A1W`` (:func:`_apply_real`)."""

    def __post_init__(self):
        super().__post_init__()

        _apply_real(self, "Horse", "BioTq", "A1W")


@configclass
class UnitreeA1DogRealRatioTqAnatWAirRoughEnvCfg(UnitreeA1DogRealRatioTqAnatWRoughEnvCfg):
    """``Dog_Real_RatioTq_AnatW`` with the penalty on feet that stay in the air
    (:func:`_add_real_air_penalty`)."""

    def __post_init__(self):
        super().__post_init__()

        _add_real_air_penalty(self, "Dog")


@configclass
class UnitreeA1DogRealRatioTqAnatWAirNoSplayRoughEnvCfg(UnitreeA1DogRealRatioTqAnatWRoughEnvCfg):
    """``Dog_Real_RatioTq_AnatW`` with the penalty on feet that stay in the air and without the hip splay penalty
    (:func:`_add_real_air_penalty`)."""

    def __post_init__(self):
        super().__post_init__()

        _add_real_air_penalty(self, "Dog", hip_splay=False)


@configclass
class UnitreeA1HorseRealRatioTqAnatWAirRoughEnvCfg(UnitreeA1HorseRealRatioTqAnatWRoughEnvCfg):
    """``Horse_Real_RatioTq_AnatW`` with the penalty on feet that stay in the air
    (:func:`_add_real_air_penalty`)."""

    def __post_init__(self):
        super().__post_init__()

        _add_real_air_penalty(self, "Horse")


@configclass
class UnitreeA1HorseRealRatioTqAnatWAirNoSplayRoughEnvCfg(UnitreeA1HorseRealRatioTqAnatWRoughEnvCfg):
    """``Horse_Real_RatioTq_AnatW`` with the penalty on feet that stay in the air and without the hip splay penalty
    (:func:`_add_real_air_penalty`)."""

    def __post_init__(self):
        super().__post_init__()

        _add_real_air_penalty(self, "Horse", hip_splay=False)


@configclass
class UnitreeA1DogRealRatioTqAnatWLoadRoughEnvCfg(UnitreeA1DogRealRatioTqAnatWRoughEnvCfg):
    """``Dog_Real_RatioTq_AnatW`` with the penalty on feet that do not carry load
    (:func:`_add_real_load_penalty`)."""

    def __post_init__(self):
        super().__post_init__()

        _add_real_load_penalty(self, "Dog")


@configclass
class UnitreeA1DogRealRatioTqAnatWLoadPoseRoughEnvCfg(UnitreeA1DogRealRatioTqAnatWRoughEnvCfg):
    """``Dog_Real_RatioTq_AnatW`` with the penalty on feet that do not carry load and the pull to the
    default joint positions
    (:func:`_add_real_load_penalty`)."""

    def __post_init__(self):
        super().__post_init__()

        _add_real_load_penalty(self, "Dog", pose=True)


@configclass
class UnitreeA1HorseRealRatioTqAnatWLoadRoughEnvCfg(UnitreeA1HorseRealRatioTqAnatWRoughEnvCfg):
    """``Horse_Real_RatioTq_AnatW`` with the penalty on feet that do not carry load
    (:func:`_add_real_load_penalty`)."""

    def __post_init__(self):
        super().__post_init__()

        _add_real_load_penalty(self, "Horse")


@configclass
class UnitreeA1HorseRealRatioTqAnatWLoadPoseRoughEnvCfg(UnitreeA1HorseRealRatioTqAnatWRoughEnvCfg):
    """``Horse_Real_RatioTq_AnatW`` with the penalty on feet that do not carry load and the pull to the
    default joint positions
    (:func:`_add_real_load_penalty`)."""

    def __post_init__(self):
        super().__post_init__()

        _add_real_load_penalty(self, "Horse", pose=True)


@configclass
class UnitreeA1DogRealRatioTqA1WLoadPoseRoughEnvCfg(UnitreeA1DogRealRatioTqA1WRoughEnvCfg):
    """``Dog_Real_RatioTq_A1W`` with the penalty on feet that do not carry load and the pull to the default joint
    positions (:func:`_add_real_load_penalty`)."""

    def __post_init__(self):
        super().__post_init__()

        _add_real_load_penalty(self, "Dog", pose=True)


@configclass
class UnitreeA1HorseRealRatioTqA1WLoadPoseRoughEnvCfg(UnitreeA1HorseRealRatioTqA1WRoughEnvCfg):
    """``Horse_Real_RatioTq_A1W`` with the penalty on feet that do not carry load and the pull to the default joint
    positions (:func:`_add_real_load_penalty`)."""

    def __post_init__(self):
        super().__post_init__()

        _add_real_load_penalty(self, "Horse", pose=True)


@configclass
class UnitreeA1DogRealRatioTqAnatWPPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_dog_real_ratiotq_anatw"


@configclass
class UnitreeA1DogRealRatioTqA1WPPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_dog_real_ratiotq_a1w"


@configclass
class UnitreeA1DogRealBodyRatioTqAnatWPPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_dog_real_bodyratiotq_anatw"


@configclass
class UnitreeA1DogRealBodyRatioTqA1WPPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_dog_real_bodyratiotq_a1w"


@configclass
class UnitreeA1DogRealA1TqAnatWPPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_dog_real_a1tq_anatw"


@configclass
class UnitreeA1DogRealA1TqA1WPPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_dog_real_a1tq_a1w"


@configclass
class UnitreeA1DogRealBioTqAnatWPPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_dog_real_biotq_anatw"


@configclass
class UnitreeA1DogRealBioTqA1WPPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_dog_real_biotq_a1w"


@configclass
class UnitreeA1HorseRealRatioTqAnatWPPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_horse_real_ratiotq_anatw"


@configclass
class UnitreeA1HorseRealRatioTqA1WPPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_horse_real_ratiotq_a1w"


@configclass
class UnitreeA1HorseRealBodyRatioTqAnatWPPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_horse_real_bodyratiotq_anatw"


@configclass
class UnitreeA1HorseRealBodyRatioTqA1WPPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_horse_real_bodyratiotq_a1w"


@configclass
class UnitreeA1HorseRealA1TqAnatWPPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_horse_real_a1tq_anatw"


@configclass
class UnitreeA1HorseRealA1TqA1WPPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_horse_real_a1tq_a1w"


@configclass
class UnitreeA1HorseRealBioTqAnatWPPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_horse_real_biotq_anatw"


@configclass
class UnitreeA1HorseRealBioTqA1WPPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_horse_real_biotq_a1w"


@configclass
class UnitreeA1DogRealRatioTqAnatWAirPPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_dog_real_ratiotq_anatw_air"


@configclass
class UnitreeA1DogRealRatioTqAnatWAirNoSplayPPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_dog_real_ratiotq_anatw_air_nosplay"


@configclass
class UnitreeA1HorseRealRatioTqAnatWAirPPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_horse_real_ratiotq_anatw_air"


@configclass
class UnitreeA1HorseRealRatioTqAnatWAirNoSplayPPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_horse_real_ratiotq_anatw_air_nosplay"


@configclass
class UnitreeA1DogRealRatioTqAnatWLoadPPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_dog_real_ratiotq_anatw_load"


@configclass
class UnitreeA1DogRealRatioTqAnatWLoadPosePPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_dog_real_ratiotq_anatw_load_pose"


@configclass
class UnitreeA1HorseRealRatioTqAnatWLoadPPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_horse_real_ratiotq_anatw_load"


@configclass
class UnitreeA1HorseRealRatioTqAnatWLoadPosePPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_horse_real_ratiotq_anatw_load_pose"


@configclass
class UnitreeA1DogRealRatioTqA1WLoadPosePPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_dog_real_ratiotq_a1w_load_pose"


@configclass
class UnitreeA1HorseRealRatioTqA1WLoadPosePPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_horse_real_ratiotq_a1w_load_pose"
