# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Velocity-tracking environments for the scaled horse models of the morph scaling kit (``horse_scale``).

* ``horse_ref``: the headless horse with the mass distribution of Kubo (1992), 13.38 kg, fore leg 0.4 m, A1 actuators.
* ``horse_S``: the same shape, 36.57 kg: the real horse scaled down to a 0.4 m fore leg at constant density.
* ``horse_R``: the real horse (PFERD horse 1, 702 kg, fore leg 1.071 m).

The actuator parameters are those of the kit (``horse_scale/report.md``, ``params.json``): Kp, Kd and the joint
velocity limit keep ``Kp/(MgL)``, ``Kd/(MgL T)`` and ``omega T`` (``T = sqrt(L/g)``) of the reference model, and the
per-joint torque limits of R come from measured horse joint moments. The settings that carry a mass, length or time
dimension are converted from the reference model so that S and R see the same dimensionless task:

* S has the length and time of the reference model and 2.733 times its mass: contact force thresholds, the added base
  mass and the torque penalty weights are converted.
* R is 2.678 times longer (time 1.636 times longer) and 52.47 times heavier: the time step, episode, commands,
  terrain, height scan, observation noise, contact thresholds and all reward weights are converted.

The URDFs are converted to USD with the Isaac Sim URDF importer (floating base); ``<model>_fixed.usda`` gives the
massless ``base_link`` a small mass. Override the asset folder with the ``ISAACLAB_HORSE_SCALE_USD_DIR`` environment
variable.
"""

import math
import os

from isaaclab.actuators import DCMotorCfg
from isaaclab.envs.mdp import is_terminated
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass, replace

from isaaclab_tasks.contrib.velocity.config.spot.mdp.rewards import GaitReward

from . import mdp
from .legged_model_env_cfg import UnitreeA1HorseNoheadLimitsPPORunnerCfg, UnitreeA1HorseNoheadLimitsRoughEnvCfg

_USD_DIR = os.environ.get("ISAACLAB_HORSE_SCALE_USD_DIR", "/home/t-yajima/ダウンロード/horse_scale/usd")

# reference model (the anchor of the scaling)
_REF_MASS = 13.380002869571001
_REF_LEG = 0.4
_REF_STIFFNESS = 25.0
_REF_DAMPING = 0.5
_REF_VELOCITY_LIMIT = 21.0
_REF_EFFORT = 33.5
# S and R
_S_MASS = 36.5685140178106
_R_MASS = 702.0
_R_LEG = 1.071034

# per-joint torque limits of R [N m] (measured peak joint moments; the hip abduction from the torque law)
_R_EFFORT = {
    ".*_hip_joint": 1257.1159707401202,
    "F[L,R]_thigh_joint": 1333.8,
    "F[L,R]_calf_joint": 1404.0,
    "F[L,R]_calf2_joint": 912.6,
    "R[L,R]_thigh_joint": 1853.2800000000002,
    "R[L,R]_calf_joint": 1333.8,
    "R[L,R]_calf2_joint": 1551.42,
}

_ARMATURE_REF = 0.004
"""Armature of the reference model [kg m^2]: the 0.004 that stabilizes the headless horse (the kit value), so that
the reference model and S differ only in the torque limits."""
_ARMATURE_REF_ROBOT = 0.1
"""Armature of the reference model in the first trainings [kg m^2], chosen for the robot (kept for the diagnostic
variant :class:`UnitreeA1HorseScaleSArmRefRoughEnvCfg`)."""
_ARMATURE_S = 0.004 * (_S_MASS / _REF_MASS)
"""Armature of S [kg m^2]: 0.004 scaled with ``M L^2`` like R (0.01093), so that S and R are equivalent."""
_ARMATURE_R = 0.004 * (_R_MASS / _REF_MASS) * (_R_LEG / _REF_LEG) ** 2
"""Armature of R [kg m^2]: the 0.004 that stabilizes the headless horse, scaled with ``M L^2`` (1.505)."""
_R_SPAWN_HEIGHT = 1.40
"""Spawn height of R [m]. In the default pose the foot bottoms are 1.195 m below the root (fore leg 1.071 m, the hip
offset and the 0.054 m foot sphere), so the scaled 1.205 m leaves 1 cm of clearance; 1.40 m clears the rough terrain."""

# terrain fields that are lengths
_TERRAIN_LENGTHS = (
    "size",
    "border_width",
    "border_height",
    "horizontal_scale",
    "vertical_scale",
    "step_height_range",
    "step_width",
    "platform_width",
    "grid_width",
    "grid_height_range",
    "noise_range",
    "noise_step",
)


def _scaled(value, factor: float):
    """Scale a number or a tuple of numbers."""
    if isinstance(value, (tuple, list)):
        return tuple(v * factor for v in value)
    return value * factor


def _set_horse(
    cfg: UnitreeA1HorseNoheadLimitsRoughEnvCfg, model: str, mass: float, leg: float, effort, armature: float
):
    """Use the ``model`` asset with the kit's actuator parameters for a model of ``mass`` and fore leg ``leg``."""
    mu, lam = mass / _REF_MASS, leg / _REF_LEG
    tau = math.sqrt(lam)
    velocity_limit = _REF_VELOCITY_LIMIT / tau
    robot = cfg.scene.robot
    robot.spawn = replace(robot.spawn, usd_path=f"{_USD_DIR}/{model}/{model}/{model}_fixed.usda")
    robot.init_state = replace(robot.init_state, pos=tuple(_scaled(robot.init_state.pos, lam)))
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
            armature=armature,
        )
    }


def _scale_mass(cfg: UnitreeA1HorseNoheadLimitsRoughEnvCfg, mu: float):
    """Convert the settings with a mass dimension for a model ``mu`` times heavier than the reference model."""
    cfg.terminations.base_contact.params["threshold"] *= mu
    cfg.rewards.undesired_contacts.params["threshold"] *= mu
    params = cfg.events.add_base_mass.params
    params["mass_distribution_params"] = _scaled(params["mass_distribution_params"], mu)


def _scale_length_time(cfg: UnitreeA1HorseNoheadLimitsRoughEnvCfg, lam: float, terrain: bool = True):
    """Convert the length and time settings for a model ``lam`` times longer (Froude scaling, time ``sqrt(lam)``).

    Args:
        terrain: Whether to scale the terrain (and the spawn spread on a terrain tile) as well.
    """
    tau = math.sqrt(lam)
    # time
    cfg.sim.dt *= tau
    cfg.episode_length_s *= tau
    # commands
    cmd = cfg.commands.base_velocity
    cmd.resampling_time_range = _scaled(cmd.resampling_time_range, tau)
    cmd.ranges.lin_vel_x = _scaled(cmd.ranges.lin_vel_x, tau)
    cmd.ranges.lin_vel_y = _scaled(cmd.ranges.lin_vel_y, tau)
    cmd.ranges.ang_vel_z = _scaled(cmd.ranges.ang_vel_z, 1.0 / tau)
    cmd.heading_control_stiffness /= tau
    # terrain
    if terrain:
        gen = cfg.scene.terrain.terrain_generator
        for obj in [gen, *gen.sub_terrains.values()]:
            for name in _TERRAIN_LENGTHS:
                if getattr(obj, name, None) is not None:
                    setattr(obj, name, _scaled(getattr(obj, name), lam))
        pose = cfg.events.reset_base.params["pose_range"]
        for axis in ("x", "y"):
            pose[axis] = _scaled(pose[axis], lam)
    # height scan: same rays over a larger area
    pattern = cfg.scene.height_scanner.pattern_cfg
    pattern.size = _scaled(pattern.size, lam)
    pattern.resolution *= lam
    scan = cfg.observations.policy.height_scan
    scan.params["offset"] = 0.5 * lam
    scan.clip = _scaled(scan.clip, lam)
    # observations: scaled back to the units of the reference model, so that the policy sees the same inputs in
    # similar motions (noise and clip act before the scale, in the units of the model)
    obs = cfg.observations.policy
    obs.base_lin_vel.scale = 1.0 / tau
    obs.base_ang_vel.scale = tau
    obs.velocity_commands.scale = (1.0 / tau, 1.0 / tau, tau)
    obs.joint_vel.scale = tau
    obs.height_scan.scale = 1.0 / lam
    # observation noise
    for term, factor in (
        ("base_lin_vel", tau),
        ("base_ang_vel", 1.0 / tau),
        ("joint_vel", 1.0 / tau),
        ("height_scan", lam),
    ):
        noise = getattr(obs, term).noise
        noise.n_min *= factor
        noise.n_max *= factor
    # contact solver
    cfg.scene.robot.spawn.rigid_props = replace(
        cfg.scene.robot.spawn.rigid_props,
        max_depenetration_velocity=cfg.scene.robot.spawn.rigid_props.max_depenetration_velocity * tau,
    )


def _scale_rewards(cfg: UnitreeA1HorseNoheadLimitsRoughEnvCfg, mu: float, lam: float):
    """Convert the reward weights (and their parameters) so that every term keeps its share of the episode return.

    A term ``w * f * dt`` keeps its value when ``w`` is divided by the factor of ``f * dt``: ``tau`` for the
    dimensionless terms, ``lam * tau`` for ``v^2``, ``1 / tau`` for ``omega^2``, ``mu^2 lam^2 tau`` for ``torque^2``,
    ``tau / lam^2`` for ``qdd^2`` and ``lam`` for the air time (whose events are counted, not integrated).
    """
    tau = math.sqrt(lam)
    r = cfg.rewards
    for name in (
        "track_lin_vel_xy_exp",
        "track_ang_vel_z_exp",
        "action_rate_l2",
        "undesired_contacts",
        "flat_orientation_l2",
        "dof_pos_limits",
    ):
        getattr(r, name).weight /= tau
    r.track_lin_vel_xy_exp.params["std"] *= tau
    r.track_ang_vel_z_exp.params["std"] /= tau
    r.lin_vel_z_l2.weight /= lam * tau
    r.ang_vel_xy_l2.weight *= tau
    r.dof_acc_l2.weight *= lam * lam / tau
    for name in ("dof_torques_l2", "feet_torque"):
        getattr(r, name).weight /= mu * mu * lam * lam * tau
    r.feet_air_time.weight /= lam
    r.feet_air_time.params["threshold"] *= tau


_HIP_SPLAY_WEIGHT = -5.0
"""Weight of the hip splay penalty for a model with the time of the reference model (provisional)."""


def _add_hip_splay(cfg: UnitreeA1HorseNoheadLimitsRoughEnvCfg, lam: float = 1.0):
    """Add the hip splay penalty (:func:`mdp.hip_splay_l2`): outward beyond 0.05 rad twice as strong as inward beyond
    0.1 rad. The term is dimensionless, so its weight is divided by the time factor ``sqrt(lam)``."""
    cfg.rewards.hip_splay = RewTerm(
        func=mdp.hip_splay_l2,
        weight=_HIP_SPLAY_WEIGHT / math.sqrt(lam),
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*_hip_joint"),
            "outward_threshold": 0.05,
            "inward_threshold": 0.1,
            "outward_scale": 2.0,
        },
    )


_GUARD_CMD_X_MAX = 1.5
"""Upper bound of the forward command [m/s] with the fall guard, for a model with the time of the reference model.

The hip-penalty policies track 0.5 to 1.5 m/s on flat ground without falling and fall within about a second at
2.0 m/s."""

_FALL_PENALTY = 10.0
"""Reward lost per fall with the fall guard, about 4 s of the walking reward rate (provisional)."""

_SOFT_FALL_PENALTY = 4.0
"""Weaker fall penalty, that of the G1 and Cassie velocity tasks (weight -200 at a 0.02 s step).

With :data:`_FALL_PENALTY` the reference model and S stopped falling but tracked the commands at half the rate of the
runs without the guard, and their terrain level fell to zero within 700 iterations."""


def _add_fall_guard(cfg: UnitreeA1HorseNoheadLimitsRoughEnvCfg, penalty: float = _FALL_PENALTY):
    """Cap the forward command at :data:`_GUARD_CMD_X_MAX` and penalize each fall by ``penalty``.

    For models with the time of the reference model. The reward manager multiplies the weight by the step time, so
    the weight is the penalty divided by it, and the step reward bound is raised so the penalty is not clipped.
    """
    cmd = cfg.commands.base_velocity
    cmd.ranges.lin_vel_x = (cmd.ranges.lin_vel_x[0], min(cmd.ranges.lin_vel_x[1], _GUARD_CMD_X_MAX))
    cfg.rewards.termination_penalty = RewTerm(func=is_terminated, weight=-penalty / (cfg.sim.dt * cfg.decimation))
    cfg.step_reward_clip = max(cfg.step_reward_clip, 2.0 * penalty)


@configclass
class UnitreeA1HorseScaleRefRoughEnvCfg(UnitreeA1HorseNoheadLimitsRoughEnvCfg):
    """Reference model (``horse_ref``): the headless horse task with the Kubo mass distribution."""

    def __post_init__(self):
        super().__post_init__()

        _set_horse(self, "horse_ref", _REF_MASS, _REF_LEG, _REF_EFFORT, _ARMATURE_REF)


@configclass
class UnitreeA1HorseScaleSRoughEnvCfg(UnitreeA1HorseNoheadLimitsRoughEnvCfg):
    """0.4 m model S (``horse_S``): the shape of the reference model, 2.733 times its mass, scaled actuators."""

    def __post_init__(self):
        super().__post_init__()

        f = (_S_MASS / _R_MASS) * (_REF_LEG / _R_LEG)
        _set_horse(self, "horse_S", _S_MASS, _REF_LEG, {k: v * f for k, v in _R_EFFORT.items()}, _ARMATURE_S)
        mu = _S_MASS / _REF_MASS
        _scale_mass(self, mu)
        for name in ("dof_torques_l2", "feet_torque"):
            getattr(self.rewards, name).weight /= mu * mu


@configclass
class UnitreeA1HorseScaleSArmRefRoughEnvCfg(UnitreeA1HorseScaleSRoughEnvCfg):
    """Diagnostic variant of S: the armature of the reference model in dimensionless terms (0.1 x 2.733 = 0.273).

    S differs from the reference model, which learns to walk, in its relative strength and its armature. This
    variant keeps the strength of S and takes the armature of the reference model.
    """

    def __post_init__(self):
        super().__post_init__()

        self.scene.robot.actuators["base_legs"].armature = _ARMATURE_REF_ROBOT * (_S_MASS / _REF_MASS)


@configclass
class UnitreeA1HorseScaleSStrongRoughEnvCfg(UnitreeA1HorseScaleSRoughEnvCfg):
    """Diagnostic variant of S: the strength of the reference model in dimensionless terms (33.5 x 2.733 = 91.6 N m).

    Keeps the armature of S and gives every joint the torque limit of the reference model, scaled with ``M g L``.
    """

    def __post_init__(self):
        super().__post_init__()

        effort = _REF_EFFORT * (_S_MASS / _REF_MASS)
        self.scene.robot.actuators["base_legs"].actuator_effort_limit = effort
        self.scene.robot.actuators["base_legs"].saturation_effort = effort


@configclass
class UnitreeA1HorseScaleRRoughEnvCfg(UnitreeA1HorseNoheadLimitsRoughEnvCfg):
    """Real-size model R (``horse_R``): 702 kg, fore leg 1.071 m, with the task converted to its size."""

    def __post_init__(self):
        super().__post_init__()

        mu, lam = _R_MASS / _REF_MASS, _R_LEG / _REF_LEG
        _set_horse(self, "horse_R", _R_MASS, _R_LEG, dict(_R_EFFORT), _ARMATURE_R)
        self.scene.robot.init_state = replace(self.scene.robot.init_state, pos=(0.0, 0.0, _R_SPAWN_HEIGHT))
        _scale_mass(self, mu)
        _scale_length_time(self, lam)
        _scale_rewards(self, mu, lam)


@configclass
class UnitreeA1HorseScaleRStdTerrainRoughEnvCfg(UnitreeA1HorseNoheadLimitsRoughEnvCfg):
    """Real-size model R on the usual terrain: the task of :class:`UnitreeA1HorseScaleRRoughEnvCfg` without scaling
    the terrain (steps, boxes and roughness keep their sizes, so they are 2.678 times smaller relative to R)."""

    def __post_init__(self):
        super().__post_init__()

        mu, lam = _R_MASS / _REF_MASS, _R_LEG / _REF_LEG
        _set_horse(self, "horse_R", _R_MASS, _R_LEG, dict(_R_EFFORT), _ARMATURE_R)
        self.scene.robot.init_state = replace(self.scene.robot.init_state, pos=(0.0, 0.0, _R_SPAWN_HEIGHT))
        _scale_mass(self, mu)
        _scale_length_time(self, lam, terrain=False)
        _scale_rewards(self, mu, lam)


@configclass
class UnitreeA1HorseScaleRStrongStdTerrainRoughEnvCfg(UnitreeA1HorseScaleRStdTerrainRoughEnvCfg):
    """R on the usual terrain with the strength of the reference model (33.5 x 52.47 x 2.678 = 4706 N m).

    The torque limits of ``horse_R`` (measured peak joint moments) are 0.39 times the reference model in units of
    ``M g L``, and S with those limits learns to stand still; S with the strength of the reference model walks.
    """

    def __post_init__(self):
        super().__post_init__()

        effort = _REF_EFFORT * (_R_MASS / _REF_MASS) * (_R_LEG / _REF_LEG)
        self.scene.robot.actuators["base_legs"].actuator_effort_limit = effort
        self.scene.robot.actuators["base_legs"].saturation_effort = effort


@configclass
class UnitreeA1HorseScaleRStrongRoughEnvCfg(UnitreeA1HorseScaleRRoughEnvCfg):
    """R with the strength of the reference model (4706 N m) and the task converted to its size, terrain included.

    The whole task is similar to the reference model with the strength of the reference model, so the motion in
    dimensionless terms should match that of :class:`UnitreeA1HorseScaleSStrongRoughEnvCfg`.
    """

    def __post_init__(self):
        super().__post_init__()

        effort = _REF_EFFORT * (_R_MASS / _REF_MASS) * (_R_LEG / _REF_LEG)
        self.scene.robot.actuators["base_legs"].actuator_effort_limit = effort
        self.scene.robot.actuators["base_legs"].saturation_effort = effort


@configclass
class UnitreeA1HorseScaleRefHipRoughEnvCfg(UnitreeA1HorseScaleRefRoughEnvCfg):
    """Reference model, with the hip splay penalty.

    The policies trained without it pressed the hips against their outward limits.
    """

    def __post_init__(self):
        super().__post_init__()

        _add_hip_splay(self, 1.0)


@configclass
class UnitreeA1HorseScaleSStrongHipRoughEnvCfg(UnitreeA1HorseScaleSStrongRoughEnvCfg):
    """S with the strength of the reference model, with the hip splay penalty.

    The policies trained without it pressed the hips against their outward limits.
    """

    def __post_init__(self):
        super().__post_init__()

        _add_hip_splay(self, 1.0)


@configclass
class UnitreeA1HorseScaleRStrongStdTerrainHipRoughEnvCfg(UnitreeA1HorseScaleRStrongStdTerrainRoughEnvCfg):
    """R with the strength of the reference model on the usual terrain, with the hip splay penalty.

    The policies trained without it pressed the hips against their outward limits.
    """

    def __post_init__(self):
        super().__post_init__()

        _add_hip_splay(self, _R_LEG / _REF_LEG)


@configclass
class UnitreeA1HorseScaleRStrongHipRoughEnvCfg(UnitreeA1HorseScaleRStrongRoughEnvCfg):
    """R with the strength of the reference model on the scaled terrain, with the hip splay penalty.

    The policies trained without it pressed the hips against their outward limits.
    """

    def __post_init__(self):
        super().__post_init__()

        _add_hip_splay(self, _R_LEG / _REF_LEG)


@configclass
class UnitreeA1HorseScaleRefHipSafeRoughEnvCfg(UnitreeA1HorseScaleRefHipRoughEnvCfg):
    """Reference model with the hip splay penalty and the fall guard (:func:`_add_fall_guard`).

    The hip-penalty policies fell forward at the commands above 1.5 m/s, which are about a fifth of the training
    commands, and nothing penalized the falls.
    """

    def __post_init__(self):
        super().__post_init__()

        _add_fall_guard(self)

    def play_mode(self):
        """Straight-line walking at the highest training command."""
        super().play_mode()
        self.commands.base_velocity.ranges.lin_vel_x = (_GUARD_CMD_X_MAX, _GUARD_CMD_X_MAX)


@configclass
class UnitreeA1HorseScaleSStrongHipSafeRoughEnvCfg(UnitreeA1HorseScaleSStrongHipRoughEnvCfg):
    """S with the strength of the reference model, the hip splay penalty and the fall guard (:func:`_add_fall_guard`).

    The hip-penalty policies fell forward at the commands above 1.5 m/s, which are about a fifth of the training
    commands, and nothing penalized the falls.
    """

    def __post_init__(self):
        super().__post_init__()

        _add_fall_guard(self)

    def play_mode(self):
        """Straight-line walking at the highest training command."""
        super().play_mode()
        self.commands.base_velocity.ranges.lin_vel_x = (_GUARD_CMD_X_MAX, _GUARD_CMD_X_MAX)


@configclass
class UnitreeA1HorseScaleRefHipSoftRoughEnvCfg(UnitreeA1HorseScaleRefHipSafeRoughEnvCfg):
    """Reference model with the hip splay penalty, the capped command and the weaker fall penalty."""

    def __post_init__(self):
        super().__post_init__()

        _add_fall_guard(self, _SOFT_FALL_PENALTY)


@configclass
class UnitreeA1HorseScaleSStrongHipSoftRoughEnvCfg(UnitreeA1HorseScaleSStrongHipSafeRoughEnvCfg):
    """S with the strength of the reference model, the hip splay penalty, the capped command and the weaker fall
    penalty."""

    def __post_init__(self):
        super().__post_init__()

        _add_fall_guard(self, _SOFT_FALL_PENALTY)


_GAIT_WEIGHT = 2.0
"""Weight of the trot reward (Spot's :class:`GaitReward`, at most 1 per second) (provisional)."""

_WEAK_HIP_SPLAY_WEIGHT = -2.0
"""Weaker hip splay penalty weight (provisional)."""


@configclass
class UnitreeA1HorseScaleSStrongHipSoftGaitRoughEnvCfg(UnitreeA1HorseScaleSStrongHipSoftRoughEnvCfg):
    """:class:`UnitreeA1HorseScaleSStrongHipSoftRoughEnvCfg` with a trot reward.

    With the hip splay penalty the policies walked on one diagonal pair of feet and kept the other pair in the air.
    Spot's gait reward rewards the feet of each diagonal pair for touching down together and the two pairs for
    alternating.
    """

    def __post_init__(self):
        super().__post_init__()

        self.rewards.gait = RewTerm(
            func=GaitReward,
            weight=_GAIT_WEIGHT,
            params={
                "std": 0.1,
                "max_err": 0.2,
                "velocity_threshold": 0.5,
                "synced_feet_pair_names": (("FL_foot", "RR_foot"), ("FR_foot", "RL_foot")),
                "asset_cfg": SceneEntityCfg("robot"),
                "sensor_cfg": SceneEntityCfg("contact_forces"),
            },
        )


@configclass
class UnitreeA1HorseScaleSStrongHipSoftWeakRoughEnvCfg(UnitreeA1HorseScaleSStrongHipSoftRoughEnvCfg):
    """:class:`UnitreeA1HorseScaleSStrongHipSoftRoughEnvCfg` with a weaker hip splay penalty.

    The diagonal two-leg gait appeared only in the runs with the hip splay penalty.
    """

    def __post_init__(self):
        super().__post_init__()

        self.rewards.hip_splay.weight = _WEAK_HIP_SPLAY_WEIGHT


@configclass
class UnitreeA1HorseScaleRefPPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_horse_scale_ref"


@configclass
class UnitreeA1HorseScaleSPPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_horse_scale_s"


@configclass
class UnitreeA1HorseScaleSArmRefPPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_horse_scale_s_armref"


@configclass
class UnitreeA1HorseScaleSStrongPPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_horse_scale_s_strong"


@configclass
class UnitreeA1HorseScaleRPPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_horse_scale_r"


@configclass
class UnitreeA1HorseScaleRStdTerrainPPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_horse_scale_r_stdterrain"


@configclass
class UnitreeA1HorseScaleRStrongStdTerrainPPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_horse_scale_r_strong_stdterrain"


@configclass
class UnitreeA1HorseScaleRStrongPPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_horse_scale_r_strong"


@configclass
class UnitreeA1HorseScaleRefHipPPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_horse_scale_ref_hip"


@configclass
class UnitreeA1HorseScaleSStrongHipPPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_horse_scale_s_strong_hip"


@configclass
class UnitreeA1HorseScaleRStrongStdTerrainHipPPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_horse_scale_r_strong_stdterrain_hip"


@configclass
class UnitreeA1HorseScaleRStrongHipPPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_horse_scale_r_strong_hip"


@configclass
class UnitreeA1HorseScaleRefHipSafePPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_horse_scale_ref_hip_safe"


@configclass
class UnitreeA1HorseScaleSStrongHipSafePPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_horse_scale_s_strong_hip_safe"


@configclass
class UnitreeA1HorseScaleRefHipSoftPPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_horse_scale_ref_hip_soft"


@configclass
class UnitreeA1HorseScaleSStrongHipSoftPPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_horse_scale_s_strong_hip_soft"


@configclass
class UnitreeA1HorseScaleSStrongHipSoftGaitPPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_horse_scale_s_strong_hip_soft_gait"


@configclass
class UnitreeA1HorseScaleSStrongHipSoftWeakPPORunnerCfg(UnitreeA1HorseNoheadLimitsPPORunnerCfg):
    experiment_name = "unitree_a1_horse_scale_s_strong_hip_soft_weak"
