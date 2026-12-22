# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

gym.register(
    id="IsaacContrib-Velocity-Flat-UnitreeA1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:UnitreeA1FlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeA1FlatPPORunnerCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_flat_ppo_cfg.yaml",
        "sb3_cfg_entry_point": f"{agents.__name__}:sb3_ppo_cfg.yaml",
    },
)

gym.register(
    id="IsaacContrib-Velocity-Rough-UnitreeA1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_cfg:UnitreeA1RoughEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeA1RoughPPORunnerCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_rough_ppo_cfg.yaml",
        "sb3_cfg_entry_point": f"{agents.__name__}:sb3_ppo_cfg.yaml",
    },
)

##
# A1-based dog (3-link) and horse models, defined in legged_model_env_cfg.py.
##

for _model in ("Dog", "Horse", "DogNohead", "HorseNohead", "DogVis", "HorseVis", "DogLink3", "HorseLink3"):
    gym.register(
        id=f"IsaacContrib-Velocity-Rough-UnitreeA1{_model}",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.legged_model_env_cfg:UnitreeA1{_model}RoughEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.legged_model_env_cfg:UnitreeA1{_model}PPORunnerCfg",
        },
    )

# headless models with the stability guards, registered with the environment class that sanitizes the step outputs
for _model in (
    "DogNoheadStable",
    "HorseNoheadStable",
    "DogNoheadLimits",
    "HorseNoheadLimits",
    "DogNoheadPaper",
    "HorseNoheadHip",
    "DogNoheadArm",
    "DogNoheadPaperArm",
    "HorseNoheadArm",
):
    gym.register(
        id=f"IsaacContrib-Velocity-Rough-UnitreeA1{_model}",
        entry_point=f"{__name__}.sanitized_env:SanitizedManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.legged_model_env_cfg:UnitreeA1{_model}RoughEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.legged_model_env_cfg:UnitreeA1{_model}PPORunnerCfg",
        },
    )

# scaled horse models of the morph scaling kit (reference, S and real-size R)
for _model in (
    "HorseScaleRef",
    "HorseScaleS",
    "HorseScaleR",
    "HorseScaleSArmRef",
    "HorseScaleSStrong",
    "HorseScaleRStdTerrain",
    "HorseScaleRStrongStdTerrain",
    "HorseScaleRStrong",
    "HorseScaleRefHip",
    "HorseScaleSStrongHip",
    "HorseScaleRStrongStdTerrainHip",
    "HorseScaleRStrongHip",
    "HorseScaleRefHipSafe",
    "HorseScaleSStrongHipSafe",
    "HorseScaleRefHipSoft",
    "HorseScaleSStrongHipSoft",
    "HorseScaleSStrongHipSoftGait",
    "HorseScaleSStrongHipSoftWeak",
):
    gym.register(
        id=f"IsaacContrib-Velocity-Rough-UnitreeA1{_model}",
        entry_point=f"{__name__}.sanitized_env:SanitizedManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.scaled_horse_env_cfg:UnitreeA1{_model}RoughEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.scaled_horse_env_cfg:UnitreeA1{_model}PPORunnerCfg",
        },
    )

# scaled dog models of the morph scaling kit (reference, S and real-size R)
for _model in (
    "DogScaleRef",
    "DogScaleS",
    "DogScaleR",
    "DogScaleSStrong",
    "DogScaleRStrong",
    "DogScaleRefWide",
    "DogScaleRefWideLim",
    "DogScaleRefMain",
    "HorseScaleRefMain",
    "DogScaleRefMainAir",
    "HorseScaleRefMainAir",
):
    gym.register(
        id=f"IsaacContrib-Velocity-Rough-UnitreeA1{_model}",
        entry_point=f"{__name__}.sanitized_env:SanitizedManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.scaled_dog_env_cfg:UnitreeA1{_model}RoughEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.scaled_dog_env_cfg:UnitreeA1{_model}PPORunnerCfg",
        },
    )

# real-size dog and horse models with four torque conditions and two leg widths (real_4cond)
for _model in (
    f"{_species}Real{_torque}{_width}"
    for _species in ("Dog", "Horse")
    for _torque in ("RatioTq", "BodyRatioTq", "A1Tq", "BioTq")
    for _width in ("AnatW", "A1W")
):
    gym.register(
        id=f"IsaacContrib-Velocity-Rough-UnitreeA1{_model}",
        entry_point=f"{__name__}.sanitized_env:SanitizedManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.real_env_cfg:UnitreeA1{_model}RoughEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.real_env_cfg:UnitreeA1{_model}PPORunnerCfg",
        },
    )

# real-size models with the penalty on feet that stay in the air (with and without the hip splay penalty) or on feet
# that do not carry load (without and with the pull to the default joint positions; with it also for the A1 width)
for _model in [
    f"{_species}RealRatioTqAnatW{_variant}"
    for _species in ("Dog", "Horse")
    for _variant in ("Air", "AirNoSplay", "Load", "LoadPose")
] + [f"{_species}RealRatioTqA1WLoadPose" for _species in ("Dog", "Horse")]:
    gym.register(
        id=f"IsaacContrib-Velocity-Rough-UnitreeA1{_model}",
        entry_point=f"{__name__}.sanitized_env:SanitizedManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.real_env_cfg:UnitreeA1{_model}RoughEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.real_env_cfg:UnitreeA1{_model}PPORunnerCfg",
        },
    )

##
# Single-terrain environments, defined in eval_terrain_env_cfg.py (TERRAIN_SPECS).
# Rewards etc. are inherited from UnitreeA1RoughEnvCfg.
# Keep this list in sync with the keys of TERRAIN_SPECS. It is duplicated here on purpose:
# importing eval_terrain_env_cfg at registration time would pull in isaaclab.terrains.
##

_TERRAINS = (
    "Wave",
    "SteppingStones",
    "Rails",
    "DiscreteObstacles",
    "Pit",
    "Box",
    "Gap",
    "FloatingRing",
    "Star",
    "RepeatedPyramids",
    "RepeatedBoxes",
    "RepeatedCylinders",
)

for _terrain in _TERRAINS:
    for _mode in ("Train", "Eval"):
        gym.register(
            id=f"IsaacContrib-Velocity-{_terrain}{_mode}-UnitreeA1",
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": f"{__name__}.eval_terrain_env_cfg:UnitreeA1{_terrain}{_mode}EnvCfg",
                "rsl_rl_cfg_entry_point": f"{__name__}.eval_terrain_env_cfg:UnitreeA1{_terrain}PPORunnerCfg",
            },
        )

# All terrains at once (6 Rough sub-terrains + the 12 above), for training a single generalist policy.
gym.register(
    id="IsaacContrib-Velocity-AllTerrainsTrain-UnitreeA1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.eval_terrain_env_cfg:UnitreeA1AllTerrainsTrainEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.eval_terrain_env_cfg:UnitreeA1AllTerrainsPPORunnerCfg",
    },
)

##
# Custom (user-defined) terrains, defined in custom_terrain_env_cfg.py / custom_terrains.py.
##

gym.register(
    id="IsaacContrib-Velocity-CustomTerrainsTrain-UnitreeA1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.custom_terrain_env_cfg:UnitreeA1CustomTerrainsTrainEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.custom_terrain_env_cfg:UnitreeA1CustomTerrainsPPORunnerCfg",
    },
)
gym.register(
    id="IsaacContrib-Velocity-CustomTerrainsEval-UnitreeA1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.custom_terrain_env_cfg:UnitreeA1CustomTerrainsEvalEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.custom_terrain_env_cfg:UnitreeA1CustomTerrainsPPORunnerCfg",
    },
)

##
# Non-terrain conditions (payload, push, low friction), defined in conditions_env_cfg.py / conditions.py.
# Keep the preset list in sync with CONDITION_PRESETS. It is duplicated here on purpose: importing
# conditions_env_cfg at registration time would pull in isaaclab.terrains.
##

gym.register(
    id="IsaacContrib-Velocity-ConditionsTrain-UnitreeA1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.conditions_env_cfg:UnitreeA1ConditionsTrainEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.conditions_env_cfg:UnitreeA1ConditionsPPORunnerCfg",
    },
)

_CONDITION_EVALS = (
    "Baseline",
    "Friction08",
    "Friction06",
    "Friction04",
    "Friction02",
    "Payload",
    "PushLateral",
    "PushBackward",
)

for _condition in _CONDITION_EVALS:
    gym.register(
        id=f"IsaacContrib-Velocity-Cond{_condition}Eval-UnitreeA1",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.conditions_env_cfg:UnitreeA1Cond{_condition}EvalEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.conditions_env_cfg:UnitreeA1ConditionsPPORunnerCfg",
        },
    )

##
# Single-terrain / single-condition training environments, defined in split_env_cfg.py.
# Keep these lists in sync with ROUGH_TERRAINS, CUSTOM_TERRAINS and CONDITIONS of split_env_cfg.py. They are
# duplicated here on purpose: importing split_env_cfg at registration time would pull in isaaclab.terrains.
##

for _prefix, _names in (
    ("Rough", ("PyramidStairs", "PyramidStairsInv", "Boxes", "RandomRough", "HfPyramidSlope", "HfPyramidSlopeInv")),
    (
        "Custom",
        ("SlopeUp", "SlopeDown", "StepUp", "StepDown", "Corrugation", "CrossSlope", "RoughRms", "Gap", "Beam"),
    ),
    (
        "Cond",
        ("Payload", "PushLateral", "PushBackward", "Friction08", "Friction06", "Friction04", "Friction02"),
    ),
):
    for _name in _names:
        gym.register(
            id=f"IsaacContrib-Velocity-{_prefix}{_name}Train-UnitreeA1",
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": f"{__name__}.split_env_cfg:UnitreeA1{_prefix}{_name}TrainEnvCfg",
                "rsl_rl_cfg_entry_point": f"{__name__}.split_env_cfg:UnitreeA1{_prefix}{_name}PPORunnerCfg",
            },
        )

##
# Movable stones, defined in stones_env_cfg.py / stones.py.
##

gym.register(
    id="IsaacContrib-Velocity-StonesTrain-UnitreeA1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stones_env_cfg:UnitreeA1StonesTrainEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.stones_env_cfg:UnitreeA1StonesPPORunnerCfg",
    },
)
