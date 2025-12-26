# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from abc import ABC, abstractmethod

from starVLA.dataloader.gr00t_lerobot.datasets import ModalityConfig
from starVLA.dataloader.gr00t_lerobot.transform.base import ComposedModalityTransform, ModalityTransform
from starVLA.dataloader.gr00t_lerobot.transform.concat import ConcatTransform
from starVLA.dataloader.gr00t_lerobot.transform.state_action import (
    StateActionSinCosTransform,
    StateActionToTensor,
    StateActionTransform,
)
from starVLA.dataloader.gr00t_lerobot.transform.video import (
    VideoColorJitter,
    VideoCrop,
    VideoResize,
    VideoToNumpy,
    VideoToTensor,
)
# from gr00t.model.transforms import GR00TTransform


class BaseDataConfig(ABC):
    @abstractmethod
    def modality_config(self) -> dict[str, ModalityConfig]:
        pass

    @abstractmethod
    def transform(self) -> ModalityTransform:
        pass


###########################################################################################

class OxeDroidDataConfig:
    video_keys = [
        "video.exterior_image_1",
        "video.exterior_image_2",
        "video.wrist_image",
    ]
    state_keys = [
        "state.eef_position",
        "state.eef_rotation",
        "state.gripper_position",
    ]
    action_keys = [
        "action.eef_position_delta",
        "action.eef_rotation_delta",
        "action.gripper_position",
    ]
    language_keys = ["annotation.language.language_instruction"]
    observation_indices = [0]
    action_indices = list(range(16))

    def modality_config(self):
        video_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.video_keys,
        )
        state_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.state_keys,
        )
        action_modality = ModalityConfig(
            delta_indices=self.action_indices,
            modality_keys=self.action_keys,
        )
        language_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.language_keys,
        )
        modality_configs = {
            "video": video_modality,
            "state": state_modality,
            "action": action_modality,
            "language": language_modality,
        }
        return modality_configs

    def transform(self):
        transforms = [
            # video transforms
            VideoToTensor(apply_to=self.video_keys),
            VideoCrop(apply_to=self.video_keys, scale=0.95),
            VideoResize(apply_to=self.video_keys, height=224, width=224, interpolation="linear"),
            VideoColorJitter(
                apply_to=self.video_keys,
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=self.video_keys),
            # state transforms
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes={
                    "state.eef_position": "min_max",
                    "state.gripper_position": "min_max",
                },
                target_rotations={
                    "state.eef_rotation": "rotation_6d",
                },
            ),
            # action transforms
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes={
                    "action.gripper_position": "binary",
                },
                target_rotations={"action.eef_rotation_delta": "axis_angle"},
            ),
            # concat transforms
            ConcatTransform(
                video_concat_order=self.video_keys,
                state_concat_order=self.state_keys,
                action_concat_order=self.action_keys,
            ),
            GR00TTransform(
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
                max_state_dim=64,
                max_action_dim=32,
            ),
        ]

        return ComposedModalityTransform(transforms=transforms)


###########################################################################################


class OxeBridgeDataConfig:
    video_keys = [
        "video.image_0",
    ]
    state_keys = [
        "state.x",
        "state.y",
        "state.z",
        "state.roll",
        "state.pitch",
        "state.yaw",
        "state.pad",
        "state.gripper",
    ]
    action_keys = [
        "action.x",
        "action.y",
        "action.z",
        "action.roll",
        "action.pitch",
        "action.yaw",
        "action.gripper",
    ]
    language_keys = ["annotation.human.action.task_description"]
    observation_indices = [0]
    action_indices = list(range(16))

    def modality_config(self):
        video_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.video_keys,
        )
        state_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.state_keys,
        )
        action_modality = ModalityConfig(
            delta_indices=self.action_indices,
            modality_keys=self.action_keys,
        )
        language_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.language_keys,
        )
        modality_configs = {
            "video": video_modality,
            "state": state_modality,
            "action": action_modality,
            "language": language_modality,
        }
        return modality_configs

    def transform(self):
        transforms = [
            # video transforms
            # VideoToTensor(apply_to=self.video_keys),
            # VideoCrop(apply_to=self.video_keys, scale=0.95),
            # VideoResize(apply_to=self.video_keys, height=224, width=224, interpolation="linear"),
            # VideoColorJitter(
            #     apply_to=self.video_keys,
            #     brightness=0.3,
            #     contrast=0.4,
            #     saturation=0.5,
            #     hue=0.08,
            # ),
            # VideoToNumpy(apply_to=self.video_keys),
            # state transforms
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes={
                    "state.x": "q99",
                    "state.y": "q99",
                    "state.z": "q99",
                    "state.roll": "q99",
                    "state.pitch": "q99",
                    "state.yaw": "q99",
                    "state.pad": "q99",
                    "state.gripper": "binary",
                },
            ),
            # action transforms
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes={
                    "action.x": "q99",
                    "action.y": "q99",
                    "action.z": "q99",
                    "action.roll": "q99",
                    "action.pitch": "q99",
                    "action.yaw": "q99",
                    "action.gripper": "binary",
                },
            ),
            # concat transforms
            # ConcatTransform(
            #     # video_concat_order=self.video_keys,
            #     state_concat_order=self.state_keys,
            #     action_concat_order=self.action_keys,
            # ),
            # GR00TTransform(
            #     state_horizon=len(self.observation_indices),
            #     action_horizon=len(self.action_indices),
            #     max_state_dim=64,
            #     max_action_dim=32,
            # ),
        ]

        return ComposedModalityTransform(transforms=transforms)


###########################################################################################

class OxeRT1DataConfig:
    video_keys = [
        "video.image",
    ]
    state_keys = [
        "state.x",
        "state.y",
        "state.z",
        "state.rx",
        "state.ry",
        "state.rz",
        "state.rw",
        "state.gripper",
    ]
    action_keys = [
        "action.x",
        "action.y",
        "action.z",
        "action.roll",
        "action.pitch",
        "action.yaw",
        "action.gripper",
    ]
    language_keys = ["annotation.human.action.task_description"]
    observation_indices = [0]
    action_indices = list(range(16))

    def modality_config(self):
        video_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.video_keys,
        )
        state_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.state_keys,
        )
        action_modality = ModalityConfig(
            delta_indices=self.action_indices,
            modality_keys=self.action_keys,
        )
        language_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.language_keys,
        )
        modality_configs = {
            "video": video_modality,
            "state": state_modality,
            "action": action_modality,
            "language": language_modality,
        }
        return modality_configs

    def transform(self):
        transforms = [
            # video transforms
            # VideoToTensor(apply_to=self.video_keys),
            # VideoCrop(apply_to=self.video_keys, scale=0.95),
            # VideoResize(apply_to=self.video_keys, height=224, width=224, interpolation="linear"),
            # VideoColorJitter(
            #     apply_to=self.video_keys,
            #     brightness=0.3,
            #     contrast=0.4,
            #     saturation=0.5,
            #     hue=0.08,
            # ),
            # VideoToNumpy(apply_to=self.video_keys),
            # state transforms
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes={
                    "state.x": "q99",
                    "state.y": "q99",
                    "state.z": "q99",
                    "state.rx": "q99",
                    "state.ry": "q99",
                    "state.rz": "q99",
                    "state.rw": "q99",
                    "state.gripper": "binary",
                },
            ),
            # action transforms
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes={
                    "action.x": "q99",
                    "action.y": "q99",
                    "action.z": "q99",
                    "action.roll": "q99",
                    "action.pitch": "q99",
                    "action.yaw": "q99",
                    "action.gripper": "binary",
                },
            ),
            # concat transforms
            # ConcatTransform(
            #     # video_concat_order=self.video_keys,
            #     state_concat_order=self.state_keys,
            #     action_concat_order=self.action_keys,
            # ),
            # GR00TTransform(
            #     state_horizon=len(self.observation_indices),
            #     action_horizon=len(self.action_indices),
            #     max_state_dim=64,
            #     max_action_dim=32,
            # ),
        ]

        return ComposedModalityTransform(transforms=transforms)


###########################################################################################


class SingleFrankaRobotiqDeltaEefDataConfig:
    video_keys = [
        "video.base_view",
        "video.ego_view",
    ]
    state_keys = [
        "state.eef_position",
        "state.eef_rotation",
    ]
    action_keys = [
        "action.delta_eef_position",
        "action.delta_eef_rotation",
        "action.gripper_close",
    ]

    language_keys = ["annotation.human.action.task_description"]
    observation_indices = [0]
    action_indices = list(range(16))

    def modality_config(self):
        video_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.video_keys,
        )
        state_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.state_keys,
        )
        action_modality = ModalityConfig(
            delta_indices=self.action_indices,
            modality_keys=self.action_keys,
        )
        language_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.language_keys,
        )
        modality_configs = {
            "video": video_modality,
            "state": state_modality,
            "action": action_modality,
            "language": language_modality,
        }
        return modality_configs

    def transform(self):
        transforms = [
            # state transforms
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes={
                    "state.eef_position": "min_max",
                    "state.eef_rotation": "min_max",
                },
            ),
            # action transforms
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes={
                    "action.delta_eef_position": "min_max",
                    "action.delta_eef_rotation": "min_max",
                    "action.gripper_close": "binary",
                },
            ),
        ]

        return ComposedModalityTransform(transforms=transforms)

###########################################################################################

class Libero4in1DataConfig:
    video_keys = [
        "video.primary_image",
        "video.wrist_image",
    ]
    
    state_keys = [
        "state.x",
        "state.y",
        "state.z",
        "state.roll",
        "state.pitch",
        "state.yaw",
        "state.pad",
        "state.gripper",
    ]
    action_keys = [
        "action.x",
        "action.y",
        "action.z",
        "action.roll",
        "action.pitch",
        "action.yaw",
        "action.gripper",
    ]
    
    language_keys = ["annotation.human.action.task_description"]

    observation_indices = [0]
    action_indices = list(range(8))


    def modality_config(self):
        video_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.video_keys,
        )
        state_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.state_keys,
        )
        action_modality = ModalityConfig(
            delta_indices=self.action_indices,
            modality_keys=self.action_keys,
        )
        language_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.language_keys,
        )
        modality_configs = {
            "video": video_modality,
            "state": state_modality,
            "action": action_modality,
            "language": language_modality,
        }
        return modality_configs

    def transform(self):
        transforms = [
            # action transforms
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
            apply_to=self.action_keys,
            normalization_modes={
                "action.x": "min_max",
                "action.y": "min_max",
                "action.z": "min_max",
                "action.roll": "min_max",
                "action.pitch": "min_max",
                "action.yaw": "min_max",
            },
        ),
        ]

        return ComposedModalityTransform(transforms=transforms)

###########################################################################################


class SingleFrankaRobotiqDeltaJointsDataConfig:
    video_keys = [
        "video.base_view",
        "video.ego_view",
    ]
    state_keys = [
        "state.joints",
    ]
    action_keys = [
        "action.delta_joints",
        "action.gripper_close",
    ]

    language_keys = ["annotation.human.action.task_description"]
    observation_indices = [0]
    action_indices = list(range(16))

    def modality_config(self):
        video_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.video_keys,
        )
        state_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.state_keys,
        )
        action_modality = ModalityConfig(
            delta_indices=self.action_indices,
            modality_keys=self.action_keys,
        )
        language_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.language_keys,
        )
        modality_configs = {
            "video": video_modality,
            "state": state_modality,
            "action": action_modality,
            "language": language_modality,
        }
        return modality_configs

    def transform(self):
        transforms = [
            # state transforms
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes={
                    "state.joints": "min_max",
                },
            ),
            # action transforms
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes={
                    "action.delta_joints": "min_max",
                    "action.gripper_close": "binary",
                },
            ),
        ]

        return ComposedModalityTransform(transforms=transforms)


###########################################################################################

class FourierGr1ArmsWaistDataConfig:
    video_keys = ["video.ego_view"]
    state_keys = [
        "state.left_arm",
        "state.right_arm",
        "state.left_hand",
        "state.right_hand",
        "state.waist",
    ]
    action_keys = [
        "action.left_arm",
        "action.right_arm",
        "action.left_hand",
        "action.right_hand",
        "action.waist",
    ]
    language_keys = ["annotation.human.coarse_action"]
    observation_indices = [0]
    action_indices = list(range(16))


    def modality_config(self):
        video_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.video_keys,
        )
        state_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.state_keys,
        )
        action_modality = ModalityConfig(
            delta_indices=self.action_indices,
            modality_keys=self.action_keys,
        )
        language_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.language_keys,
        )
        modality_configs = {
            "video": video_modality,
            "state": state_modality,
            "action": action_modality,
            "language": language_modality,
        }
        return modality_configs

    def transform(self) -> ModalityTransform:
        transforms = [
            # video transforms
            # VideoToTensor(apply_to=self.video_keys),
            # VideoCrop(apply_to=self.video_keys, scale=0.95),
            # VideoResize(apply_to=self.video_keys, height=224, width=224, interpolation="linear"),
            # VideoColorJitter(
            #     apply_to=self.video_keys,
            #     brightness=0.3,
            #     contrast=0.4,
            #     saturation=0.5,
            #     hue=0.08,
            # ),
            # VideoToNumpy(apply_to=self.video_keys),
            # state transforms
            StateActionToTensor(apply_to=self.state_keys),
            StateActionSinCosTransform(apply_to=self.state_keys),
            # action transforms
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes={key: "min_max" for key in self.action_keys},
            ),
            # concat transforms
            # ConcatTransform(
            #     video_concat_order=self.video_keys,
            #     state_concat_order=self.state_keys,
            #     action_concat_order=self.action_keys,
            # ),
        ]
        return ComposedModalityTransform(transforms=transforms)


###########################################################################################


###########################################################################################

class SO101Config:
    #input
    video_keys = [
        "video.primary_image",
        "video.wrist_image",
    ]
    
    state_keys = [
        "state.shoulder_pan.pos",
        "state.shoulder_lift.pos",
        "state.elbow_flex.pos",
        "state.wrist_flex.pos",
        "state.wrist_roll.pos",
        "state.gripper.pos",
    ]
    language_keys = ["annotation.human.action.task_description"]

    # output
    action_keys = [
        "action.shoulder_pan.pos",
        "action.shoulder_lift.pos",
        "action.elbow_flex.pos",
        "action.wrist_flex.pos",
        "action.wrist_roll.pos",
        "action.gripper.pos",
    ]
    

    observation_indices = [0]
    action_indices = list(range(16))


    def modality_config(self):
        video_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.video_keys,
        )
        state_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.state_keys,
        )
        action_modality = ModalityConfig(
            delta_indices=self.action_indices,
            modality_keys=self.action_keys,
        )
        language_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.language_keys,
        )
        modality_configs = {
            "video": video_modality,
            "state": state_modality,
            "action": action_modality,
            "language": language_modality,
        }
        return modality_configs

    def transform(self):
        transforms = [
            # state transforms
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes={
                    key: "min_max" for key in self.state_keys
                },
            ),
            # action transforms
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes={
                    key: "min_max" for key in self.action_keys
                },
            ),
        ]

        return ComposedModalityTransform(transforms=transforms)



class ArxX5DataConfig:
    video_keys = [
        "video.cam_high",
        "video.cam_left_wrist",
        "video.cam_right_wrist",
    ]
    state_keys = [
        "state.left_joints",
        "state.right_joints",
        "state.left_gripper",
        "state.right_gripper",
    ]
    action_keys = [
        "action.left_joints",
        "action.right_joints",
        "action.left_gripper",
        "action.right_gripper",
    ]

    language_keys = ["annotation.human.action.task_description"]
    observation_indices = [0]
    action_indices = list(range(16))

    def modality_config(self):
        video_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.video_keys,
        )
        state_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.state_keys,
        )
        action_modality = ModalityConfig(
            delta_indices=self.action_indices,
            modality_keys=self.action_keys,
        )
        language_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.language_keys,
        )
        modality_configs = {
            "video": video_modality,
            "state": state_modality,
            "action": action_modality,
            "language": language_modality,
        }
        return modality_configs

    def transform(self):
        transforms = [
            # state transforms
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes={
                    "state.left_joints": "min_max",
                    "state.right_joints": "min_max",
                    "state.left_gripper": "binary",
                    "state.right_gripper": "binary",
                },
            ),
            # action transforms
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes={
                    "action.left_joints": "min_max",
                    "action.right_joints": "min_max",
                    "action.left_gripper": "binary",
                    "action.right_gripper": "binary",
                },
            ),
        ]

        return ComposedModalityTransform(transforms=transforms)

###########################################################################################


class AgilexDataConfig:
    video_keys = [
        "video.cam_high",
        "video.cam_left_wrist",
        "video.cam_right_wrist",
    ]
    state_keys = [
        "state.left_joints",
        "state.right_joints",
        "state.left_gripper",
        "state.right_gripper",
    ]
    action_keys = [
        "action.left_joints",
        "action.right_joints",#@JinhuiYE this order is different from Dataset
        "action.left_gripper",
        "action.right_gripper",
    ]

    language_keys = ["annotation.human.action.task_description"]
    observation_indices = [0]
    action_indices = list(range(16))

    def modality_config(self):
        video_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.video_keys,
        )
        state_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.state_keys,
        )
        action_modality = ModalityConfig(
            delta_indices=self.action_indices,
            modality_keys=self.action_keys,
        )
        language_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.language_keys,
        )
        modality_configs = {
            "video": video_modality,
            "state": state_modality,
            "action": action_modality,
            "language": language_modality,
        }
        return modality_configs

    def transform(self):
        transforms = [
            # state transforms
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes={
                    "state.left_joints": "min_max",
                    "state.right_joints": "min_max",
                    "state.left_gripper": "binary",
                    "state.right_gripper": "binary",
                },
            ),
            # action transforms
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes={
                    "action.left_joints": "min_max",
                    "action.right_joints": "min_max",
                    "action.left_gripper": "binary",
                    "action.right_gripper": "binary",
                },
            ),
        ]

        return ComposedModalityTransform(transforms=transforms)

###########################################################################################
# Unified Action Space Configurations
###########################################################################################

from starVLA.dataloader.gr00t_lerobot.unified_action_space import (
    UNIFIED_ACTION_SPACE,
    UNIFIED_STATE_SPACE,
    create_galaxea_r1_lite_mapping,
    create_galaxea_aligned_ee_mapping,
    create_agibot_a2d_mapping,
    RobotActionMapping,
)

###########################################################################################

class GalaxeaUnifiedComputedEEConfig:
    """
    Data config for Galaxea R1 Lite robot with UNIFIED 80-dim action space using COMPUTED EE POSE.

    This config is for datasets that provide pre-computed end-effector poses
    as action targets (e.g., Turn_On_The_Food_Pot20250618_001).

    Actions use computed EE poses, states use aligned EE poses for consistency.
    """

    # Video observations - three camera views
    video_keys = [
        "video.head_rgb",
        "video.left_wrist_rgb",
        "video.right_wrist_rgb",
    ]

    # State keys - observations, including aligned EE poses
    state_keys = [
        # Right arm joints (individual)
        "state.right_arm_joint1", "state.right_arm_joint2", "state.right_arm_joint3",
        "state.right_arm_joint4", "state.right_arm_joint5", "state.right_arm_joint6",
        "state.right_gripper",
        # Right EE pose (aligned for observation)
        "state.right_ee_x", "state.right_ee_y", "state.right_ee_z",
        "state.right_ee_qw", "state.right_ee_qx", "state.right_ee_qy", "state.right_ee_qz",

        # Left arm joints (individual)
        "state.left_arm_joint1", "state.left_arm_joint2", "state.left_arm_joint3",
        "state.left_arm_joint4", "state.left_arm_joint5", "state.left_arm_joint6",
        "state.left_gripper",
        # Left EE pose (aligned for observation)
        "state.left_ee_x", "state.left_ee_y", "state.left_ee_z",
        "state.left_ee_qw", "state.left_ee_qx", "state.left_ee_qy", "state.left_ee_qz",

        # Mobile base
        "state.chassis",
        "state.torso",
    ]

    # Action keys - using joint angles and aligned EE poses as actions
    action_keys = [
        # Right arm joints (individual)
        "action.right_arm_joint1", "action.right_arm_joint2", "action.right_arm_joint3",
        "action.right_arm_joint4", "action.right_arm_joint5", "action.right_arm_joint6",
        "action.right_gripper",

        # Left arm joints (individual)
        "action.left_arm_joint1", "action.left_arm_joint2", "action.left_arm_joint3",
        "action.left_arm_joint4", "action.left_arm_joint5", "action.left_arm_joint6",
        "action.left_gripper",

        # Aligned EE poses (actions)
        "action.aligned_right_ee_pose_x", "action.aligned_right_ee_pose_y", "action.aligned_right_ee_pose_z",
        "action.aligned_right_ee_pose_qw", "action.aligned_right_ee_pose_qx", "action.aligned_right_ee_pose_qy", "action.aligned_right_ee_pose_qz",

        "action.aligned_left_ee_pose_x", "action.aligned_left_ee_pose_y", "action.aligned_left_ee_pose_z",
        "action.aligned_left_ee_pose_qw", "action.aligned_left_ee_pose_qx", "action.aligned_left_ee_pose_qy", "action.aligned_left_ee_pose_qz",
    ]

    unified_action_key = "action.unified"
    unified_action_dim = 80

    language_keys = ["annotation.human.action.task_description"]
    observation_indices = [0]
    action_indices = list(range(8))

    robot_mapping = create_galaxea_aligned_ee_mapping()

    def modality_config(self):
        video_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.video_keys,
        )
        state_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.state_keys,
        )
        action_modality = ModalityConfig(
            delta_indices=self.action_indices,
            modality_keys=self.action_keys,
        )
        language_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.language_keys,
        )
        modality_configs = {
            "video": video_modality,
            "state": state_modality,
            "action": action_modality,
            "language": language_modality,
        }
        return modality_configs

    def transform(self):
        from starVLA.dataloader.gr00t_lerobot.transform.unified_action import UnifiedActionTransform

        transforms = [
            # State transforms - fine-grained individual dimensions
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes={
                    # Right arm joints
                    "state.right_arm_joint1": "min_max", "state.right_arm_joint2": "min_max",
                    "state.right_arm_joint3": "min_max", "state.right_arm_joint4": "min_max",
                    "state.right_arm_joint5": "min_max", "state.right_arm_joint6": "min_max",
                    "state.right_gripper": "min_max",
                    # Right EE pose
                    "state.right_ee_x": "min_max", "state.right_ee_y": "min_max", "state.right_ee_z": "min_max",
                    "state.right_ee_qw": "min_max", "state.right_ee_qx": "min_max",
                    "state.right_ee_qy": "min_max", "state.right_ee_qz": "min_max",

                    # Left arm joints
                    "state.left_arm_joint1": "min_max", "state.left_arm_joint2": "min_max",
                    "state.left_arm_joint3": "min_max", "state.left_arm_joint4": "min_max",
                    "state.left_arm_joint5": "min_max", "state.left_arm_joint6": "min_max",
                    "state.left_gripper": "min_max",
                    # Left EE pose
                    "state.left_ee_x": "min_max", "state.left_ee_y": "min_max", "state.left_ee_z": "min_max",
                    "state.left_ee_qw": "min_max", "state.left_ee_qx": "min_max",
                    "state.left_ee_qy": "min_max", "state.left_ee_qz": "min_max",

                    "state.chassis": "min_max", "state.torso": "min_max",
                },
            ),
            # Action transforms - computed EE poses as actions
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes={
                    # Right arm joints
                    "action.right_arm_joint1": "min_max", "action.right_arm_joint2": "min_max",
                    "action.right_arm_joint3": "min_max", "action.right_arm_joint4": "min_max",
                    "action.right_arm_joint5": "min_max", "action.right_arm_joint6": "min_max",
                    "action.right_gripper": "min_max",

                    # Left arm joints
                    "action.left_arm_joint1": "min_max", "action.left_arm_joint2": "min_max",
                    "action.left_arm_joint3": "min_max", "action.left_arm_joint4": "min_max",
                    "action.left_arm_joint5": "min_max", "action.left_arm_joint6": "min_max",
                    "action.left_gripper": "min_max",

                    # Aligned EE poses (actions)
                    "action.aligned_right_ee_pose_x": "min_max", "action.aligned_right_ee_pose_y": "min_max",
                    "action.aligned_right_ee_pose_z": "min_max", "action.aligned_right_ee_pose_qw": "min_max",
                    "action.aligned_right_ee_pose_qx": "min_max", "action.aligned_right_ee_pose_qy": "min_max",
                    "action.aligned_right_ee_pose_qz": "min_max",

                    "action.aligned_left_ee_pose_x": "min_max", "action.aligned_left_ee_pose_y": "min_max",
                    "action.aligned_left_ee_pose_z": "min_max", "action.aligned_left_ee_pose_qw": "min_max",
                    "action.aligned_left_ee_pose_qx": "min_max", "action.aligned_left_ee_pose_qy": "min_max",
                    "action.aligned_left_ee_pose_qz": "min_max",
                },
            ),
            # Map to unified action space
            UnifiedActionTransform(
                robot_mapping=self.robot_mapping,
                action_keys=self.action_keys,
                state_keys=[],  # EE info already in actions
                output_key=self.unified_action_key,
                include_ee_from_state=False,  # EE info is already in actions
            ),
        ]

        return ComposedModalityTransform(transforms=transforms)

###########################################################################################


class AgiBotA2DDataConfig:
    """
    Data config for AgiBot A2D robot with joint-level actions.

    This config is for datasets with joint position control:
    - 14 joint positions (7 per arm)
    - 2 effector positions
    - 2 head positions
    - 2 waist positions
    - 2 velocity commands
    """

    # Video observations - three camera views
    video_keys = [
        "video.top_head",
        "video.hand_left",
        "video.hand_right",
    ]

    # State observations - component-wise for nested arrays
    state_keys = [
        "state.robot_position_x", "state.robot_position_y", "state.robot_position_z",
        "state.robot_orientation_w", "state.robot_orientation_x", "state.robot_orientation_y", "state.robot_orientation_z",
        "state.joint_current_value",
        "state.end_position_left_x", "state.end_position_left_y", "state.end_position_left_z",
        "state.end_position_right_x", "state.end_position_right_y", "state.end_position_right_z",
        "state.end_orientation_left_w", "state.end_orientation_left_x", "state.end_orientation_left_y", "state.end_orientation_left_z",
        "state.end_orientation_right_w", "state.end_orientation_right_x", "state.end_orientation_right_y", "state.end_orientation_right_z",
    ]

    # Action keys - joint-level control
    action_keys = [
        # Left arm joints (7 joints)
        "action.left_arm_joint1", "action.left_arm_joint2", "action.left_arm_joint3",
        "action.left_arm_joint4", "action.left_arm_joint5", "action.left_arm_joint6",
        "action.left_arm_joint7",

        # Right arm joints (7 joints)
        "action.right_arm_joint1", "action.right_arm_joint2", "action.right_arm_joint3",
        "action.right_arm_joint4", "action.right_arm_joint5", "action.right_arm_joint6",
        "action.right_arm_joint7",

        # Effectors (grippers)
        "action.left_effector", "action.right_effector",

        # Head control
        "action.head_yaw", "action.head_pitch",

        # Waist control
        "action.waist_yaw", "action.waist_pitch",

        # Base velocity
        "action.velocity_x", "action.velocity_y",

        # Aligned EE poses from action.end.aligned_position and action.end.aligned_orientation
        "action.aligned_left_ee_x", "action.aligned_left_ee_y", "action.aligned_left_ee_z",
        "action.aligned_left_ee_qw", "action.aligned_left_ee_qx", "action.aligned_left_ee_qy", "action.aligned_left_ee_qz",
        "action.aligned_right_ee_x", "action.aligned_right_ee_y", "action.aligned_right_ee_z",
        "action.aligned_right_ee_qw", "action.aligned_right_ee_qx", "action.aligned_right_ee_qy", "action.aligned_right_ee_qz",
    ]

    unified_action_key = "action.unified"
    unified_action_dim = 80

    language_keys = ["annotation.human.action.task_description"]
    observation_indices = [0]
    action_indices = list(range(8))

    robot_mapping = create_agibot_a2d_mapping()

    def modality_config(self):
        video_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.video_keys,
        )
        state_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.state_keys,
        )
        action_modality = ModalityConfig(
            delta_indices=self.action_indices,
            modality_keys=self.action_keys,
        )
        language_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.language_keys,
        )
        modality_configs = {
            "video": video_modality,
            "state": state_modality,
            "action": action_modality,
            "language": language_modality,
        }
        return modality_configs

    def transform(self):
        from starVLA.dataloader.gr00t_lerobot.transform.unified_action import UnifiedActionTransform

        transforms = [
            # State transforms
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes={
                    "state.robot_position_x": "min_max", "state.robot_position_y": "min_max", "state.robot_position_z": "min_max",
                    "state.robot_orientation_w": "min_max", "state.robot_orientation_x": "min_max",
                    "state.robot_orientation_y": "min_max", "state.robot_orientation_z": "min_max",
                    "state.joint_current_value": "min_max",
                    "state.end_position_left_x": "min_max", "state.end_position_left_y": "min_max", "state.end_position_left_z": "min_max",
                    "state.end_position_right_x": "min_max", "state.end_position_right_y": "min_max", "state.end_position_right_z": "min_max",
                    "state.end_orientation_left_w": "min_max", "state.end_orientation_left_x": "min_max",
                    "state.end_orientation_left_y": "min_max", "state.end_orientation_left_z": "min_max",
                    "state.end_orientation_right_w": "min_max", "state.end_orientation_right_x": "min_max",
                    "state.end_orientation_right_y": "min_max", "state.end_orientation_right_z": "min_max",
                },
            ),
            # Action transforms
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes={
                    # Left arm joints
                    "action.left_arm_joint1": "min_max", "action.left_arm_joint2": "min_max",
                    "action.left_arm_joint3": "min_max", "action.left_arm_joint4": "min_max",
                    "action.left_arm_joint5": "min_max", "action.left_arm_joint6": "min_max",
                    "action.left_arm_joint7": "min_max",

                    # Right arm joints
                    "action.right_arm_joint1": "min_max", "action.right_arm_joint2": "min_max",
                    "action.right_arm_joint3": "min_max", "action.right_arm_joint4": "min_max",
                    "action.right_arm_joint5": "min_max", "action.right_arm_joint6": "min_max",
                    "action.right_arm_joint7": "min_max",

                    # Effectors, head, waist, velocity
                    "action.left_effector": "min_max", "action.right_effector": "min_max",
                    "action.head_yaw": "min_max", "action.head_pitch": "min_max",
                    "action.waist_yaw": "min_max", "action.waist_pitch": "min_max",
                    "action.velocity_x": "min_max", "action.velocity_y": "min_max",

                    # Aligned EE poses
                    "action.aligned_left_ee_x": "min_max", "action.aligned_left_ee_y": "min_max",
                    "action.aligned_left_ee_z": "min_max", "action.aligned_left_ee_qw": "min_max",
                    "action.aligned_left_ee_qx": "min_max", "action.aligned_left_ee_qy": "min_max",
                    "action.aligned_left_ee_qz": "min_max",
                    "action.aligned_right_ee_x": "min_max", "action.aligned_right_ee_y": "min_max",
                    "action.aligned_right_ee_z": "min_max", "action.aligned_right_ee_qw": "min_max",
                    "action.aligned_right_ee_qx": "min_max", "action.aligned_right_ee_qy": "min_max",
                    "action.aligned_right_ee_qz": "min_max",
                },
            ),
            # Map to unified action space
            UnifiedActionTransform(
                robot_mapping=self.robot_mapping,
                action_keys=self.action_keys,
                state_keys=[],  # State info handled separately
                output_key=self.unified_action_key,
                include_ee_from_state=False,
            ),
        ]

        return ComposedModalityTransform(transforms=transforms)


###########################################################################################


class R1ProDataConfig:
    """
    Data config for R1Pro robot with direct joint-level actions.

    This config is for R1Pro datasets with:
    - Three camera views: left_wrist, right_wrist, head (RGB)
    - State observations: robot state (256-dim) and camera relative poses (21-dim)
    - Actions: 23-dim vector representing base, torso, left_arm, left_gripper, right_arm, right_gripper
    """

    # Video observations - three camera views (RGB only)
    video_keys = [
        "video.left_wrist_rgb",
        "video.right_wrist_rgb",
        "video.head_rgb",
    ]

    # State keys - robot state and camera relative poses
    state_keys = [
        "state.robot_state",  # 256-dim robot state
        "state.cam_rel_poses",  # 21-dim camera relative poses
    ]

    # Action keys - split the 23-dim action vector into individual components
    action_keys = [
        # Base (3 dimensions: indices 0-2)
        "action.base_x", "action.base_y", "action.base_theta",
        # Torso (4 dimensions: indices 3-6)
        "action.torso_joint1", "action.torso_joint2", "action.torso_joint3", "action.torso_joint4",
        # Left arm (7 dimensions: indices 7-13)
        "action.left_arm_joint1", "action.left_arm_joint2", "action.left_arm_joint3",
        "action.left_arm_joint4", "action.left_arm_joint5", "action.left_arm_joint6",
        "action.left_arm_joint7",
        # Left gripper (1 dimension: index 14)
        "action.left_gripper",
        # Right arm (7 dimensions: indices 15-21)
        "action.right_arm_joint1", "action.right_arm_joint2", "action.right_arm_joint3",
        "action.right_arm_joint4", "action.right_arm_joint5", "action.right_arm_joint6",
        "action.right_arm_joint7",
        # Right gripper (1 dimension: index 22)
        "action.right_gripper",
    ]

    language_keys = ["annotation.human.action.task_description"]
    observation_indices = [0]
    action_indices = list(range(8))

    def modality_config(self):
        video_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.video_keys,
        )
        state_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.state_keys,
        )
        action_modality = ModalityConfig(
            delta_indices=self.action_indices,
            modality_keys=self.action_keys,
        )
        language_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.language_keys,
        )
        modality_configs = {
            "video": video_modality,
            "state": state_modality,
            "action": action_modality,
            "language": language_modality,
        }
        return modality_configs

    def transform(self) -> ModalityTransform:
        transforms = [
            # Video transforms
            # VideoToTensor(apply_to=self.video_keys),
            # VideoResize(apply_to=self.video_keys, height=224, width=224, interpolation="linear"),
            # VideoColorJitter(
            #     apply_to=self.video_keys,
            #     brightness=0.3,
            #     contrast=0.4,
            #     saturation=0.5,
            #     hue=0.08,
            # ),
            # VideoToNumpy(apply_to=self.video_keys),

            # State transforms
            StateActionToTensor(apply_to=self.state_keys),

            # Action transforms - data loader automatically handles indexing based on modality.json
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes={key: "min_max" for key in self.action_keys},
            ),
        ]
        return ComposedModalityTransform(transforms=transforms)


###########################################################################################



ROBOT_TYPE_CONFIG_MAP = {
    "libero_franka": Libero4in1DataConfig(),
    "oxe_droid": OxeDroidDataConfig(),
    "oxe_bridge": OxeBridgeDataConfig(),
    "oxe_rt1": OxeRT1DataConfig(),
    "SO101": SO101Config(),
    "demo_sim_franka_delta_joints": SingleFrankaRobotiqDeltaJointsDataConfig(),
    "arx_x5": ArxX5DataConfig(),
    "robotwin": AgilexDataConfig(),
    "custom_robot_config": SingleFrankaRobotiqDeltaEefDataConfig(),
    "fourier_gr1_arms_waist": FourierGr1ArmsWaistDataConfig(),
    # Aliases for mixtures.py compatibility
    "galaxea_r1_lite_computed_ee": GalaxeaUnifiedComputedEEConfig(),
    "agibot_a2d": AgiBotA2DDataConfig(),
    "R1Pro": R1ProDataConfig(),
}

