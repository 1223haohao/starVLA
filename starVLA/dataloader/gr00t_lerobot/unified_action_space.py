# SPDX-FileCopyrightText: Copyright (c) 2025
# SPDX-License-Identifier: Apache-2.0
"""
Unified Action Space Definition

This module defines a unified 80-dimensional action space that can accommodate
various robot configurations including:
- Single/dual arm robots
- Robots with/without mobile base
- Robots with simple grippers or dexterous hands
- Robots with head/torso joints

The action space is designed to be sparse - robots fill in the dimensions
they use and leave others as zeros.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass
class UnifiedActionSpaceConfig:
    """
    统一的80维Action Space定义 - 细粒度维度拆分版本

    Index   维度名称                    物理量                    单位           备注
    ─────────────────────────────────────────────────────────────────────────
    右臂关节 (逐个维度)
    0       right_arm_joint1            右臂关节1位置             弧度
    1       right_arm_joint2            右臂关节2位置             弧度
    2       right_arm_joint3            右臂关节3位置             弧度
    3       right_arm_joint4            右臂关节4位置             弧度
    4       right_arm_joint5            右臂关节5位置             弧度
    5       right_arm_joint6            右臂关节6位置             弧度
    6       right_arm_joint7            右臂关节7位置             弧度

    右末端执行器位置
    7       right_ee_x                  右末端执行器X位置         米
    8       right_ee_y                  右末端执行器Y位置         米
    9       right_ee_z                  右末端执行器Z位置         米

    右末端执行器姿态 (四元数)
    10      right_ee_qw                 右末端执行器四元数W       无单位
    11      right_ee_qx                 右末端执行器四元数X       无单位
    12      right_ee_qy                 右末端执行器四元数Y       无单位
    13      right_ee_qz                 右末端执行器四元数Z       无单位

    右手
    14      right_gripper               右夹爪开合度              归一化 [0,1]
    15-26   right_finger_joints         右手手指关节              弧度/归一化    12DoF预留

    左臂关节 (逐个维度)
    27      left_arm_joint1             左臂关节1位置             弧度
    28      left_arm_joint2             左臂关节2位置             弧度
    29      left_arm_joint3             左臂关节3位置             弧度
    30      left_arm_joint4             左臂关节4位置             弧度
    31      left_arm_joint5             左臂关节5位置             弧度
    32      left_arm_joint6             左臂关节6位置             弧度
    33      left_arm_joint7             左臂关节7位置             弧度

    左末端执行器位置
    34      left_ee_x                   左末端执行器X位置         米
    35      left_ee_y                   左末端执行器Y位置         米
    36      left_ee_z                   左末端执行器Z位置         米

    左末端执行器姿态 (四元数)
    37      left_ee_qw                  左末端执行器四元数W       无单位
    38      left_ee_qx                  左末端执行器四元数X       无单位
    39      left_ee_qy                  左末端执行器四元数Y       无单位
    40      left_ee_qz                  左末端执行器四元数Z       无单位

    左手
    41      left_gripper                左夹爪开合度              归一化 [0,1]
    42-53   left_finger_joints          左手手指关节              弧度/归一化    12DoF预留

    底盘/移动基座
    54      chassis_x                   底盘X位置                 米
    55      chassis_y                   底盘Y位置                 米
    56      chassis_z                   底盘Z位置                 米
    57      chassis_qw                  底盘四元数W               无单位
    58      chassis_qx                  底盘四元数X               无单位
    59      chassis_qy                  底盘四元数Y               无单位
    60      chassis_qz                  底盘四元数Z               无单位

    头部
    61      head_yaw                    头部偏航角                弧度
    62      head_pitch                  头部俯仰角                弧度

    躯干/腰部
    63      torso_pitch                 躯干俯仰角                弧度
    64      torso_roll                  躯干横滚角                弧度
    65      torso_lift                  躯干升降                  米

    预留
    66-79   reserved                    预留                      —              未来扩展
    """

    # Total dimension
    TOTAL_DIM: int = 80

    # Right Arm Joints (Individual dimensions)
    RIGHT_ARM_JOINT1: int = 0
    RIGHT_ARM_JOINT2: int = 1
    RIGHT_ARM_JOINT3: int = 2
    RIGHT_ARM_JOINT4: int = 3
    RIGHT_ARM_JOINT5: int = 4
    RIGHT_ARM_JOINT6: int = 5
    RIGHT_ARM_JOINT7: int = 6

    # Right EE Position (Individual dimensions)
    RIGHT_EE_X: int = 7
    RIGHT_EE_Y: int = 8
    RIGHT_EE_Z: int = 9

    # Right EE Orientation (Quaternion components)
    RIGHT_EE_QW: int = 10
    RIGHT_EE_QX: int = 11
    RIGHT_EE_QY: int = 12
    RIGHT_EE_QZ: int = 13

    # Right Hand
    RIGHT_GRIPPER: int = 14
    RIGHT_FINGER_START: int = 15
    RIGHT_FINGER_END: int = 27

    # Left Arm Joints (Individual dimensions)
    LEFT_ARM_JOINT1: int = 27
    LEFT_ARM_JOINT2: int = 28
    LEFT_ARM_JOINT3: int = 29
    LEFT_ARM_JOINT4: int = 30
    LEFT_ARM_JOINT5: int = 31
    LEFT_ARM_JOINT6: int = 32
    LEFT_ARM_JOINT7: int = 33

    # Left EE Position (Individual dimensions)
    LEFT_EE_X: int = 34
    LEFT_EE_Y: int = 35
    LEFT_EE_Z: int = 36

    # Left EE Orientation (Quaternion components)
    LEFT_EE_QW: int = 37
    LEFT_EE_QX: int = 38
    LEFT_EE_QY: int = 39
    LEFT_EE_QZ: int = 40

    # Left Hand
    LEFT_GRIPPER: int = 41
    LEFT_FINGER_START: int = 42
    LEFT_FINGER_END: int = 54

    # Mobile Base / Chassis
    CHASSIS_X: int = 54
    CHASSIS_Y: int = 55
    CHASSIS_Z: int = 56
    CHASSIS_QW: int = 57
    CHASSIS_QX: int = 58
    CHASSIS_QY: int = 59
    CHASSIS_QZ: int = 60

    # Head
    HEAD_YAW: int = 61
    HEAD_PITCH: int = 62

    # Torso / Waist
    TORSO_PITCH: int = 63
    TORSO_ROLL: int = 64
    TORSO_LIFT: int = 65

    # Reserved
    RESERVED_START: int = 66
    RESERVED_END: int = 80

    # Backward compatibility - aggregated ranges (for existing code)
    RIGHT_ARM_JOINT_START: int = 0
    RIGHT_ARM_JOINT_END: int = 7
    RIGHT_EE_POS_START: int = 7
    RIGHT_EE_POS_END: int = 10
    RIGHT_EE_QUAT_START: int = 10
    RIGHT_EE_QUAT_END: int = 14
    RIGHT_GRIPPER_START: int = 14
    RIGHT_GRIPPER_END: int = 15
    LEFT_ARM_JOINT_START: int = 27
    LEFT_ARM_JOINT_END: int = 34
    LEFT_EE_POS_START: int = 34
    LEFT_EE_POS_END: int = 37
    LEFT_EE_QUAT_START: int = 37
    LEFT_EE_QUAT_END: int = 41
    LEFT_GRIPPER_START: int = 41
    LEFT_GRIPPER_END: int = 42
    CHASSIS_POS_START: int = 54
    CHASSIS_POS_END: int = 57
    CHASSIS_QUAT_START: int = 57
    CHASSIS_QUAT_END: int = 61
    HEAD_JOINT_START: int = 61
    HEAD_JOINT_END: int = 63
    TORSO_JOINT_START: int = 63
    TORSO_JOINT_END: int = 66


# Global instance
UNIFIED_ACTION_SPACE = UnifiedActionSpaceConfig()


@dataclass
class ActionMapping:
    """
    Defines how to map a source action field to the unified action space.
    
    Attributes:
        source_key: The original key in the dataset (e.g., "action.right_arm")
        source_start: Start index in the source data
        source_end: End index in the source data
        target_start: Start index in the unified action space
        target_end: End index in the unified action space
        transform: Optional transformation function name (e.g., "normalize", "to_quaternion")
    """
    source_key: str
    source_start: int
    source_end: int
    target_start: int
    target_end: int
    transform: Optional[str] = None


@dataclass 
class StateMapping:
    """
    Defines how to map a source state field to a unified state representation.
    Similar to ActionMapping but for observation states.
    """
    source_key: str
    source_start: int
    source_end: int
    target_start: int
    target_end: int
    transform: Optional[str] = None


@dataclass
class RobotActionMapping:
    """
    Complete action mapping configuration for a specific robot type.
    """
    robot_name: str
    action_dim: int  # Original action dimension
    unified_dim: int = 80  # Unified action space dimension
    
    # Action mappings from robot-specific to unified space
    action_mappings: List[ActionMapping] = field(default_factory=list)
    
    # State mappings (optional, for ee_pose etc.)
    state_mappings: List[StateMapping] = field(default_factory=list)
    
    # Mask indicating which dimensions are valid for this robot
    # True = valid/used, False = padded/unused
    action_mask: List[bool] = field(default_factory=list)
    
    def __post_init__(self):
        if not self.action_mask:
            self.action_mask = [False] * self.unified_dim
            # Set mask based on mappings
            for mapping in self.action_mappings:
                for i in range(mapping.target_start, mapping.target_end):
                    self.action_mask[i] = True


# ============================================================================
# Pre-defined Robot Mappings
# ============================================================================

def create_galaxea_r1_lite_mapping() -> RobotActionMapping:
    """
    Create action mapping for Galaxea R1 Lite robot.

    Galaxea R1 Lite has:
    - Left arm: 6 joints (action.left_arm)
    - Right arm: 6 joints (action.right_arm)
    - Left gripper: 1 (action.left_gripper)
    - Right gripper: 1 (action.right_gripper)
    - Chassis velocities: 3 (action.chassis.velocities) - velocity control, skip for position-based action space
    - Torso velocities: 6 (action.torso.velocities) - velocity control, skip for position-based action space

    State data that can be mapped:
    - EE poses: left/right ee_pose (7D each) - position + quaternion
    - Chassis state: chassis position/orientation (6D)
    - Torso state: torso joint positions (4D)
    - Aligned EE poses: aligned versions if available (more accurate)
    """
    UAS = UNIFIED_ACTION_SPACE

    action_mappings = [
        # Right arm joints - individual mappings for fine-grained control
        ActionMapping(
            source_key="action.right_arm",
            source_start=0, source_end=1,
            target_start=UAS.RIGHT_ARM_JOINT1,
            target_end=UAS.RIGHT_ARM_JOINT1 + 1,
        ),
        ActionMapping(
            source_key="action.right_arm",
            source_start=1, source_end=2,
            target_start=UAS.RIGHT_ARM_JOINT2,
            target_end=UAS.RIGHT_ARM_JOINT2 + 1,
        ),
        ActionMapping(
            source_key="action.right_arm",
            source_start=2, source_end=3,
            target_start=UAS.RIGHT_ARM_JOINT3,
            target_end=UAS.RIGHT_ARM_JOINT3 + 1,
        ),
        ActionMapping(
            source_key="action.right_arm",
            source_start=3, source_end=4,
            target_start=UAS.RIGHT_ARM_JOINT4,
            target_end=UAS.RIGHT_ARM_JOINT4 + 1,
        ),
        ActionMapping(
            source_key="action.right_arm",
            source_start=4, source_end=5,
            target_start=UAS.RIGHT_ARM_JOINT5,
            target_end=UAS.RIGHT_ARM_JOINT5 + 1,
        ),
        ActionMapping(
            source_key="action.right_arm",
            source_start=5, source_end=6,
            target_start=UAS.RIGHT_ARM_JOINT6,
            target_end=UAS.RIGHT_ARM_JOINT6 + 1,
        ),

        # Right gripper
        ActionMapping(
            source_key="action.right_gripper",
            source_start=0, source_end=1,
            target_start=UAS.RIGHT_GRIPPER,
            target_end=UAS.RIGHT_GRIPPER + 1,
        ),

        # Left arm joints - individual mappings for fine-grained control
        ActionMapping(
            source_key="action.left_arm",
            source_start=0, source_end=1,
            target_start=UAS.LEFT_ARM_JOINT1,
            target_end=UAS.LEFT_ARM_JOINT1 + 1,
        ),
        ActionMapping(
            source_key="action.left_arm",
            source_start=1, source_end=2,
            target_start=UAS.LEFT_ARM_JOINT2,
            target_end=UAS.LEFT_ARM_JOINT2 + 1,
        ),
        ActionMapping(
            source_key="action.left_arm",
            source_start=2, source_end=3,
            target_start=UAS.LEFT_ARM_JOINT3,
            target_end=UAS.LEFT_ARM_JOINT3 + 1,
        ),
        ActionMapping(
            source_key="action.left_arm",
            source_start=3, source_end=4,
            target_start=UAS.LEFT_ARM_JOINT4,
            target_end=UAS.LEFT_ARM_JOINT4 + 1,
        ),
        ActionMapping(
            source_key="action.left_arm",
            source_start=4, source_end=5,
            target_start=UAS.LEFT_ARM_JOINT5,
            target_end=UAS.LEFT_ARM_JOINT5 + 1,
        ),
        ActionMapping(
            source_key="action.left_arm",
            source_start=5, source_end=6,
            target_start=UAS.LEFT_ARM_JOINT6,
            target_end=UAS.LEFT_ARM_JOINT6 + 1,
        ),

        # Left gripper
        ActionMapping(
            source_key="action.left_gripper",
            source_start=0, source_end=1,
            target_start=UAS.LEFT_GRIPPER,
            target_end=UAS.LEFT_GRIPPER + 1,
        ),
    ]

    # State mappings for ee_pose and other state data - fine-grained mappings
    state_mappings = [
        # Right EE position - individual dimensions
        StateMapping(
            source_key="observation.state.aligned_right_ee_pose",
            source_start=0, source_end=1,
            target_start=UAS.RIGHT_EE_X,
            target_end=UAS.RIGHT_EE_X + 1,
        ),
        StateMapping(
            source_key="observation.state.aligned_right_ee_pose",
            source_start=1, source_end=2,
            target_start=UAS.RIGHT_EE_Y,
            target_end=UAS.RIGHT_EE_Y + 1,
        ),
        StateMapping(
            source_key="observation.state.aligned_right_ee_pose",
            source_start=2, source_end=3,
            target_start=UAS.RIGHT_EE_Z,
            target_end=UAS.RIGHT_EE_Z + 1,
        ),

        # Right EE quaternion - individual components
        StateMapping(
            source_key="observation.state.aligned_right_ee_pose",
            source_start=3, source_end=4,
            target_start=UAS.RIGHT_EE_QW,
            target_end=UAS.RIGHT_EE_QW + 1,
        ),
        StateMapping(
            source_key="observation.state.aligned_right_ee_pose",
            source_start=4, source_end=5,
            target_start=UAS.RIGHT_EE_QX,
            target_end=UAS.RIGHT_EE_QX + 1,
        ),
        StateMapping(
            source_key="observation.state.aligned_right_ee_pose",
            source_start=5, source_end=6,
            target_start=UAS.RIGHT_EE_QY,
            target_end=UAS.RIGHT_EE_QY + 1,
        ),
        StateMapping(
            source_key="observation.state.aligned_right_ee_pose",
            source_start=6, source_end=7,
            target_start=UAS.RIGHT_EE_QZ,
            target_end=UAS.RIGHT_EE_QZ + 1,
        ),

        # Left EE position - individual dimensions
        StateMapping(
            source_key="observation.state.aligned_left_ee_pose",
            source_start=0, source_end=1,
            target_start=UAS.LEFT_EE_X,
            target_end=UAS.LEFT_EE_X + 1,
        ),
        StateMapping(
            source_key="observation.state.aligned_left_ee_pose",
            source_start=1, source_end=2,
            target_start=UAS.LEFT_EE_Y,
            target_end=UAS.LEFT_EE_Y + 1,
        ),
        StateMapping(
            source_key="observation.state.aligned_left_ee_pose",
            source_start=2, source_end=3,
            target_start=UAS.LEFT_EE_Z,
            target_end=UAS.LEFT_EE_Z + 1,
        ),

        # Left EE quaternion - individual components
        StateMapping(
            source_key="observation.state.aligned_left_ee_pose",
            source_start=3, source_end=4,
            target_start=UAS.LEFT_EE_QW,
            target_end=UAS.LEFT_EE_QW + 1,
        ),
        StateMapping(
            source_key="observation.state.aligned_left_ee_pose",
            source_start=4, source_end=5,
            target_start=UAS.LEFT_EE_QX,
            target_end=UAS.LEFT_EE_QX + 1,
        ),
        StateMapping(
            source_key="observation.state.aligned_left_ee_pose",
            source_start=5, source_end=6,
            target_start=UAS.LEFT_EE_QY,
            target_end=UAS.LEFT_EE_QY + 1,
        ),
        StateMapping(
            source_key="observation.state.aligned_left_ee_pose",
            source_start=6, source_end=7,
            target_start=UAS.LEFT_EE_QZ,
            target_end=UAS.LEFT_EE_QZ + 1,
        ),
        # Chassis position - individual dimensions
        StateMapping(
            source_key="observation.state.chassis",
            source_start=0, source_end=1,
            target_start=UAS.CHASSIS_X,
            target_end=UAS.CHASSIS_X + 1,
        ),
        StateMapping(
            source_key="observation.state.chassis",
            source_start=1, source_end=2,
            target_start=UAS.CHASSIS_Y,
            target_end=UAS.CHASSIS_Y + 1,
        ),
        StateMapping(
            source_key="observation.state.chassis",
            source_start=2, source_end=3,
            target_start=UAS.CHASSIS_Z,
            target_end=UAS.CHASSIS_Z + 1,
        ),

        # Chassis orientation - quaternion components (assuming roll, pitch, yaw -> qw, qx, qy, qz)
        StateMapping(
            source_key="observation.state.chassis",
            source_start=3, source_end=4,
            target_start=UAS.CHASSIS_QW,
            target_end=UAS.CHASSIS_QW + 1,
        ),
        StateMapping(
            source_key="observation.state.chassis",
            source_start=4, source_end=5,
            target_start=UAS.CHASSIS_QX,
            target_end=UAS.CHASSIS_QX + 1,
        ),
        StateMapping(
            source_key="observation.state.chassis",
            source_start=5, source_end=6,
            target_start=UAS.CHASSIS_QY,
            target_end=UAS.CHASSIS_QY + 1,
        ),

        # Torso joints - individual dimensions
        StateMapping(
            source_key="observation.state.torso",
            source_start=0, source_end=1,
            target_start=UAS.TORSO_PITCH,
            target_end=UAS.TORSO_PITCH + 1,
        ),
        StateMapping(
            source_key="observation.state.torso",
            source_start=1, source_end=2,
            target_start=UAS.TORSO_ROLL,
            target_end=UAS.TORSO_ROLL + 1,
        ),
        StateMapping(
            source_key="observation.state.torso",
            source_start=2, source_end=3,
            target_start=UAS.TORSO_LIFT,
            target_end=UAS.TORSO_LIFT + 1,
        ),
    ]

    return RobotActionMapping(
        robot_name="galaxea_r1_lite",
        action_dim=14,  # 6+6+1+1
        action_mappings=action_mappings,
        state_mappings=state_mappings,
    )


def create_galaxea_aligned_ee_mapping() -> RobotActionMapping:
    """
    Create action mapping for Galaxea R1 Lite robot with JOINT ANGLES + ALIGNED EE POSE as actions.

    This mapping supports datasets with both joint-level and end-effector control:
    - Joint angles for individual joint control
    - Aligned EE poses for end-effector control

    Actions are mapped from individual components:
    - action.right_arm_joint1-6 -> Right arm joints in unified space
    - action.left_arm_joint1-6 -> Left arm joints in unified space
    - action.aligned_right_ee_pose_x/y/z/qw/qx/qy/qz -> Right EE components in unified space
    - action.aligned_left_ee_pose_x/y/z/qw/qx/qy/qz -> Left EE components in unified space
    - action.right_gripper, action.left_gripper -> Grippers

    States use aligned EE poses for observation consistency.
    """
    UAS = UNIFIED_ACTION_SPACE

    action_mappings = [
        # Right arm joints - individual dimensions
        ActionMapping(
            source_key="action.right_arm_joint1",
            source_start=0, source_end=1,
            target_start=UAS.RIGHT_ARM_JOINT1,
            target_end=UAS.RIGHT_ARM_JOINT1 + 1,
        ),
        ActionMapping(
            source_key="action.right_arm_joint2",
            source_start=0, source_end=1,
            target_start=UAS.RIGHT_ARM_JOINT2,
            target_end=UAS.RIGHT_ARM_JOINT2 + 1,
        ),
        ActionMapping(
            source_key="action.right_arm_joint3",
            source_start=0, source_end=1,
            target_start=UAS.RIGHT_ARM_JOINT3,
            target_end=UAS.RIGHT_ARM_JOINT3 + 1,
        ),
        ActionMapping(
            source_key="action.right_arm_joint4",
            source_start=0, source_end=1,
            target_start=UAS.RIGHT_ARM_JOINT4,
            target_end=UAS.RIGHT_ARM_JOINT4 + 1,
        ),
        ActionMapping(
            source_key="action.right_arm_joint5",
            source_start=0, source_end=1,
            target_start=UAS.RIGHT_ARM_JOINT5,
            target_end=UAS.RIGHT_ARM_JOINT5 + 1,
        ),
        ActionMapping(
            source_key="action.right_arm_joint6",
            source_start=0, source_end=1,
            target_start=UAS.RIGHT_ARM_JOINT6,
            target_end=UAS.RIGHT_ARM_JOINT6 + 1,
        ),

        # Left arm joints - individual dimensions
        ActionMapping(
            source_key="action.left_arm_joint1",
            source_start=0, source_end=1,
            target_start=UAS.LEFT_ARM_JOINT1,
            target_end=UAS.LEFT_ARM_JOINT1 + 1,
        ),
        ActionMapping(
            source_key="action.left_arm_joint2",
            source_start=0, source_end=1,
            target_start=UAS.LEFT_ARM_JOINT2,
            target_end=UAS.LEFT_ARM_JOINT2 + 1,
        ),
        ActionMapping(
            source_key="action.left_arm_joint3",
            source_start=0, source_end=1,
            target_start=UAS.LEFT_ARM_JOINT3,
            target_end=UAS.LEFT_ARM_JOINT3 + 1,
        ),
        ActionMapping(
            source_key="action.left_arm_joint4",
            source_start=0, source_end=1,
            target_start=UAS.LEFT_ARM_JOINT4,
            target_end=UAS.LEFT_ARM_JOINT4 + 1,
        ),
        ActionMapping(
            source_key="action.left_arm_joint5",
            source_start=0, source_end=1,
            target_start=UAS.LEFT_ARM_JOINT5,
            target_end=UAS.LEFT_ARM_JOINT5 + 1,
        ),
        ActionMapping(
            source_key="action.left_arm_joint6",
            source_start=0, source_end=1,
            target_start=UAS.LEFT_ARM_JOINT6,
            target_end=UAS.LEFT_ARM_JOINT6 + 1,
        ),

        # Right aligned EE pose - individual dimensions (component-wise)
        ActionMapping(
            source_key="action.aligned_right_ee_pose_x",
            source_start=0, source_end=1,
            target_start=UAS.RIGHT_EE_X,
            target_end=UAS.RIGHT_EE_X + 1,
        ),
        ActionMapping(
            source_key="action.aligned_right_ee_pose_y",
            source_start=0, source_end=1,
            target_start=UAS.RIGHT_EE_Y,
            target_end=UAS.RIGHT_EE_Y + 1,
        ),
        ActionMapping(
            source_key="action.aligned_right_ee_pose_z",
            source_start=0, source_end=1,
            target_start=UAS.RIGHT_EE_Z,
            target_end=UAS.RIGHT_EE_Z + 1,
        ),
        ActionMapping(
            source_key="action.aligned_right_ee_pose_qw",
            source_start=0, source_end=1,
            target_start=UAS.RIGHT_EE_QW,
            target_end=UAS.RIGHT_EE_QW + 1,
        ),
        ActionMapping(
            source_key="action.aligned_right_ee_pose_qx",
            source_start=0, source_end=1,
            target_start=UAS.RIGHT_EE_QX,
            target_end=UAS.RIGHT_EE_QX + 1,
        ),
        ActionMapping(
            source_key="action.aligned_right_ee_pose_qy",
            source_start=0, source_end=1,
            target_start=UAS.RIGHT_EE_QY,
            target_end=UAS.RIGHT_EE_QY + 1,
        ),
        ActionMapping(
            source_key="action.aligned_right_ee_pose_qz",
            source_start=0, source_end=1,
            target_start=UAS.RIGHT_EE_QZ,
            target_end=UAS.RIGHT_EE_QZ + 1,
        ),

        # Right gripper
        ActionMapping(
            source_key="action.right_gripper",
            source_start=0, source_end=1,
            target_start=UAS.RIGHT_GRIPPER,
            target_end=UAS.RIGHT_GRIPPER + 1,
        ),

        # Left aligned EE pose - individual dimensions (component-wise)
        ActionMapping(
            source_key="action.aligned_left_ee_pose_x",
            source_start=0, source_end=1,
            target_start=UAS.LEFT_EE_X,
            target_end=UAS.LEFT_EE_X + 1,
        ),
        ActionMapping(
            source_key="action.aligned_left_ee_pose_y",
            source_start=0, source_end=1,
            target_start=UAS.LEFT_EE_Y,
            target_end=UAS.LEFT_EE_Y + 1,
        ),
        ActionMapping(
            source_key="action.aligned_left_ee_pose_z",
            source_start=0, source_end=1,
            target_start=UAS.LEFT_EE_Z,
            target_end=UAS.LEFT_EE_Z + 1,
        ),
        ActionMapping(
            source_key="action.aligned_left_ee_pose_qw",
            source_start=0, source_end=1,
            target_start=UAS.LEFT_EE_QW,
            target_end=UAS.LEFT_EE_QW + 1,
        ),
        ActionMapping(
            source_key="action.aligned_left_ee_pose_qx",
            source_start=0, source_end=1,
            target_start=UAS.LEFT_EE_QX,
            target_end=UAS.LEFT_EE_QX + 1,
        ),
        ActionMapping(
            source_key="action.aligned_left_ee_pose_qy",
            source_start=0, source_end=1,
            target_start=UAS.LEFT_EE_QY,
            target_end=UAS.LEFT_EE_QY + 1,
        ),
        ActionMapping(
            source_key="action.aligned_left_ee_pose_qz",
            source_start=0, source_end=1,
            target_start=UAS.LEFT_EE_QZ,
            target_end=UAS.LEFT_EE_QZ + 1,
        ),

        # Left gripper
        ActionMapping(
            source_key="action.left_gripper",
            source_start=0, source_end=1,
            target_start=UAS.LEFT_GRIPPER,
            target_end=UAS.LEFT_GRIPPER + 1,
        ),
    ]

    # State mappings for observation (use aligned poses for consistency)
    state_mappings = [
        # Right EE observation - individual dimensions
        StateMapping(
            source_key="observation.state.aligned_right_ee_pose",
            source_start=0, source_end=1,
            target_start=UAS.RIGHT_EE_X,
            target_end=UAS.RIGHT_EE_X + 1,
        ),
        StateMapping(
            source_key="observation.state.aligned_right_ee_pose",
            source_start=1, source_end=2,
            target_start=UAS.RIGHT_EE_Y,
            target_end=UAS.RIGHT_EE_Y + 1,
        ),
        StateMapping(
            source_key="observation.state.aligned_right_ee_pose",
            source_start=2, source_end=3,
            target_start=UAS.RIGHT_EE_Z,
            target_end=UAS.RIGHT_EE_Z + 1,
        ),
        StateMapping(
            source_key="observation.state.aligned_right_ee_pose",
            source_start=3, source_end=4,
            target_start=UAS.RIGHT_EE_QW,
            target_end=UAS.RIGHT_EE_QW + 1,
        ),
        StateMapping(
            source_key="observation.state.aligned_right_ee_pose",
            source_start=4, source_end=5,
            target_start=UAS.RIGHT_EE_QX,
            target_end=UAS.RIGHT_EE_QX + 1,
        ),
        StateMapping(
            source_key="observation.state.aligned_right_ee_pose",
            source_start=5, source_end=6,
            target_start=UAS.RIGHT_EE_QY,
            target_end=UAS.RIGHT_EE_QY + 1,
        ),
        StateMapping(
            source_key="observation.state.aligned_right_ee_pose",
            source_start=6, source_end=7,
            target_start=UAS.RIGHT_EE_QZ,
            target_end=UAS.RIGHT_EE_QZ + 1,
        ),

        # Left EE observation - individual dimensions
        StateMapping(
            source_key="observation.state.aligned_left_ee_pose",
            source_start=0, source_end=1,
            target_start=UAS.LEFT_EE_X,
            target_end=UAS.LEFT_EE_X + 1,
        ),
        StateMapping(
            source_key="observation.state.aligned_left_ee_pose",
            source_start=1, source_end=2,
            target_start=UAS.LEFT_EE_Y,
            target_end=UAS.LEFT_EE_Y + 1,
        ),
        StateMapping(
            source_key="observation.state.aligned_left_ee_pose",
            source_start=2, source_end=3,
            target_start=UAS.LEFT_EE_Z,
            target_end=UAS.LEFT_EE_Z + 1,
        ),
        StateMapping(
            source_key="observation.state.aligned_left_ee_pose",
            source_start=3, source_end=4,
            target_start=UAS.LEFT_EE_QW,
            target_end=UAS.LEFT_EE_QW + 1,
        ),
        StateMapping(
            source_key="observation.state.aligned_left_ee_pose",
            source_start=4, source_end=5,
            target_start=UAS.LEFT_EE_QX,
            target_end=UAS.LEFT_EE_QX + 1,
        ),
        StateMapping(
            source_key="observation.state.aligned_left_ee_pose",
            source_start=5, source_end=6,
            target_start=UAS.LEFT_EE_QY,
            target_end=UAS.LEFT_EE_QY + 1,
        ),
        StateMapping(
            source_key="observation.state.aligned_left_ee_pose",
            source_start=6, source_end=7,
            target_start=UAS.LEFT_EE_QZ,
            target_end=UAS.LEFT_EE_QZ + 1,
        ),

        # Chassis position - individual dimensions
        StateMapping(
            source_key="observation.state.chassis",
            source_start=0, source_end=1,
            target_start=UAS.CHASSIS_X,
            target_end=UAS.CHASSIS_X + 1,
        ),
        StateMapping(
            source_key="observation.state.chassis",
            source_start=1, source_end=2,
            target_start=UAS.CHASSIS_Y,
            target_end=UAS.CHASSIS_Y + 1,
        ),
        StateMapping(
            source_key="observation.state.chassis",
            source_start=2, source_end=3,
            target_start=UAS.CHASSIS_Z,
            target_end=UAS.CHASSIS_Z + 1,
        ),
        StateMapping(
            source_key="observation.state.chassis",
            source_start=3, source_end=4,
            target_start=UAS.CHASSIS_QW,
            target_end=UAS.CHASSIS_QW + 1,
        ),
        StateMapping(
            source_key="observation.state.chassis",
            source_start=4, source_end=5,
            target_start=UAS.CHASSIS_QX,
            target_end=UAS.CHASSIS_QX + 1,
        ),
        StateMapping(
            source_key="observation.state.chassis",
            source_start=5, source_end=6,
            target_start=UAS.CHASSIS_QY,
            target_end=UAS.CHASSIS_QY + 1,
        ),

        # Torso joints - individual dimensions
        StateMapping(
            source_key="observation.state.torso",
            source_start=0, source_end=1,
            target_start=UAS.TORSO_PITCH,
            target_end=UAS.TORSO_PITCH + 1,
        ),
        StateMapping(
            source_key="observation.state.torso",
            source_start=1, source_end=2,
            target_start=UAS.TORSO_ROLL,
            target_end=UAS.TORSO_ROLL + 1,
        ),
        StateMapping(
            source_key="observation.state.torso",
            source_start=2, source_end=3,
            target_start=UAS.TORSO_LIFT,
            target_end=UAS.TORSO_LIFT + 1,
        ),
    ]

    return RobotActionMapping(
        robot_name="galaxea_r1_lite_computed_ee",
        action_dim=16,  # 7+1 + 7+1 = 16 (ee poses + grippers)
        action_mappings=action_mappings,
        state_mappings=state_mappings,
    )


def create_agibot_a2d_mapping() -> RobotActionMapping:
    """
    Create action mapping for AgiBot A2D robot with joint-level actions and aligned EE poses.

    This mapping supports AgiBot A2D with:
    - 14 joint positions (7 per arm)
    - 2 effector positions (grippers)
    - 2 head positions (yaw, pitch)
    - 2 waist positions (yaw, pitch)
    - 2 base velocities (x, y)
    - 14 aligned EE pose components (7 per arm: xyz + quaternion)
    """
    UAS = UNIFIED_ACTION_SPACE

    action_mappings = [
        # Right arm joints - individual dimensions (AgiBot right arm -> unified right arm)
        ActionMapping(
            source_key="action.right_arm_joint1",
            source_start=0, source_end=1,
            target_start=UAS.RIGHT_ARM_JOINT1,
            target_end=UAS.RIGHT_ARM_JOINT1 + 1,
        ),
        ActionMapping(
            source_key="action.right_arm_joint2",
            source_start=0, source_end=1,
            target_start=UAS.RIGHT_ARM_JOINT2,
            target_end=UAS.RIGHT_ARM_JOINT2 + 1,
        ),
        ActionMapping(
            source_key="action.right_arm_joint3",
            source_start=0, source_end=1,
            target_start=UAS.RIGHT_ARM_JOINT3,
            target_end=UAS.RIGHT_ARM_JOINT3 + 1,
        ),
        ActionMapping(
            source_key="action.right_arm_joint4",
            source_start=0, source_end=1,
            target_start=UAS.RIGHT_ARM_JOINT4,
            target_end=UAS.RIGHT_ARM_JOINT4 + 1,
        ),
        ActionMapping(
            source_key="action.right_arm_joint5",
            source_start=0, source_end=1,
            target_start=UAS.RIGHT_ARM_JOINT5,
            target_end=UAS.RIGHT_ARM_JOINT5 + 1,
        ),
        ActionMapping(
            source_key="action.right_arm_joint6",
            source_start=0, source_end=1,
            target_start=UAS.RIGHT_ARM_JOINT6,
            target_end=UAS.RIGHT_ARM_JOINT6 + 1,
        ),
        ActionMapping(
            source_key="action.right_arm_joint7",
            source_start=0, source_end=1,
            target_start=UAS.RIGHT_ARM_JOINT7,
            target_end=UAS.RIGHT_ARM_JOINT7 + 1,
        ),

        # Right effector (gripper)
        ActionMapping(
            source_key="action.right_effector",
            source_start=0, source_end=1,
            target_start=UAS.RIGHT_GRIPPER,
            target_end=UAS.RIGHT_GRIPPER + 1,
        ),

        # Left arm joints - individual dimensions (AgiBot left arm -> unified left arm)
        ActionMapping(
            source_key="action.left_arm_joint1",
            source_start=0, source_end=1,
            target_start=UAS.LEFT_ARM_JOINT1,
            target_end=UAS.LEFT_ARM_JOINT1 + 1,
        ),
        ActionMapping(
            source_key="action.left_arm_joint2",
            source_start=0, source_end=1,
            target_start=UAS.LEFT_ARM_JOINT2,
            target_end=UAS.LEFT_ARM_JOINT2 + 1,
        ),
        ActionMapping(
            source_key="action.left_arm_joint3",
            source_start=0, source_end=1,
            target_start=UAS.LEFT_ARM_JOINT3,
            target_end=UAS.LEFT_ARM_JOINT3 + 1,
        ),
        ActionMapping(
            source_key="action.left_arm_joint4",
            source_start=0, source_end=1,
            target_start=UAS.LEFT_ARM_JOINT4,
            target_end=UAS.LEFT_ARM_JOINT4 + 1,
        ),
        ActionMapping(
            source_key="action.left_arm_joint5",
            source_start=0, source_end=1,
            target_start=UAS.LEFT_ARM_JOINT5,
            target_end=UAS.LEFT_ARM_JOINT5 + 1,
        ),
        ActionMapping(
            source_key="action.left_arm_joint6",
            source_start=0, source_end=1,
            target_start=UAS.LEFT_ARM_JOINT6,
            target_end=UAS.LEFT_ARM_JOINT6 + 1,
        ),
        ActionMapping(
            source_key="action.left_arm_joint7",
            source_start=0, source_end=1,
            target_start=UAS.LEFT_ARM_JOINT7,
            target_end=UAS.LEFT_ARM_JOINT7 + 1,
        ),

        # Left effector (gripper)
        ActionMapping(
            source_key="action.left_effector",
            source_start=0, source_end=1,
            target_start=UAS.LEFT_GRIPPER,
            target_end=UAS.LEFT_GRIPPER + 1,
        ),

        # Head control
        ActionMapping(
            source_key="action.head_yaw",
            source_start=0, source_end=1,
            target_start=UAS.HEAD_YAW,
            target_end=UAS.HEAD_YAW + 1,
        ),
        ActionMapping(
            source_key="action.head_pitch",
            source_start=0, source_end=1,
            target_start=UAS.HEAD_PITCH,
            target_end=UAS.HEAD_PITCH + 1,
        ),

        # Waist control (mapped to torso joints)
        ActionMapping(
            source_key="action.waist_yaw",
            source_start=0, source_end=1,
            target_start=UAS.TORSO_ROLL,
            target_end=UAS.TORSO_ROLL + 1,
        ),
        ActionMapping(
            source_key="action.waist_pitch",
            source_start=0, source_end=1,
            target_start=UAS.TORSO_PITCH,
            target_end=UAS.TORSO_PITCH + 1,
        ),

        # Base velocity (mapped to chassis)
        ActionMapping(
            source_key="action.velocity_x",
            source_start=0, source_end=1,
            target_start=UAS.CHASSIS_X,
            target_end=UAS.CHASSIS_X + 1,
        ),
        ActionMapping(
            source_key="action.velocity_y",
            source_start=0, source_end=1,
            target_start=UAS.CHASSIS_Y,
            target_end=UAS.CHASSIS_Y + 1,
        ),

        # Aligned left EE pose (mapped to left EE positions)
        ActionMapping(
            source_key="action.aligned_left_ee_x",
            source_start=0, source_end=1,
            target_start=UAS.LEFT_EE_X,
            target_end=UAS.LEFT_EE_X + 1,
        ),
        ActionMapping(
            source_key="action.aligned_left_ee_y",
            source_start=0, source_end=1,
            target_start=UAS.LEFT_EE_Y,
            target_end=UAS.LEFT_EE_Y + 1,
        ),
        ActionMapping(
            source_key="action.aligned_left_ee_z",
            source_start=0, source_end=1,
            target_start=UAS.LEFT_EE_Z,
            target_end=UAS.LEFT_EE_Z + 1,
        ),
        ActionMapping(
            source_key="action.aligned_left_ee_qw",
            source_start=0, source_end=1,
            target_start=UAS.LEFT_EE_QW,
            target_end=UAS.LEFT_EE_QW + 1,
        ),
        ActionMapping(
            source_key="action.aligned_left_ee_qx",
            source_start=0, source_end=1,
            target_start=UAS.LEFT_EE_QX,
            target_end=UAS.LEFT_EE_QX + 1,
        ),
        ActionMapping(
            source_key="action.aligned_left_ee_qy",
            source_start=0, source_end=1,
            target_start=UAS.LEFT_EE_QY,
            target_end=UAS.LEFT_EE_QY + 1,
        ),
        ActionMapping(
            source_key="action.aligned_left_ee_qz",
            source_start=0, source_end=1,
            target_start=UAS.LEFT_EE_QZ,
            target_end=UAS.LEFT_EE_QZ + 1,
        ),

        # Aligned right EE pose (mapped to right EE positions)
        ActionMapping(
            source_key="action.aligned_right_ee_x",
            source_start=0, source_end=1,
            target_start=UAS.RIGHT_EE_X,
            target_end=UAS.RIGHT_EE_X + 1,
        ),
        ActionMapping(
            source_key="action.aligned_right_ee_y",
            source_start=0, source_end=1,
            target_start=UAS.RIGHT_EE_Y,
            target_end=UAS.RIGHT_EE_Y + 1,
        ),
        ActionMapping(
            source_key="action.aligned_right_ee_z",
            source_start=0, source_end=1,
            target_start=UAS.RIGHT_EE_Z,
            target_end=UAS.RIGHT_EE_Z + 1,
        ),
        ActionMapping(
            source_key="action.aligned_right_ee_qw",
            source_start=0, source_end=1,
            target_start=UAS.RIGHT_EE_QW,
            target_end=UAS.RIGHT_EE_QW + 1,
        ),
        ActionMapping(
            source_key="action.aligned_right_ee_qx",
            source_start=0, source_end=1,
            target_start=UAS.RIGHT_EE_QX,
            target_end=UAS.RIGHT_EE_QX + 1,
        ),
        ActionMapping(
            source_key="action.aligned_right_ee_qy",
            source_start=0, source_end=1,
            target_start=UAS.RIGHT_EE_QY,
            target_end=UAS.RIGHT_EE_QY + 1,
        ),
        ActionMapping(
            source_key="action.aligned_right_ee_qz",
            source_start=0, source_end=1,
            target_start=UAS.RIGHT_EE_QZ,
            target_end=UAS.RIGHT_EE_QZ + 1,
        ),
    ]

    # State mappings for AgiBot (optional, for completeness)
    state_mappings = [
        # Robot base position/orientation
        StateMapping(
            source_key="observation.state.robot_position",
            source_start=0, source_end=3,
            target_start=UAS.CHASSIS_X,
            target_end=UAS.CHASSIS_Z + 1,
        ),
        StateMapping(
            source_key="observation.state.robot_orientation",
            source_start=0, source_end=4,
            target_start=UAS.CHASSIS_QW,
            target_end=UAS.CHASSIS_QZ + 1,
        ),
    ]

    return RobotActionMapping(
        robot_name="agibot_a2d",
        action_dim=36,  # 14 joints + 2 effectors + 2 head + 2 waist + 2 velocity + 14 aligned ee poses
        action_mappings=action_mappings,
        state_mappings=state_mappings,
    )


def create_libero_franka_mapping() -> RobotActionMapping:
    """
    Create action mapping for LIBERO Franka robot (single arm).
    
    LIBERO has:
    - End-effector delta position: xyz (3)
    - End-effector delta rotation: roll, pitch, yaw (3)  
    - Gripper: 1
    Total: 7
    
    Maps to right arm in unified space.
    """
    UAS = UNIFIED_ACTION_SPACE
    
    action_mappings = [
        # Right EE position delta [7-10) <- action [0-3) (x, y, z)
        ActionMapping(
            source_key="action",
            source_start=0, source_end=3,
            target_start=UAS.RIGHT_EE_POS_START,
            target_end=UAS.RIGHT_EE_POS_END,
        ),
        # Right EE rotation [10-13) <- action [3-6) (roll, pitch, yaw) 
        # Note: This needs conversion to quaternion if needed
        ActionMapping(
            source_key="action",
            source_start=3, source_end=6,
            target_start=UAS.RIGHT_EE_QUAT_START,
            target_end=UAS.RIGHT_EE_QUAT_START + 3,  # Only 3 for euler
            transform="euler_to_partial",
        ),
        # Right gripper [14-15) <- action [6-7)
        ActionMapping(
            source_key="action",
            source_start=6, source_end=7,
            target_start=UAS.RIGHT_GRIPPER,
            target_end=UAS.RIGHT_GRIPPER + 1,
        ),
    ]
    
    return RobotActionMapping(
        robot_name="libero_franka",
        action_dim=7,
        action_mappings=action_mappings,
    )


# Registry of robot mappings
ROBOT_ACTION_MAPPINGS: Dict[str, RobotActionMapping] = {
    "galaxea_r1_lite_unified": create_galaxea_r1_lite_mapping(),
    "galaxea_r1_lite_aligned_ee": create_galaxea_aligned_ee_mapping(),
    "agibot_a2d": create_agibot_a2d_mapping(),
    "libero_franka_unified": create_libero_franka_mapping(),
}


def get_robot_mapping(robot_type: str) -> Optional[RobotActionMapping]:
    """Get the action mapping for a specific robot type."""
    return ROBOT_ACTION_MAPPINGS.get(robot_type)


def map_action_to_unified(
    action_data: Dict[str, np.ndarray],
    mapping: RobotActionMapping,
    include_ee_from_state: bool = False,
    state_data: Optional[Dict[str, np.ndarray]] = None,
) -> np.ndarray:
    """
    Map robot-specific action data to the unified action space.
    
    Args:
        action_data: Dictionary of action arrays keyed by original field names
        mapping: The RobotActionMapping configuration
        include_ee_from_state: Whether to include ee_pose from state observations
        state_data: Dictionary of state arrays (needed if include_ee_from_state=True)
    
    Returns:
        np.ndarray: Array of shape (T, 80) where T is the time dimension
    """
    # Determine time dimension from first action
    first_key = list(action_data.keys())[0]
    T = action_data[first_key].shape[0] if len(action_data[first_key].shape) > 1 else 1
    
    # Initialize unified action array with zeros
    unified_action = np.zeros((T, mapping.unified_dim), dtype=np.float32)
    
    # Apply action mappings
    for am in mapping.action_mappings:
        if am.source_key in action_data:
            source = action_data[am.source_key]
            if len(source.shape) == 1:
                source = source.reshape(1, -1)
            
            source_slice = source[:, am.source_start:am.source_end]
            target_len = am.target_end - am.target_start
            source_len = am.source_end - am.source_start
            
            # Handle dimension mismatch
            if source_len <= target_len:
                unified_action[:, am.target_start:am.target_start + source_len] = source_slice
            else:
                unified_action[:, am.target_start:am.target_end] = source_slice[:, :target_len]
    
    # Optionally include ee_pose from state
    if include_ee_from_state and state_data is not None:
        for sm in mapping.state_mappings:
            if sm.source_key in state_data:
                source = state_data[sm.source_key]
                if len(source.shape) == 1:
                    source = source.reshape(1, -1)
                
                source_slice = source[:, sm.source_start:sm.source_end]
                unified_action[:, sm.target_start:sm.target_end] = source_slice
    
    return unified_action


def create_unified_action_mask(mapping: RobotActionMapping) -> np.ndarray:
    """
    Create a boolean mask indicating which dimensions are valid for this robot.
    
    Returns:
        np.ndarray: Boolean array of shape (80,)
    """
    return np.array(mapping.action_mask, dtype=bool)


# ============================================================================
# Unified State Space (similar structure for observations)
# ============================================================================

@dataclass
class UnifiedStateSpaceConfig:
    """
    统一的State Space定义 - 与Action Space对应
    可以用于observation state的统一表示
    结构与UnifiedActionSpaceConfig相同
    """
    TOTAL_DIM: int = 80
    
    # Right Arm
    RIGHT_ARM_JOINT_START: int = 0
    RIGHT_ARM_JOINT_END: int = 7
    
    RIGHT_EE_POS_START: int = 7
    RIGHT_EE_POS_END: int = 10
    
    RIGHT_EE_QUAT_START: int = 10
    RIGHT_EE_QUAT_END: int = 14
    
    # Right Hand
    RIGHT_GRIPPER_START: int = 14
    RIGHT_GRIPPER_END: int = 15
    RIGHT_FINGER_START: int = 15
    RIGHT_FINGER_END: int = 27
    
    # Left Arm
    LEFT_ARM_JOINT_START: int = 27
    LEFT_ARM_JOINT_END: int = 34
    
    LEFT_EE_POS_START: int = 34
    LEFT_EE_POS_END: int = 37
    
    LEFT_EE_QUAT_START: int = 37
    LEFT_EE_QUAT_END: int = 41
    
    # Left Hand
    LEFT_GRIPPER_START: int = 41
    LEFT_GRIPPER_END: int = 42
    LEFT_FINGER_START: int = 42
    LEFT_FINGER_END: int = 54
    
    # Mobile Base / Chassis
    CHASSIS_POS_START: int = 54
    CHASSIS_POS_END: int = 57
    CHASSIS_QUAT_START: int = 57
    CHASSIS_QUAT_END: int = 61
    
    # Head
    HEAD_JOINT_START: int = 61
    HEAD_JOINT_END: int = 63
    
    # Torso / Waist
    TORSO_JOINT_START: int = 63
    TORSO_JOINT_END: int = 66
    
    # Reserved
    RESERVED_START: int = 66
    RESERVED_END: int = 80


UNIFIED_STATE_SPACE = UnifiedStateSpaceConfig()

