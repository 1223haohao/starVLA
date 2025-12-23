# SPDX-FileCopyrightText: Copyright (c) 2025
# SPDX-License-Identifier: Apache-2.0
"""
Unified Action Space Transform

This module provides transforms to map robot-specific action/state data
to a unified 80-dimensional action space.
"""

from typing import Any, Dict, List, Optional
import numpy as np
import torch

from pydantic import Field

from starVLA.dataloader.gr00t_lerobot.transform.base import ModalityTransform
from starVLA.dataloader.gr00t_lerobot.unified_action_space import (
    UNIFIED_ACTION_SPACE,
    UNIFIED_STATE_SPACE,
    RobotActionMapping,
    ActionMapping,
    StateMapping,
)


class UnifiedActionTransform(ModalityTransform):
    """
    Transform that maps robot-specific action data to the unified 80-dim action space.

    This transform:
    1. Reads the original action keys
    2. Maps them to the appropriate positions in the unified action space
    3. Optionally includes ee_pose from state observations
    4. Outputs a single unified action array
    """

    apply_to: list[str] = Field(
        default_factory=list, description="Not used in this transform, kept for compatibility."
    )
    robot_mapping: RobotActionMapping = Field(..., description="Robot action mapping configuration")
    action_keys: List[str] = Field(..., description="List of original action keys to read")
    state_keys: Optional[List[str]] = Field(default=None, description="List of state keys for ee_pose")
    output_key: str = Field(default="action.unified", description="Key to store unified action")
    include_ee_from_state: bool = Field(default=False, description="Include ee_pose from state")
    unified_dim: int = Field(default=80, description="Dimension of unified action space")

    def model_post_init(self, __context):
        """
        Post-initialization hook to build mappings after Pydantic validation.
        """
        # Build key to mapping lookup
        self._action_key_mappings: Dict[str, List[ActionMapping]] = {}
        for mapping in self.robot_mapping.action_mappings:
            key = mapping.source_key
            if key not in self._action_key_mappings:
                self._action_key_mappings[key] = []
            self._action_key_mappings[key].append(mapping)

        self._state_key_mappings: Dict[str, List[StateMapping]] = {}
        for mapping in self.robot_mapping.state_mappings:
            key = mapping.source_key
            if key not in self._state_key_mappings:
                self._state_key_mappings[key] = []
            self._state_key_mappings[key].append(mapping)

    def apply(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Apply the transform to map actions to unified space.
        
        Args:
            data: Dictionary containing action and state data
            
        Returns:
            Dictionary with additional unified action key
        """
        # Get time dimension from first available action
        T = None
        for key in self.action_keys:
            if key in data:
                action_data = data[key]
                if isinstance(action_data, torch.Tensor):
                    T = action_data.shape[0] if len(action_data.shape) > 1 else 1
                    break
        
        if T is None:
            # Fallback: try to infer from any available data
            for key, value in data.items():
                if isinstance(value, torch.Tensor) and len(value.shape) >= 1:
                    T = value.shape[0]
                    break
        
        if T is None:
            T = 1
        
        # Initialize unified action array with zeros
        unified_action = np.zeros((T, self.unified_dim), dtype=np.float32)
        
        # Map action data
        for key in self.action_keys:
            if key not in data:
                continue
                
            action_data = data[key]
            if isinstance(action_data, torch.Tensor):
                action_data = action_data.numpy()
            elif not isinstance(action_data, np.ndarray):
                action_data = np.array(action_data)
            
            # Ensure 2D
            if len(action_data.shape) == 1:
                action_data = action_data.reshape(T, -1)
            
            # Find the modality key (remove "action." prefix if present)
            lookup_key = key
            if not key.startswith("action."):
                lookup_key = f"action.{key.split('.')[-1]}"
            
            # Also try the original key format
            mappings = self._action_key_mappings.get(lookup_key, [])
            if not mappings:
                # Try with original_key matching
                for orig_key, mapping_list in self._action_key_mappings.items():
                    if key.endswith(orig_key.split('.')[-1]):
                        mappings = mapping_list
                        break
            
            for mapping in mappings:
                src_start = mapping.source_start
                src_end = mapping.source_end
                tgt_start = mapping.target_start
                tgt_end = mapping.target_end
                
                src_len = src_end - src_start
                tgt_len = tgt_end - tgt_start
                
                # Handle dimension differences
                actual_src_end = min(src_end, action_data.shape[1])
                actual_len = min(actual_src_end - src_start, tgt_len)
                
                if actual_len > 0:
                    unified_action[:, tgt_start:tgt_start + actual_len] = \
                        action_data[:, src_start:src_start + actual_len]
        
        # Optionally include ee_pose from state
        if self.include_ee_from_state:
            for key in self.state_keys:
                if key not in data:
                    continue
                
                state_data = data[key]
                if isinstance(state_data, torch.Tensor):
                    state_data = state_data.numpy()
                elif not isinstance(state_data, np.ndarray):
                    state_data = np.array(state_data)
                
                # Ensure 2D
                if len(state_data.shape) == 1:
                    state_data = state_data.reshape(T, -1)
                
                # Find mappings for this state key
                lookup_key = key
                if not key.startswith("observation.state."):
                    # Try common patterns
                    if "ee_pose" in key:
                        if "left" in key:
                            lookup_key = "observation.state.left_ee_pose"
                        elif "right" in key:
                            lookup_key = "observation.state.right_ee_pose"
                
                mappings = self._state_key_mappings.get(lookup_key, [])
                if not mappings:
                    # Try matching by suffix
                    for orig_key, mapping_list in self._state_key_mappings.items():
                        if key.endswith(orig_key.split('.')[-1]):
                            mappings = mapping_list
                            break
                
                for mapping in mappings:
                    src_start = mapping.source_start
                    src_end = mapping.source_end
                    tgt_start = mapping.target_start
                    tgt_end = mapping.target_end
                    
                    actual_src_end = min(src_end, state_data.shape[1])
                    actual_len = min(actual_src_end - src_start, tgt_end - tgt_start)
                    
                    if actual_len > 0:
                        # Only fill first timestep's state into action ee fields
                        # (state is observation, action is target)
                        unified_action[:, tgt_start:tgt_start + actual_len] = \
                            state_data[:, src_start:src_start + actual_len]
        
        # Add unified action to data
        data[self.output_key] = unified_action
        
        # Also add the action mask
        data[f"{self.output_key}_mask"] = np.array(self.robot_mapping.action_mask, dtype=bool)
        
        return data


class UnifiedStateTransform(ModalityTransform):
    """
    Transform that maps robot-specific state data to the unified 80-dim state space.

    Similar to UnifiedActionTransform but for observation states.
    """

    apply_to: list[str] = Field(
        default_factory=list, description="Not used in this transform, kept for compatibility."
    )
    robot_mapping: RobotActionMapping = Field(..., description="Robot action mapping configuration")
    state_keys: List[str] = Field(..., description="List of state keys to read")
    output_key: str = Field(default="state.unified", description="Key to store unified state")
    unified_dim: int = Field(default=80, description="Dimension of unified state space")

    def model_post_init(self, __context):
        """
        Post-initialization hook to build mappings after Pydantic validation.
        """
        # Build state key to position mapping based on key patterns
        self._state_position_map = self._build_state_position_map()
    
    def _build_state_position_map(self) -> Dict[str, tuple]:
        """Build mapping from state key patterns to unified space positions."""
        USS = UNIFIED_STATE_SPACE

        return {
            "right_arm": (USS.RIGHT_ARM_JOINT_START, USS.RIGHT_ARM_JOINT_START + 6, 0, 6),
            "left_arm": (USS.LEFT_ARM_JOINT_START, USS.LEFT_ARM_JOINT_START + 6, 0, 6),
            "right_gripper": (USS.RIGHT_GRIPPER_START, USS.RIGHT_GRIPPER_END, 0, 1),
            "left_gripper": (USS.LEFT_GRIPPER_START, USS.LEFT_GRIPPER_END, 0, 1),
            "right_ee_pose": (USS.RIGHT_EE_POS_START, USS.RIGHT_EE_QUAT_END, 0, 7),  # pos + quat
            "left_ee_pose": (USS.LEFT_EE_POS_START, USS.LEFT_EE_QUAT_END, 0, 7),  # pos + quat
        }

    def apply(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Apply the transform to map states to unified space.
        """
        # Get time dimension
        T = 1
        for key in self.state_keys:
            if key in data:
                state_data = data[key]
                if isinstance(state_data, np.ndarray):
                    T = state_data.shape[0] if len(state_data.shape) > 1 else 1
                    break
        
        # Initialize unified state array
        unified_state = np.zeros((T, self.unified_dim), dtype=np.float32)
        
        # Map state data
        for key in self.state_keys:
            if key not in data:
                continue
            
            state_data = data[key]
            if not isinstance(state_data, np.ndarray):
                state_data = np.array(state_data)
            
            if len(state_data.shape) == 1:
                state_data = state_data.reshape(T, -1)
            
            # Find position mapping based on key pattern
            for pattern, (tgt_start, tgt_end, src_start, src_end) in self._state_position_map.items():
                if pattern in key:
                    actual_src_end = min(src_end, state_data.shape[1])
                    actual_len = min(actual_src_end - src_start, tgt_end - tgt_start)
                    
                    if actual_len > 0:
                        unified_state[:, tgt_start:tgt_start + actual_len] = \
                            state_data[:, src_start:src_start + actual_len]
                    break
        
        data[self.output_key] = unified_state
        return data


class UnifiedActionMaskTransform(ModalityTransform):
    """
    Transform that adds an action mask indicating which dimensions are valid.

    Useful for models that need to know which action dimensions to predict/use.
    """

    apply_to: list[str] = Field(
        default_factory=list, description="Not used in this transform, kept for compatibility."
    )
    robot_mapping: RobotActionMapping = Field(..., description="Robot action mapping configuration")
    output_key: str = Field(default="action.mask", description="Key to store action mask")

    def model_post_init(self, __context):
        """
        Post-initialization hook.
        """
        pass

    def apply(self, data: Dict[str, Any]) -> Dict[str, Any]:
        data[self.output_key] = np.array(self.robot_mapping.action_mask, dtype=bool)
        return data

