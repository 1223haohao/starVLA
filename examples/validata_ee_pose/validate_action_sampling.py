#!/usr/bin/env python3
"""
Action Sampling Validation Script for StarVLA

This script validates the action sampling quality of trained StarVLA models by:
1. Loading a trained model checkpoint
2. Sampling actions from real Galaxea data
3. Extracting left/right arm XYZ coordinates from the 80-dim action space
4. Projecting XYZ coordinates to image planes using camera intrinsics
5. Visualizing arm movement trajectories to assess model quality

Usage:
    python validate_action_sampling.py --checkpoint /path/to/checkpoint.pt --data_path /path/to/galaxea/data --episode_idx 0
"""

import os
import sys
import json
import argparse
import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from PIL import Image
import imageio

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from starVLA.model.framework.base_framework import baseframework
from starVLA.dataloader.lerobot_datasets import make_LeRobotSingleDataset
from starVLA.dataloader.gr00t_lerobot.unified_action_space import UNIFIED_ACTION_SPACE
from starVLA.dataloader.gr00t_lerobot.unified_action_space import create_galaxea_aligned_ee_mapping
from starVLA.dataloader.gr00t_lerobot.transform.unified_action import UnifiedActionTransform
from starVLA.dataloader.gr00t_lerobot.video import get_frames_by_indices
from starVLA.model.tools import read_mode_config


class ActionValidator:
    """Validates action sampling quality by projecting XYZ coordinates to images."""

    def __init__(self, checkpoint_path: str, data_path: str, device: str = "cuda"):
        """
        Initialize the action validator.

        Args:
            checkpoint_path: Path to trained model checkpoint
            data_path: Path to dataset directory (for loading stats)
            device: Device to run inference on
        """
        self.device = device
        self.checkpoint_path = Path(checkpoint_path)
        self.data_path = Path(data_path)

        # Load model
        print("Loading model...")
        self.model = self._load_model(checkpoint_path)
        self.model.eval()

        # Load action normalization statistics
        self.action_norm_stats = self._load_action_norm_stats(checkpoint_path, data_path)

        # Initialize unified action mapping
        self.robot_mapping = create_galaxea_aligned_ee_mapping()

        # Camera intrinsics for Galaxea R1 Lite (updated with real values)
        self.camera_intrinsics = {
            'head_rgb': {
                'fx': 475.58699086682594,
                'fy': 475.5469187066706,
                'cx': 642.8193171824105,  # ppx
                'cy': 401.71104372187926,  # ppy
            },
            'left_wrist_rgb': {
                'fx': 475.58699086682594,
                'fy': 475.5469187066706,
                'cx': 642.8193171824105,
                'cy': 401.71104372187926,
            },
            'right_wrist_rgb': {
                'fx': 475.58699086682594,
                'fy': 475.5469187066706,
                'cx': 642.8193171824105,
                'cy': 401.71104372187926,
            }
        }

        # Current task description for visualization
        self.current_task = "Unknown Task"

    def _convert_dataset_stats_to_action_stats(self, dataset_stats):
        """Convert dataset statistics to action normalization format for unified action space.
        
        Unified action space indices (80-dim):
        - 0-6: Right arm joints (7)
        - 7-9: Right EE position XYZ (3)
        - 10-13: Right EE quaternion XYZW (4)
        - 14: Right gripper (1)
        - 15-26: Right finger joints (12, unused)
        - 27-33: Left arm joints (7)
        - 34-36: Left EE position XYZ (3)
        - 37-40: Left EE quaternion XYZW (4)
        - 41: Left gripper (1)
        - 42-53: Left finger joints (12, unused)
        - 54+: Chassis, head, torso, reserved
        """

        # Initialize with zeros
        action_stats = {
            "min": np.zeros(80),
            "max": np.zeros(80),
            "mask": np.zeros(80, dtype=bool)
        }

        # Mapping from dataset action keys to unified action space indices
        # aligned_ee_pose format: [x, y, z, qx, qy, qz, qw] (7 dims)
        action_mapping = {
            "action.aligned_right_ee_pose": (7, 14),   # RIGHT_EE_X(7), Y(8), Z(9), QX(10), QY(11), QZ(12), QW(13)
            "action.aligned_left_ee_pose": (34, 41),   # LEFT_EE_X(34), Y(35), Z(36), QX(37), QY(38), QZ(39), QW(40)
            "action.right_gripper": (14, 15),          # RIGHT_GRIPPER(14)
            "action.left_gripper": (41, 42),           # LEFT_GRIPPER(41)
            "action.right_arm": (0, 7),                # RIGHT_ARM joints (0-6)
            "action.left_arm": (27, 34),               # LEFT_ARM joints (27-33)
        }

        print("\n=== Loading Action Statistics from Dataset ===")
        
        # Extract statistics from dataset and map to unified space
        for dataset_key, (start_idx, end_idx) in action_mapping.items():
            if dataset_key in dataset_stats:
                stats = dataset_stats[dataset_key]
                if "q01" in stats and "q99" in stats:
                    # Use quantile-based normalization as specified in config
                    q01_vals = np.array(stats["q01"])
                    q99_vals = np.array(stats["q99"])

                    # Ensure we have the right number of dimensions
                    expected_dims = end_idx - start_idx
                    if len(q01_vals) >= expected_dims:
                        # Map to unified space
                        action_stats["min"][start_idx:end_idx] = q01_vals[:expected_dims]
                        action_stats["max"][start_idx:end_idx] = q99_vals[:expected_dims]
                        action_stats["mask"][start_idx:end_idx] = True
                        print(f"✓ Loaded stats for {dataset_key}:")
                        print(f"    indices {start_idx}-{end_idx-1}")
                        print(f"    q01 (min): {q01_vals[:expected_dims]}")
                        print(f"    q99 (max): {q99_vals[:expected_dims]}")
                    else:
                        print(f"⚠️  Insufficient dimensions for {dataset_key}: got {len(q01_vals)}, expected {expected_dims}")
                else:
                    print(f"⚠️  Missing q01/q99 stats for {dataset_key}")
            else:
                print(f"⚠️  Dataset key {dataset_key} not found in stats")

        # Check how many dimensions we successfully loaded
        loaded_dims = np.sum(action_stats["mask"])
        print(f"\nLoaded statistics for {loaded_dims}/80 action dimensions")

        # For missing dimensions, use conservative defaults
        if loaded_dims < 80:
            print("Using default stats for missing dimensions")
            default_stats = self._get_default_action_stats()

            missing_mask = ~action_stats["mask"]
            action_stats["min"][missing_mask] = default_stats["min"][missing_mask]
            action_stats["max"][missing_mask] = default_stats["max"][missing_mask]
            action_stats["mask"][missing_mask] = default_stats["mask"][missing_mask]
            
        # Debug: print the EE position stats that will be used
        print(f"\n=== EE Position Stats for Unnormalization ===")
        print(f"RIGHT EE XYZ (indices 7-9): min={action_stats['min'][7:10]}, max={action_stats['max'][7:10]}")
        print(f"LEFT EE XYZ (indices 34-36): min={action_stats['min'][34:37]}, max={action_stats['max'][34:37]}")

        return action_stats

    def _load_model(self, checkpoint_path: str):
        """Load trained model from checkpoint."""
        model = baseframework.from_pretrained(checkpoint_path)
        model = model.to(self.device)
        return model

    def _load_action_norm_stats(self, checkpoint_path: str, data_path: str):
        """Load action normalization statistics from dataset meta file or checkpoint."""
        # First try to load from dataset meta/stats_gr00t.json
        stats_file = Path(data_path) / "meta/stats_gr00t.json"
        if stats_file.exists():
            print(f"Loading action stats from dataset: {stats_file}")
            try:
                with open(stats_file, 'r') as f:
                    dataset_stats = json.load(f)

                # Convert dataset stats to the format expected by the model
                return self._convert_dataset_stats_to_action_stats(dataset_stats)
            except Exception as e:
                print(f"Failed to load dataset stats: {e}, falling back to checkpoint stats")

        # Fallback to checkpoint stats
        model_config, norm_stats = read_mode_config(checkpoint_path)

        # Debug: print norm_stats keys
        print(f"Debug: norm_stats keys: {list(norm_stats.keys()) if norm_stats else 'None'}")
        print(f"Debug: norm_stats type: {type(norm_stats)}")

        # If norm_stats is empty, use default statistics for unified action space
        if not norm_stats:
            print("Warning: norm_stats is empty, using default statistics for unified action space")
            return self._get_default_action_stats()

        unnorm_key = self._get_unnorm_key(norm_stats)
        print(f"Debug: selected unnorm_key: {unnorm_key}")

        if unnorm_key not in norm_stats:
            raise KeyError(f"unnorm_key '{unnorm_key}' not found in norm_stats keys: {list(norm_stats.keys())}")

        return norm_stats[unnorm_key]["action"]

    def _get_unnorm_key(self, norm_stats):
        """Get the unnormalization key from norm stats."""
        print(f"Debug: _get_unnorm_key called with norm_stats keys: {list(norm_stats.keys()) if norm_stats else 'None'}")

        if len(norm_stats) == 1:
            key = next(iter(norm_stats.keys()))
            print(f"Debug: single key found: {key}")
            return key

        # Try common keys for Galaxea
        preferred_keys = ["galaxea_r1_lite_unified", "galaxea_all", "unified_galaxea_agibot"]
        for key in preferred_keys:
            if key in norm_stats:
                print(f"Debug: preferred key found: {key}")
                return key

        # Default to first key
        if norm_stats:
            key = next(iter(norm_stats.keys()))
            print(f"Debug: defaulting to first key: {key}")
            return key
        else:
            raise ValueError("norm_stats is empty or None")

    def _get_default_action_stats(self):
        """Get default action normalization statistics for unified action space."""
        # Based on typical Galaxea R1 Lite action ranges
        # These are approximate values that should work for basic validation
        return {
            "min": np.array([
                -3.14, -3.14, -3.14, -3.14, -3.14, -3.14, -3.14,  # Right arm joints
                -0.5, -0.5, -0.5,                                  # Right EE position
                -1.0, -1.0, -1.0, -1.0,                           # Right EE quaternion
                0.0,                                               # Right gripper
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,  # Right finger joints (unused)
                -3.14, -3.14, -3.14, -3.14, -3.14, -3.14, -3.14,  # Left arm joints
                -0.5, -0.5, -0.5,                                  # Left EE position
                -1.0, -1.0, -1.0, -1.0,                           # Left EE quaternion
                0.0,                                               # Left gripper
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,  # Left finger joints (unused)
                -1.0, -1.0, -1.0,                                  # Chassis position
                -1.0, -1.0, -1.0, -1.0,                           # Chassis quaternion
                -3.14, -3.14,                                      # Head joints
                -3.14, -3.14, -1.0,                                # Torso joints
                -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0  # Reserved
            ], dtype=np.float32),
            "max": np.array([
                3.14, 3.14, 3.14, 3.14, 3.14, 3.14, 3.14,     # Right arm joints
                0.5, 0.5, 0.5,                                    # Right EE position
                1.0, 1.0, 1.0, 1.0,                              # Right EE quaternion
                1.0,                                              # Right gripper
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,  # Right finger joints (unused)
                3.14, 3.14, 3.14, 3.14, 3.14, 3.14, 3.14,       # Left arm joints
                0.5, 0.5, 0.5,                                    # Left EE position
                1.0, 1.0, 1.0, 1.0,                              # Left EE quaternion
                1.0,                                              # Left gripper
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,  # Left finger joints (unused)
                1.0, 1.0, 1.0,                                    # Chassis position
                1.0, 1.0, 1.0, 1.0,                              # Chassis quaternion
                3.14, 3.14,                                       # Head joints
                3.14, 3.14, 1.0,                                  # Torso joints
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0  # Reserved
            ], dtype=np.float32),
            "mask": np.array([
                True, True, True, True, True, True, True,          # Right arm joints
                True, True, True,                                  # Right EE position
                True, True, True, True,                            # Right EE quaternion
                True,                                              # Right gripper
                False, False, False, False, False, False, False, False, False, False, False, False,  # Right finger joints
                True, True, True, True, True, True, True,          # Left arm joints
                True, True, True,                                  # Left EE position
                True, True, True, True,                            # Left EE quaternion
                True,                                              # Left gripper
                False, False, False, False, False, False, False, False, False, False, False, False,  # Left finger joints
                True, True, True,                                  # Chassis position
                True, True, True, True,                            # Chassis quaternion
                True, True,                                        # Head joints
                True, True, True,                                  # Torso joints
                False, False, False, False, False, False, False, False, False, False, False, False, False, False  # Reserved
            ], dtype=bool)
        }

    def load_task_data(self, data_path: str, task_idx: int = 0, frame_idx: int = 0) -> Dict:
        """
        Load task data from Galaxea dataset for a specific task and frame using the training data loader.

        Args:
            data_path: Path to dataset directory
            task_idx: Task index from tasks.jsonl
            frame_idx: Frame index within the task

        Returns:
            Dictionary containing task data
        """
        print(f"Loading task {task_idx}, frame {frame_idx} from {data_path}")

        # Load task description from tasks.jsonl
        data_path = Path(data_path)
        tasks_path = data_path / "meta/tasks.jsonl"
        task_instruction = "dry clothes in a dryer"  # Default fallback

        if tasks_path.exists():
            try:
                with open(tasks_path, 'r') as f:
                    for i, line in enumerate(f):
                        if i == task_idx:
                            task_data = json.loads(line.strip())
                            task_instruction = task_data.get('task', task_instruction)
                            break
            except Exception as e:
                print(f"Failed to load task from tasks.jsonl: {e}")

        # Format language instruction using the template
        language_instruction = f"Your task is {task_instruction}. To identify the key objects for your task. Locate their bounding boxes in [x1,y1,x2,y2] format."

        # Use the same data loading approach as training
        from starVLA.dataloader.lerobot_datasets import make_LeRobotSingleDataset

        dataset_name = data_path.name
        data_root = data_path.parent

        # Create dataset using the same approach as training
        dataset = make_LeRobotSingleDataset(
            data_root_dir=data_root,
            data_name=dataset_name,
            robot_type="galaxea_r1_lite_computed_ee",
            delete_pause_frame=False,
            data_cfg={"video_backend": "torchvision_av"}  # Use torchvision_av for AV1 compatibility
        )

        # Load frame from dataset
        images = {'head_rgb': None, 'left_wrist_rgb': None, 'right_wrist_rgb': None}

        try:
            # Use frame_idx as dataset index
            if frame_idx < len(dataset):
                sample = dataset[frame_idx]

                # Extract images from the sample
                # Training uses 'image' key which contains list of PIL images
                if 'image' in sample and isinstance(sample['image'], list):
                    # Map the images to camera names (assuming order: head, left_wrist, right_wrist)
                    camera_names = ['head_rgb', 'left_wrist_rgb', 'right_wrist_rgb']
                    for i, img in enumerate(sample['image'][:3]):  # Take up to 3 images
                        if isinstance(img, Image.Image):
                            images[camera_names[i]] = np.array(img)
                            print(f"Loaded {camera_names[i]} from dataset: shape {images[camera_names[i]].shape}")
                        elif isinstance(img, np.ndarray):
                            images[camera_names[i]] = img
                            print(f"Loaded {camera_names[i]} from dataset: shape {img.shape}")
                else:
                    print("No 'image' key in dataset sample, falling back to manual loading")
            else:
                print(f"frame_idx {frame_idx} >= dataset length {len(dataset)}, falling back to manual loading")
        except Exception as e:
            print(f"Failed to load from dataset: {e}, falling back to manual video loading")

        # Fallback: manual video loading if dataset loading failed
        if all(img is None for img in images.values()):
            print("Using manual video loading fallback...")
            video_paths = {
                'head_rgb': data_path / "videos/chunk-000/observation.images.head_rgb/episode_000000.mp4",
                'left_wrist_rgb': data_path / "videos/chunk-000/observation.images.left_wrist_rgb/episode_000000.mp4",
                'right_wrist_rgb': data_path / "videos/chunk-000/observation.images.right_wrist_rgb/episode_000000.mp4"
            }

            for camera_name, video_path in video_paths.items():
                if video_path.exists():
                    try:
                        # Use decord (same as training)
                        frames = get_frames_by_indices(str(video_path), [frame_idx], video_backend="decord")
                        images[camera_name] = frames[0]
                        print(f"Loaded {camera_name} frame {frame_idx} with decord: shape {frames[0].shape}")
                    except Exception as e2:
                        print(f"Failed to load {camera_name}: {e2}")
                        images[camera_name] = None

        task_info = {
            'task_idx': task_idx,
            'task_instruction': task_instruction,
            'language_instruction': language_instruction,
            'images': images,
            'frame_idx': frame_idx,
        }

        return task_info

    def sample_actions(self, images: Dict[str, np.ndarray], language_instruction: str,
                      horizon: int = 8) -> np.ndarray:
        """
        Sample actions from the model given three synchronized images and language instruction.

        The model returns a complete action chunk with `horizon` time steps in a single forward pass.
        This represents the predicted trajectory from the current observation.

        Args:
            images: Dictionary with 'head_rgb', 'left_wrist_rgb', 'right_wrist_rgb' keys (numpy arrays)
            language_instruction: Formatted language instruction
            horizon: Expected action horizon (should match model's action_horizon config)

        Returns:
            Array of shape (horizon, 80) containing the action chunk (trajectory)
        """
        print(f"Sampling action chunk (horizon={horizon}) with language instruction...")
        print(f"Language: {language_instruction[:100]}...")

        # Prepare input images - convert to PIL Images
        input_images = []
        for camera in ['head_rgb', 'left_wrist_rgb', 'right_wrist_rgb']:
            if images[camera] is not None:
                img_array = images[camera]
                if isinstance(img_array, np.ndarray):
                    if img_array.dtype != np.uint8:
                        img_array = (img_array * 255).astype(np.uint8)
                    pil_img = Image.fromarray(img_array)
                    input_images.append(pil_img)
                else:
                    input_images.append(img_array)

        if len(input_images) != 3:
            raise ValueError(f"Expected 3 images, got {len(input_images)}")

        # Create input example - note the model expects images in a specific format
        example = {
            "image": input_images,  # List of 3 PIL images [head_rgb, left_wrist_rgb, right_wrist_rgb]
            "lang": language_instruction,
        }

        # Sample actions using the model's predict_action method
        # The model returns the COMPLETE action chunk (horizon time steps) in ONE forward pass
        try:
            response = self.model.predict_action([example])
            if 'normalized_actions' in response:
                # normalized_actions shape: [B, horizon, action_dim] = [1, 8, 80]
                normalized_actions = response['normalized_actions'][0]  # (horizon, action_dim) = (8, 80)
                print(f"Model output shape: {normalized_actions.shape}")
                print(f"Normalized action range: [{normalized_actions.min():.4f}, {normalized_actions.max():.4f}]")
                
                # Debug: show normalized values for XYZ positions
                print(f"Normalized RIGHT EE XYZ (step 0-2): {normalized_actions[:3, 7:10]}")
                print(f"Normalized LEFT EE XYZ (step 0-2): {normalized_actions[:3, 34:37]}")
                
                raw_actions = self.unnormalize_actions(normalized_actions, self.action_norm_stats)
                print(f"Unnormalized action chunk shape: {raw_actions.shape}")
                
                # Debug: Print XYZ values for all horizon steps
                print(f"\n=== Action Chunk XYZ Trajectory (horizon={horizon}) ===")
                print(f"RIGHT arm XYZ per step:")
                for i in range(raw_actions.shape[0]):
                    print(f"  Step {i}: x={raw_actions[i, 7]:.4f}, y={raw_actions[i, 8]:.4f}, z={raw_actions[i, 9]:.4f}")
                print(f"LEFT arm XYZ per step:")
                for i in range(raw_actions.shape[0]):
                    print(f"  Step {i}: x={raw_actions[i, 34]:.4f}, y={raw_actions[i, 35]:.4f}, z={raw_actions[i, 36]:.4f}")
                    
                # Check variation across horizon
                print(f"\n=== Trajectory Variation Analysis ===")
                right_xyz = raw_actions[:, 7:10]
                left_xyz = raw_actions[:, 34:37]
                print(f"RIGHT arm XYZ std across horizon: x={right_xyz[:, 0].std():.6f}, y={right_xyz[:, 1].std():.6f}, z={right_xyz[:, 2].std():.6f}")
                print(f"LEFT arm XYZ std across horizon: x={left_xyz[:, 0].std():.6f}, y={left_xyz[:, 1].std():.6f}, z={left_xyz[:, 2].std():.6f}")
                
                return raw_actions
            else:
                raise ValueError("No 'normalized_actions' in model response")
        except Exception as e:
            print(f"Error sampling actions: {e}")
            import traceback
            traceback.print_exc()
            raise

    def unnormalize_actions(self, normalized_actions: np.ndarray, action_norm_stats: Dict[str, np.ndarray]) -> np.ndarray:
        """Unnormalize actions using stored statistics."""
        mask = action_norm_stats.get("mask", np.ones_like(action_norm_stats["min"], dtype=bool))
        action_high, action_low = np.array(action_norm_stats["max"]), np.array(action_norm_stats["min"])

        normalized_actions = np.clip(normalized_actions, -1, 1)
        # Handle gripper binarization
        normalized_actions[:, 6] = np.where(normalized_actions[:, 6] < 0.5, 0, 1)

        actions = np.where(
            mask,
            0.5 * (normalized_actions + 1) * (action_high - action_low) + action_low,
            normalized_actions,
        )

        return actions

    def extract_xyz_coordinates(self, actions: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Extract XYZ coordinates from 80-dim unified action space.

        Args:
            actions: Array of shape (num_samples, 80)

        Returns:
            Dictionary with 'right_arm_xyz' and 'left_arm_xyz' keys
        """
        # Right arm XYZ: dimensions 7, 8, 9
        right_arm_xyz = actions[:, [UNIFIED_ACTION_SPACE.RIGHT_EE_X,
                                   UNIFIED_ACTION_SPACE.RIGHT_EE_Y,
                                   UNIFIED_ACTION_SPACE.RIGHT_EE_Z]]

        # Left arm XYZ: dimensions 34, 35, 36
        left_arm_xyz = actions[:, [UNIFIED_ACTION_SPACE.LEFT_EE_X,
                                  UNIFIED_ACTION_SPACE.LEFT_EE_Y,
                                  UNIFIED_ACTION_SPACE.LEFT_EE_Z]]

        return {
            'right_arm_xyz': right_arm_xyz,
            'left_arm_xyz': left_arm_xyz
        }

    def project_xyz_to_image(self, xyz_coords: np.ndarray, camera_name: str,
                           image_shape: Tuple[int, int]) -> np.ndarray:
        """
        Project 3D XYZ coordinates to 2D image coordinates using camera intrinsics.

        Args:
            xyz_coords: Array of shape (N, 3) containing XYZ coordinates
            camera_name: Name of camera ('head_rgb', 'left_wrist_rgb', 'right_wrist_rgb')
            image_shape: (height, width) of the image

        Returns:
            Array of shape (N, 2) containing projected (u, v) coordinates
        """
        intrinsics = self.camera_intrinsics[camera_name]
        fx, fy, cx, cy = intrinsics['fx'], intrinsics['fy'], intrinsics['cx'], intrinsics['cy']
        
        # Original camera resolution (1280x720 for Galaxea head camera)
        original_width, original_height = 1280, 720
        
        # Current image resolution (after resize)
        height, width = image_shape
        
        # Scale intrinsics based on resize ratio
        scale_x = width / original_width
        scale_y = height / original_height
        fx_scaled = fx * scale_x
        fy_scaled = fy * scale_y
        cx_scaled = cx * scale_x
        cy_scaled = cy * scale_y

        # Simple pinhole camera projection
        X, Y, Z = xyz_coords[:, 0], xyz_coords[:, 1], xyz_coords[:, 2]

        # Avoid division by zero
        Z = np.where(Z == 0, 1e-6, Z)

        u = fx_scaled * (X / Z) + cx_scaled
        v = fy_scaled * (Y / Z) + cy_scaled

        # Clip to image bounds
        u = np.clip(u, 0, width - 1)
        v = np.clip(v, 0, height - 1)

        return np.column_stack([u, v])

    def load_original_resolution_frame(self, data_path: Path, frame_idx: int) -> Optional[np.ndarray]:
        """
        Load original resolution frame from video for visualization.
        
        The dataset loader resizes images to 224x224, but we need original resolution
        for proper projection with camera intrinsics.
        """
        video_path = data_path / "videos/chunk-000/observation.images.head_rgb/episode_000000.mp4"
        
        if not video_path.exists():
            print(f"Video not found: {video_path}")
            return None
            
        try:
            # Use imageio to read specific frame
            reader = imageio.get_reader(str(video_path), 'ffmpeg')
            frame = reader.get_data(frame_idx)
            reader.close()
            print(f"Loaded original resolution frame: shape {frame.shape}")
            return frame
        except Exception as e:
            print(f"Failed to load original frame: {e}")
            return None

    def visualize_action_trajectories(self, images: Dict[str, np.ndarray],
                                    xyz_coords: Dict[str, np.ndarray],
                                    task_info: Dict,
                                    output_path: str = None) -> None:
        """
        Visualize arm movement trajectories by projecting XYZ coordinates to head_rgb camera view.

        Args:
            images: Dictionary with camera images (only head_rgb will be used)
            xyz_coords: Dictionary with 'right_arm_xyz' and 'left_arm_xyz'
            task_info: Task information dictionary
            output_path: Path to save visualization
        """
        # Only visualize head_rgb camera
        camera_name = 'head_rgb'

        # Try to load original resolution image for proper projection
        # The dataset loader resizes to 224x224, but camera intrinsics are for original resolution
        frame_idx = task_info.get('frame_idx', 0)
        img = self.load_original_resolution_frame(self.data_path, frame_idx)
        
        if img is None:
            # Fallback to dataset image (but projection will be off)
            print("Warning: Using resized image, projection may be incorrect")
            if camera_name not in images or images[camera_name] is None:
                print(f"No {camera_name} image available for visualization")
                return
            img = images[camera_name]
            
        if isinstance(img, torch.Tensor):
            img = img.permute(1, 2, 0).numpy()
        elif isinstance(img, Image.Image):
            img = np.array(img)
        elif isinstance(img, np.ndarray) and img.dtype != np.uint8:
            img = (img * 255).astype(np.uint8)

        # Ensure image is in RGB format for matplotlib
        if len(img.shape) == 2:
            img = np.stack([img, img, img], axis=-1)
        elif img.shape[-1] == 1:
            img = np.repeat(img, 3, axis=-1)

        fig, ax = plt.subplots(1, 1, figsize=(16, 12))
        ax.imshow(img, interpolation='nearest')  # Use nearest interpolation for sharpness
        
        print(f"Visualization image shape: {img.shape}")

        # Project and plot trajectories for both arms
        for arm_name, color in [('right_arm_xyz', 'red'), ('left_arm_xyz', 'blue')]:
            if arm_name in xyz_coords:
                coords_2d = self.project_xyz_to_image(
                    xyz_coords[arm_name], camera_name, img.shape[:2]
                )
                
                # Debug: print projected coordinates
                print(f"\n{arm_name} projected 2D coordinates:")
                for i, (u, v) in enumerate(coords_2d):
                    print(f"  Step {i}: u={u:.1f}, v={v:.1f}")

                # Plot trajectory as a connected line
                ax.plot(coords_2d[:, 0], coords_2d[:, 1],
                       color=color, linewidth=2, alpha=0.7,
                       marker='o', markersize=8, markerfacecolor=color, markeredgecolor='white',
                       label=f'{arm_name.replace("_xyz", "").replace("_", " ").title()} trajectory')

                # Add step numbers for each point
                for i, point in enumerate(coords_2d):
                    ax.annotate(f'{i+1}', xy=point, xytext=(3, 3), textcoords='offset points',
                              fontsize=8, color=color, fontweight='bold',
                              bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))

                # Highlight start and end points
                ax.scatter(coords_2d[0, 0], coords_2d[0, 1],
                         color=color, s=200, marker='^', edgecolors='white', linewidth=3, zorder=10)
                ax.scatter(coords_2d[-1, 0], coords_2d[-1, 1],
                         color=color, s=200, marker='v', edgecolors='white', linewidth=3, zorder=10)

                # Add coordinate info for start and end
                start_info = f'Start: ({coords_2d[0, 0]:.1f}, {coords_2d[0, 1]:.1f})'
                end_info = f'End: ({coords_2d[-1, 0]:.1f}, {coords_2d[-1, 1]:.1f})'

                # Add text box with coordinates
                ax.text(0.02, 0.98 if arm_name == 'right_arm_xyz' else 0.02,
                       f'{arm_name.replace("_xyz", "").replace("_", " ").title()}\n{start_info}\n{end_info}',
                       transform=ax.transAxes, fontsize=10, verticalalignment='top' if arm_name == 'right_arm_xyz' else 'bottom',
                       bbox=dict(boxstyle='round,pad=0.5', facecolor=color, alpha=0.1))

        # Title with task information
        task_instruction = task_info.get('task_instruction', 'Unknown Task')
        ax.set_title(f'Arm Movement Trajectories (8 Action Steps)\nTask {task_info.get("task_idx", "?")}: {task_instruction}',
                    fontsize=16, pad=20, fontweight='bold')

        ax.legend(loc='upper right', fontsize=12)
        ax.axis('off')

        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"High-quality visualization saved to {output_path}")
        else:
            plt.show()

    def validate_task(self, data_path: str, task_idx: int = 0, frame_idx: int = 0,
                     output_dir: str = "./action_validation_results") -> Dict:
        """
        Validate action sampling for a specific task and frame.

        Args:
            data_path: Path to dataset
            task_idx: Task index from tasks.jsonl
            frame_idx: Frame index within the task
            output_dir: Output directory for results

        Returns:
            Validation results dictionary
        """
        os.makedirs(output_dir, exist_ok=True)

        # Load task data
        task_data = self.load_task_data(data_path, task_idx, frame_idx)

        # Check if we have all required images
        required_cameras = ['head_rgb', 'left_wrist_rgb', 'right_wrist_rgb']
        missing_cameras = [cam for cam in required_cameras if task_data['images'][cam] is None]

        if missing_cameras:
            print(f"Missing images for cameras: {missing_cameras}")
            return {}

        # Sample actions using synchronized images and language instruction
        # The model returns a complete action chunk with horizon=8 time steps in a single forward pass
        sampled_actions = self.sample_actions(
            task_data['images'],
            task_data['language_instruction'],
            horizon=8
        )

        # Extract XYZ coordinates
        xyz_coords = self.extract_xyz_coordinates(sampled_actions)

        # Debug: Print coordinate statistics
        print(f"Right arm XYZ coordinates (first 3 steps): {xyz_coords['right_arm_xyz'][:3]}")
        print(f"Left arm XYZ coordinates (first 3 steps): {xyz_coords['left_arm_xyz'][:3]}")
        print(f"Right arm XYZ range: x=[{xyz_coords['right_arm_xyz'][:, 0].min():.3f}, {xyz_coords['right_arm_xyz'][:, 0].max():.3f}], "
              f"y=[{xyz_coords['right_arm_xyz'][:, 1].min():.3f}, {xyz_coords['right_arm_xyz'][:, 1].max():.3f}], "
              f"z=[{xyz_coords['right_arm_xyz'][:, 2].min():.3f}, {xyz_coords['right_arm_xyz'][:, 2].max():.3f}]")
        print(f"Left arm XYZ range: x=[{xyz_coords['left_arm_xyz'][:, 0].min():.3f}, {xyz_coords['left_arm_xyz'][:, 0].max():.3f}], "
              f"y=[{xyz_coords['left_arm_xyz'][:, 1].min():.3f}, {xyz_coords['left_arm_xyz'][:, 1].max():.3f}], "
              f"z=[{xyz_coords['left_arm_xyz'][:, 2].min():.3f}, {xyz_coords['left_arm_xyz'][:, 2].max():.3f}]")

        # Visualize trajectories on all three camera views
        vis_path = os.path.join(output_dir, f"task_{task_idx}_frame_{frame_idx}_trajectories.png")
        self.visualize_action_trajectories(task_data['images'], xyz_coords, task_data, vis_path)

        # Analyze movement statistics
        results = {
            'task_idx': task_idx,
            'frame_idx': frame_idx,
            'task_instruction': task_data['task_instruction'],
            'language_instruction': task_data['language_instruction'],
            'sampled_actions_shape': sampled_actions.shape,
            'right_arm_xyz_range': {
                'x': [float(xyz_coords['right_arm_xyz'][:, 0].min()),
                      float(xyz_coords['right_arm_xyz'][:, 0].max())],
                'y': [float(xyz_coords['right_arm_xyz'][:, 1].min()),
                      float(xyz_coords['right_arm_xyz'][:, 1].max())],
                'z': [float(xyz_coords['right_arm_xyz'][:, 2].min()),
                      float(xyz_coords['right_arm_xyz'][:, 2].max())],
            },
            'left_arm_xyz_range': {
                'x': [float(xyz_coords['left_arm_xyz'][:, 0].min()),
                      float(xyz_coords['left_arm_xyz'][:, 0].max())],
                'y': [float(xyz_coords['left_arm_xyz'][:, 1].min()),
                      float(xyz_coords['left_arm_xyz'][:, 1].max())],
                'z': [float(xyz_coords['left_arm_xyz'][:, 2].min()),
                      float(xyz_coords['left_arm_xyz'][:, 2].max())],
            },
            'visualization_path': vis_path
        }

        # Save results
        results_path = os.path.join(output_dir, f"task_{task_idx}_frame_{frame_idx}_results.json")
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)

        print(f"Validation results saved to {results_path}")
        return results


def main():
    parser = argparse.ArgumentParser(description="Validate StarVLA Action Sampling")
    parser.add_argument("--checkpoint", type=str, required=True,
                       help="Path to trained model checkpoint")
    parser.add_argument("--data_path", type=str, required=True,
                       help="Path to Galaxea dataset directory")
    parser.add_argument("--task_idx", type=int, default=0,
                       help="Task index from tasks.jsonl to validate")
    parser.add_argument("--frame_idx", type=int, default=0,
                       help="Frame index within the task to validate")
    parser.add_argument("--output_dir", type=str, default="./action_validation_results",
                       help="Output directory for results")
    parser.add_argument("--device", type=str, default="cuda",
                       help="Device to run inference on")

    args = parser.parse_args()

    # Initialize validator
    validator = ActionValidator(args.checkpoint, args.data_path, args.device)

    # Validate task
    results = validator.validate_task(args.data_path, args.task_idx, args.frame_idx, args.output_dir)

    print("Validation completed!")
    print(f"Task instruction: {results.get('task_instruction', 'N/A')}")
    print(f"Sampled {results.get('sampled_actions_shape', 'N/A')} actions")
    print(f"Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
