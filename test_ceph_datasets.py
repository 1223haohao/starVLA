#!/usr/bin/env python3
"""
Test script for validating new Ceph dataset configurations in qwen_data_config.py

This script tests each dataset configuration by:
1. Validating config can be loaded
2. Reading annotation from Ceph
3. Loading first image from Ceph
4. Testing data preprocessing (requires GPU)
5. Testing batch processing (requires GPU)

Usage:
    python test_ceph_datasets.py
"""

import os
import sys
import traceback
import torch
from pathlib import Path
from types import SimpleNamespace

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from transformers import AutoProcessor
from starVLA.dataloader.qwenvl_llavajson.qwen_data_config import data_list
from starVLA.dataloader.vlm_datasets import LazySupervisedDataset, DataCollatorForSupervisedDataset
import omegaconf as omegaconf_module


# New Ceph datasets to test
NEW_DATASETS = [
    "lrv_400k",
    "llava_665k",
    "vqav2",
    "pixmo_cap",
    "pixmo_points",
    "pixmo_point_explanations",
    "pixmo_ask_model_anything",
    "sensenova_si_800k",
    "spacer_151k",
    "refspatial_2d_choice",
    "refspatial_2d_reasoning",
    "refspatial_3d_choice",
    "refspatial_3d_multi_view",
    "refspatial_3d_reasoning",
    "refspatial_3d_vacant",
    "refspatial_3d_visual_choice",
    "robo2vlm_1_plain",
    "robo2vlm_1_mcq",
    "spatial_ssrl_81k",
    "vqasynth_spacellava_train",
    "vqasynth_spacellava_test",
    "robopoint_1432k",
    "coco_caption_train",
    "coco_caption_val",
    "coco_detection_general_train",
    "coco_detection_general_val",
    "coco_detection_specific_train",
    "coco_detection_specific_val",
]


def print_section(title):
    """Print a section header"""
    print("\n" + "=" * 60)
    print(f"{title:^60}")
    print("=" * 60 + "\n")


def print_success(message):
    """Print success message in green"""
    print(f"✓ {message}")


def print_error(message):
    """Print error message in red"""
    print(f"✗ ERROR: {message}")


def print_info(indent, message):
    """Print info message with indentation"""
    prefix = "  " * indent
    print(f"{prefix}{message}")


def test_config_loading(dataset_name):
    """Test 1: Validate config can be loaded correctly"""
    try:
        configs = data_list([dataset_name])
        assert len(configs) == 1, f"Expected 1 config, got {len(configs)}"
        config = configs[0]

        # Validate required fields
        required_fields = ["annotation_path", "data_path", "storage_type"]
        for field in required_fields:
            assert field in config, f"Missing required field: {field}"

        # Validate Ceph-specific fields
        assert config["storage_type"] == "ceph", f"Expected storage_type='ceph', got '{config['storage_type']}'"
        assert "ceph_config" in config, "Missing ceph_config"

        ceph_config = config["ceph_config"]
        required_ceph_fields = ["bucket", "endpoint", "access_key", "secret_key"]
        for field in required_ceph_fields:
            assert field in ceph_config, f"Missing ceph_config field: {field}"

        print_success("Config loaded")
        print_info(1, f"annotation_path: {config['annotation_path']}")
        print_info(1, f"data_path: {config['data_path']}")
        print_info(1, f"storage_type: {config['storage_type']}")
        print_info(1, f"bucket: {ceph_config['bucket']}")

        return config
    except Exception as e:
        print_error(f"Config loading failed: {e}")
        raise


def test_annotation_reading(config):
    """Test 2: Read annotation file from Ceph"""
    try:
        from starVLA.dataloader.vlm_datasets import read_jsonl_ceph, read_json_ceph

        annotation_path = config["annotation_path"]
        ceph_config = config["ceph_config"]

        # Determine file format and read
        file_format = annotation_path.split(".")[-1]
        if file_format == "jsonl":
            annotations = read_jsonl_ceph(ceph_config, annotation_path)
        else:
            annotations = read_json_ceph(ceph_config, annotation_path)

        assert len(annotations) > 0, "Annotation file is empty"

        # Validate first sample structure
        first_sample = annotations[0]
        assert "image" in first_sample or "images" in first_sample, "No 'image' or 'images' field in first sample"
        assert "conversations" in first_sample, "No 'conversations' field in first sample"

        print_success("Annotation loaded")
        print_info(1, f"Total samples: {len(annotations)}")
        print_info(1, f"First sample keys: {list(first_sample.keys())}")

        # Show image field info
        if "image" in first_sample:
            print_info(1, f"Image field: {first_sample['image']}")
        elif "images" in first_sample:
            print_info(1, f"Images field: {first_sample['images']}")
            print_info(1, f"Number of images: {len(first_sample['images']) if isinstance(first_sample['images'], list) else 1}")

        return annotations
    except Exception as e:
        print_error(f"Annotation reading failed: {e}")
        raise


def test_image_loading(config, annotation):
    """Test 3: Load first image from Ceph"""
    try:
        from starVLA.dataloader.vlm_datasets import CephStorageClient
        from PIL import Image
        from io import BytesIO

        # Get image path from first annotation
        first_sample = annotation[0]
        image_file = first_sample.get("images", first_sample.get("image"))

        # Handle both single image and list of images
        if isinstance(image_file, list):
            image_file = image_file[0]

        # Build full image path
        data_path = config["data_path"]
        full_image_path = os.path.join(data_path, image_file)

        # Read from Ceph
        ceph_config = config["ceph_config"]
        verify_ssl = ceph_config.get("verify_ssl", True)
        client = CephStorageClient(
            bucket=ceph_config["bucket"],
            endpoint=ceph_config["endpoint"],
            access_key=ceph_config["access_key"],
            secret_key=ceph_config["secret_key"],
            verify_ssl=verify_ssl
        )

        image_bytes = client.read_file_bytes(full_image_path)
        image = Image.open(BytesIO(image_bytes)).convert("RGB")

        print_success("Image loaded from Ceph")
        print_info(1, f"Image path: {full_image_path}")
        print_info(1, f"Image size: {image.size}")
        print_info(1, f"Image mode: {image.mode}")

        return True
    except Exception as e:
        print_error(f"Image loading failed: {e}")
        raise


def test_preprocessing(dataset_name, config):
    """Test 4: Test data preprocessing with GPU"""
    try:
        # Load config YAML to get model path
        config_path = "./examples/CoTrainVLM/train_files/starvla_cotrain_libero.yaml"
        cfg = omegaconf_module.OmegaConf.load(config_path)

        # Initialize processor
        processor = AutoProcessor.from_pretrained(cfg.framework.qwenvl.base_vlm)
        image_processor = processor.image_processor
        tokenizer = processor.tokenizer

        # Setup data args
        data_args = SimpleNamespace(**omegaconf_module.OmegaConf.to_container(cfg.datasets.vlm_data, resolve=True))
        data_args.image_processor = image_processor
        data_args.dataset_use = dataset_name
        data_args.model_max_length = 2048
        tokenizer.model_max_length = data_args.model_max_length
        tokenizer.padding_side = "left"

        # Create dataset (this triggers annotation loading)
        print_info(1, "Creating LazySupervisedDataset...")
        dataset = LazySupervisedDataset(tokenizer=tokenizer, data_args=data_args)

        assert len(dataset) > 0, "Dataset is empty after loading"
        print_success("Dataset created")
        print_info(1, f"Total samples: {len(dataset)}")

        # Get first sample (triggers image loading and preprocessing)
        print_info(1, "Getting first sample (triggers image loading and preprocessing)...")
        sample = dataset[0]

        # Validate sample structure
        required_keys = ["input_ids", "labels", "position_ids"]
        for key in required_keys:
            assert key in sample, f"Missing key in sample: {key}"

        # Validate shapes
        assert sample["input_ids"].shape == sample["labels"].shape, \
            f"input_ids and labels shape mismatch: {sample['input_ids'].shape} vs {sample['labels'].shape}"

        print_success("Preprocessing successful")
        print_info(1, f"input_ids shape: {sample['input_ids'].shape}")
        print_info(1, f"labels shape: {sample['labels'].shape}")
        print_info(1, f"position_ids shape: {sample['position_ids'].shape}")

        if "pixel_values" in sample:
            print_info(1, f"pixel_values shape: {sample['pixel_values'].shape}")
            print_info(1, f"image_grid_thw: {sample['image_grid_thw']}")

        return dataset, tokenizer, sample
    except Exception as e:
        print_error(f"Preprocessing failed: {e}")
        traceback.print_exc()
        raise


def test_batch_processing(dataset, tokenizer, sample):
    """Test 5: Test batch processing"""
    try:
        # Get a small batch
        batch_size = 4
        print_info(1, f"Creating batch of size {batch_size}...")

        batch_samples = [dataset[i] for i in range(min(batch_size, len(dataset)))]
        data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)

        # Collate batch
        collated_batch = data_collator(batch_samples)

        # Validate batch structure
        required_keys = ["input_ids", "labels", "attention_mask", "position_ids"]
        for key in required_keys:
            assert key in collated_batch, f"Missing key in batch: {key}"

        # Validate batch shapes
        bs = collated_batch["input_ids"].shape[0]
        assert bs == batch_size, f"Expected batch_size={batch_size}, got {bs}"

        print_success("Batch processing successful")
        print_info(1, f"batch input_ids shape: {collated_batch['input_ids'].shape}")
        print_info(1, f"batch labels shape: {collated_batch['labels'].shape}")
        print_info(1, f"batch attention_mask shape: {collated_batch['attention_mask'].shape}")
        print_info(1, f"batch position_ids shape: {collated_batch['position_ids'].shape}")

        if "pixel_values" in collated_batch and collated_batch["pixel_values"] is not None:
            print_info(1, f"batch pixel_values shape: {collated_batch['pixel_values'].shape}")

        return True
    except Exception as e:
        print_error(f"Batch processing failed: {e}")
        traceback.print_exc()
        raise


def test_single_dataset(dataset_name):
    """Test a single dataset end-to-end"""
    print(f"\n{'#' * 60}")
    print(f"# Testing Dataset: {dataset_name}")
    print(f"{'#' * 60}\n")

    try:
        # Test 1: Config loading
        print("[Test 1/3] Config Loading")
        config = test_config_loading(dataset_name)
        print()

        # Test 2: Annotation reading
        print("[Test 2/3] Annotation Reading")
        annotations = test_annotation_reading(config)
        print()

        # Test 3: Image loading
        print("[Test 3/3] Image Loading")
        test_image_loading(config, annotations)
        print()

        # All tests passed
        print(f"\n{'=' * 60}")
        print_success(f"All tests passed for {dataset_name}")
        print(f"{'=' * 60}\n")

        return True

    except Exception as e:
        print(f"\n{'=' * 60}")
        print_error(f"Testing failed for {dataset_name}")
        print(f"{'=' * 60}\n")
        traceback.print_exc()
        raise


def main():
    """Main test function"""
    print_section("Ceph Dataset Configuration Test")
    print(f"Testing {len(NEW_DATASETS)} new Ceph datasets")
    print(f"GPU Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU Device: {torch.cuda.get_device_name(0)}")
    print()

    # Track results
    passed_datasets = []
    failed_datasets = []

    # Test each dataset
    for i, dataset_name in enumerate(NEW_DATASETS, 1):
        print(f"\n[{i}/{len(NEW_DATASETS)}] Testing: {dataset_name}")

        try:
            test_single_dataset(dataset_name)
            passed_datasets.append(dataset_name)
        except Exception as e:
            failed_datasets.append(dataset_name)
            print(f"\n🛑 STOPPING: Test failed at dataset '{dataset_name}'")
            print(f"   Error: {e}")
            break

    # Print summary
    print_section("Test Summary")
    print(f"Total datasets tested: {len(passed_datasets) + len(failed_datasets)}")
    print_success(f"Passed: {len(passed_datasets)}")
    if failed_datasets:
        print_error(f"Failed: {len(failed_datasets)}")
        for name in failed_datasets:
            print(f"  - {name}")

    print()

    # Return exit code
    if failed_datasets:
        print("❌ Tests completed with failures")
        sys.exit(1)
    else:
        print("✅ All tests passed successfully!")
        sys.exit(0)


if __name__ == "__main__":
    main()
