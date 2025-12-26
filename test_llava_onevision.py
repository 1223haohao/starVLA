#!/usr/bin/env python3
"""
Quick test script for llava_onevision_all dataset

This script tests:
1. Config loading
2. First sample structure
3. Image loading from Ceph
"""

import os
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from starVLA.dataloader.qwenvl_llavajson.qwen_data_config import data_list
from starVLA.dataloader.vlm_datasets import CephStorageClient
from PIL import Image
from io import BytesIO
import json


def print_section(title):
    print("\n" + "=" * 60)
    print(f"{title:^60}")
    print("=" * 60 + "\n")


def print_success(message):
    print(f"✓ {message}")


def print_error(message):
    print(f"✗ ERROR: {message}")


def main():
    """Quick test"""
    dataset_name = "llava_onevision_all"

    print_section("Quick Test: llava_onevision_all")

    # Test 1: Config loading
    print("[Test 1/3] Config Loading")
    try:
        configs = data_list([dataset_name])
        config = configs[0]

        assert "annotation_path" in config
        assert config["storage_type"] == "ceph"
        assert "ceph_config" in config

        print_success("Config loaded")
        print(f"  annotation_path: {config['annotation_path']}")
        print(f"  bucket: {config['ceph_config']['bucket']}")
    except Exception as e:
        print_error(f"Failed: {e}")
        sys.exit(1)

    # Test 2: Read first line from Ceph (streaming, only first ~1KB)
    print("\n[Test 2/3] Read First Sample")
    try:
        ceph_config = config["ceph_config"]
        annotation_path = config["annotation_path"]

        verify_ssl = ceph_config.get("verify_ssl", True)
        client = CephStorageClient(
            bucket=ceph_config["bucket"],
            endpoint=ceph_config["endpoint"],
            access_key=ceph_config["access_key"],
            secret_key=ceph_config["secret_key"],
            verify_ssl=verify_ssl
        )

        # Use boto3's range read to get only first 2KB
        response = client.get_client().get_object(
            Bucket=ceph_config["bucket"],
            Key=annotation_path,
            Range='bytes=0-2048'
        )
        first_chunk = response['Body'].read().decode('utf-8')

        # Parse first line
        first_line = first_chunk.split('\n')[0]
        first_sample = json.loads(first_line)

        assert "image" in first_sample
        assert "conversations" in first_sample

        print_success("First sample read")
        print(f"  Image: {first_sample['image'][:70]}...")
        print(f"  Subset: {first_sample.get('subset', 'N/A')}")
        print(f"  Conversations: {len(first_sample['conversations'])} turns")
    except Exception as e:
        print_error(f"Failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # Test 3: Load first image
    print("\n[Test 3/3] Load First Image")
    try:
        image_file = first_sample["image"]

        # Read image from Ceph
        image_bytes = client.read_file_bytes(image_file)
        image = Image.open(BytesIO(image_bytes)).convert("RGB")

        print_success("Image loaded")
        print(f"  Path: {image_file[:60]}...")
        print(f"  Size: {image.size}")
        print(f"  Mode: {image.mode}")

    except Exception as e:
        print_error(f"Failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # All passed
    print_section("✅ All Tests Passed!")
    print("The dataset is ready to use!")
    sys.exit(0)


if __name__ == "__main__":
    main()
