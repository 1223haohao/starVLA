#!/usr/bin/env python3
"""
Merge LLaVA-OneVision-Data Converted subsets into a single JSONL file.

Each subset in Converted/ has:
    dataset.json  - annotation file
    images/       - image folder

This script:
1. Reads all dataset.json files
2. Updates image paths to include subset prefix
3. Merges all into a single JSONL file
"""
import json
import os
from pathlib import Path
from typing import List, Dict
from tqdm import tqdm


def get_all_subsets(converted_dir: Path) -> List[Path]:
    """Get all subset directories containing dataset.json"""
    subsets = []
    for item in converted_dir.iterdir():
        if item.is_dir():
            dataset_file = item / "dataset.json"
            if dataset_file.exists():
                subsets.append(item)
    return sorted(subsets)


def process_subset(subset_dir: Path, base_prefix: str) -> List[Dict]:
    """
    Process a single subset:
    - Read dataset.json
    - Update image paths to include subset name
    - Add metadata (subset name)

    Args:
        subset_dir: Path to subset directory
        base_prefix: Base prefix for image paths (e.g., "LLaVA-OneVision-Data/Converted/")

    Returns:
        List of processed data items
    """
    dataset_file = subset_dir / "dataset.json"
    subset_name = subset_dir.name

    with open(dataset_file, 'r') as f:
        data = json.load(f)

    if not isinstance(data, list):
        print(f"Warning: {dataset_file} is not a list, skipping...")
        return []

    processed = []
    for item in data:
        # Update image path to include subset prefix
        if "image" in item:
            # Convert: "images/xxx.jpg" -> "LLaVA-OneVision-Data/Converted/subset_name/images/xxx.jpg"
            item["image"] = f"{base_prefix}{subset_name}/{item['image']}"

        # Add subset metadata
        item["subset"] = subset_name
        item["data_path"] = ""  # Will be handled by Ceph prefix

        processed.append(item)

    return processed


def merge_subsets(
    converted_dir: str = "/data/zhaoganlong/dataset/LLaVA-OneVision-Data/Converted",
    output_file: str = "/data/zhaoganlong/dataset/LLaVA-OneVision-Data/llava_onevision_all.jsonl",
    base_prefix: str = "LLaVA-OneVision-Data/Converted/",
) -> None:
    """
    Merge all subsets into a single JSONL file.

    Args:
        converted_dir: Path to Converted directory
        output_file: Output JSONL file path
        base_prefix: Prefix for image paths in Ceph
    """
    converted_dir = Path(converted_dir)
    output_file = Path(output_file)

    # Get all subsets
    subsets = get_all_subsets(converted_dir)
    print(f"Found {len(subsets)} subsets")

    # Create output directory if needed
    output_file.parent.mkdir(parents=True, exist_ok=True)

    # Merge all subsets
    all_data = []
    for subset_dir in tqdm(subsets, desc="Merging subsets"):
        try:
            processed = process_subset(subset_dir, base_prefix)
            all_data.extend(processed)
            tqdm.write(f"  {subset_dir.name}: {len(processed)} items")
        except Exception as e:
            tqdm.write(f"  ERROR processing {subset_dir.name}: {e}")

    # Write to JSONL (one JSON object per line)
    print(f"\nWriting {len(all_data)} items to {output_file}")
    with open(output_file, 'w') as f:
        for item in tqdm(all_data, desc="Writing"):
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

    print(f"\n✅ Done! Merged {len(all_data)} items from {len(subsets)} subsets")
    print(f"   Output: {output_file}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Merge LLaVA-OneVision-Data subsets")
    parser.add_argument(
        "--converted_dir",
        type=str,
        default="/data/zhaoganlong/dataset/LLaVA-OneVision-Data/Converted",
        help="Path to Converted directory"
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default="/data/zhaoganlong/dataset/LLaVA-OneVision-Data/llava_onevision_all.jsonl",
        help="Output JSONL file path"
    )
    parser.add_argument(
        "--base_prefix",
        type=str,
        default="LLaVA-OneVision-Data/Converted/",
        help="Prefix for image paths (Ceph path)"
    )

    args = parser.parse_args()

    merge_subsets(
        converted_dir=args.converted_dir,
        output_file=args.output_file,
        base_prefix=args.base_prefix,
    )
