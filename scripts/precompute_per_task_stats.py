#!/usr/bin/env python3
"""
Precompute per-task statistics for behavior-1k dataset.

This script generates individual stats_gr00t_task_X.json files for each task,
enabling per-task normalization during training.

Usage:
    python scripts/precompute_per_task_stats.py --data_path /robot_data/behavior-1k
    python scripts/precompute_per_task_stats.py --data_path /robot_data/behavior-1k --task_ids 0,1,2
"""

import argparse
import json
from pathlib import Path
from tqdm import tqdm
import numpy as np
import pandas as pd


def calculate_dataset_statistics(parquet_paths: list[Path]) -> dict:
    """Calculate the dataset statistics of all columns for a list of parquet files."""
    all_low_dim_data_list = []
    
    for parquet_path in tqdm(sorted(list(parquet_paths)), desc="Loading parquet files"):
        parquet_data = pd.read_parquet(parquet_path)
        all_low_dim_data_list.append(parquet_data)

    if not all_low_dim_data_list:
        print("Warning: No parquet files found!")
        return {}
        
    all_low_dim_data = pd.concat(all_low_dim_data_list, axis=0)
    
    dataset_statistics = {}
    for le_modality in tqdm(all_low_dim_data.columns, desc="Computing statistics"):
        if le_modality.startswith("annotation."):
            continue
        try:
            sample_data = all_low_dim_data[le_modality].iloc[0]
            
            if isinstance(sample_data, np.ndarray) and sample_data.dtype == object:
                flattened_data = []
                for x in all_low_dim_data[le_modality]:
                    if isinstance(x, np.ndarray):
                        flat = np.concatenate([np.asarray(item, dtype=np.float32).flatten()
                                             for item in x if isinstance(item, np.ndarray)])
                        flattened_data.append(flat)
                    else:
                        flattened_data.append(np.array([float(x)], dtype=np.float32))
                np_data = np.vstack(flattened_data)
            else:
                sample_array = np.asarray(sample_data, dtype=np.float32)

                if sample_array.ndim == 0:
                    np_data = np.array([np.asarray(x, dtype=np.float32) for x in all_low_dim_data[le_modality]], dtype=np.float32)
                    np_data = np_data.reshape(-1, 1)
                elif sample_array.ndim == 1:
                    np_data = np.vstack(
                        [np.asarray(x, dtype=np.float32) for x in all_low_dim_data[le_modality]]
                    )
                else:
                    flattened_data = []
                    for x in all_low_dim_data[le_modality]:
                        arr = np.asarray(x, dtype=np.float32)
                        flattened_data.append(arr.flatten())
                    np_data = np.vstack(flattened_data)

            dataset_statistics[le_modality] = {
                "mean": np.mean(np_data, axis=0).tolist(),
                "std": np.std(np_data, axis=0).tolist(),
                "min": np.min(np_data, axis=0).tolist(),
                "max": np.max(np_data, axis=0).tolist(),
                "q01": np.quantile(np_data, 0.01, axis=0).tolist(),
                "q99": np.quantile(np_data, 0.99, axis=0).tolist(),
            }
        except Exception as e:
            print(f"Warning: Failed to compute statistics for {le_modality}: {e}")
            continue
            
    return dataset_statistics


def get_task_parquet_files(data_path: Path, task_id: int) -> list[Path]:
    """Get all parquet files for a specific task."""
    task_dir = data_path / "data" / f"task-{task_id:04d}"
    if not task_dir.exists():
        return []
    return list(task_dir.glob("*.parquet"))


def precompute_task_stats(data_path: Path, task_ids: list[int] | None = None):
    """Precompute statistics for each task."""
    data_path = Path(data_path)
    meta_path = data_path / "meta"
    
    # Load info.json to get total tasks
    info_path = meta_path / "info.json"
    with open(info_path, "r") as f:
        info = json.load(f)
    
    total_tasks = info.get("total_tasks", 50)
    print(f"Dataset has {total_tasks} tasks")
    
    # Determine which tasks to process
    if task_ids is None:
        task_ids = list(range(total_tasks))
    
    print(f"Processing tasks: {task_ids}")
    
    for task_id in task_ids:
        stats_filename = f"stats_gr00t_task_{task_id}.json"
        stats_path = meta_path / stats_filename
        
        if stats_path.exists():
            print(f"Task {task_id}: {stats_filename} already exists, skipping...")
            continue
        
        print(f"\nTask {task_id}: Computing statistics...")
        parquet_files = get_task_parquet_files(data_path, task_id)
        
        if not parquet_files:
            print(f"Task {task_id}: No parquet files found, skipping...")
            continue
        
        print(f"Task {task_id}: Found {len(parquet_files)} parquet files")
        
        statistics = calculate_dataset_statistics(parquet_files)
        
        with open(stats_path, "w") as f:
            json.dump(statistics, f, indent=4)
        
        print(f"Task {task_id}: Saved to {stats_path}")
    
    print("\nDone!")


def main():
    parser = argparse.ArgumentParser(description="Precompute per-task statistics for behavior-1k")
    parser.add_argument("--data_path", type=str, required=True, 
                        help="Path to behavior-1k dataset")
    parser.add_argument("--task_ids", type=str, default=None,
                        help="Comma-separated task IDs to process (default: all)")
    args = parser.parse_args()
    
    task_ids = None
    if args.task_ids:
        task_ids = [int(t.strip()) for t in args.task_ids.split(",")]
    
    precompute_task_stats(Path(args.data_path), task_ids)


if __name__ == "__main__":
    main()

