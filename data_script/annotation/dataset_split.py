#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
dataset_split.py

Function:
Evenly split the subfolders under base_dir into k parts based on the number of images, and copy them to output_dir.
Each split creates candidate/, selected/, and trash/ subdirectories according to the UI annotation process, as well as final_annotation.json and report.json.
File organization structure
split_i/
├── candidate/             # Original subfolders assigned to this split
├── selected/              # Empty folder
├── trash/                 # Empty folder
├── final_annotation.json  # Empty JSON file
├── report.json            # Empty JSON file

Parameters:
    --base_dir: Path to the original dataset
    --output_dir: Output directory
    --k: Number of splits (default is 5)
    
Example of function call:
python dataset_split.py \
  --base_dir /mnt/onelab0/vision2ui/figma2code_bench/output/page_filter/split_set/split_0/candidate \
  --output_dir /mnt/onelab0/vision2ui/figma2code_bench/output/page_filter/split_set/split_0 \
  --k 4
"""

import shutil
from pathlib import Path
import argparse
import json

def split_dataset(base_dir: Path, k: int, output_dir: Path):
    """
    Split each subfolder under base_dir into k parts based on the number of images, and copy them to output_dir.
    
    Parameters:
        base_dir: Path to the original dataset
        k: Number of splits
        output_dir: Output directory
    """
    # 1. Count the number of images in each subfolder
    fk_dirs = []
    for d in base_dir.iterdir():
        if d.is_dir():
            img_count = len(list(d.glob("*.png")))
            fk_dirs.append((d, img_count))

    if not fk_dirs:
        print("⚠️ No subfolders or images found under base_dir")
        return

 
    fk_dirs.sort(key=lambda x: x[1], reverse=True)


    splits = [[] for _ in range(k)]
    split_sizes = [0] * k  


    for folder, count in fk_dirs:
        idx = split_sizes.index(min(split_sizes))  
        splits[idx].append(folder)
        split_sizes[idx] += count


    output_dir.mkdir(parents=True, exist_ok=True)
    for i, split in enumerate(splits):
        split_dir = output_dir / f"split_0{i}"
        split_dir.mkdir(exist_ok=True)
        candidate_dir = split_dir / "candidate"
        selected_dir = split_dir / "selected"
        trash_dir = split_dir / "trash"
        candidate_dir.mkdir(exist_ok=True)
        selected_dir.mkdir(exist_ok=True)
        trash_dir.mkdir(exist_ok=True)

        # final_annotation.json and report.json
        final_json = split_dir / "final_annotation.json"
        report_json = split_dir / "report.json"
        final_json.write_text(json.dumps({}, ensure_ascii=False, indent=2), encoding="utf-8")
        report_json.write_text(json.dumps({}, ensure_ascii=False, indent=2), encoding="utf-8")

        # Copy subfolders to candidate/
        for folder in split:
            dest = candidate_dir / folder.name
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(folder, dest)

    # 6. Print results
    print("="*50)
    for i, size in enumerate(split_sizes):
        print(f"split_0{i}: {size} images, {len(splits[i])} folders")
    print(f"✅ Dataset split complete, output directory: {output_dir.resolve()}")
    print("="*50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evenly split dataset by image count and create split structure")
    parser.add_argument("--base_dir", type=str, required=True, help="Path to the original dataset")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--k", type=int, default=5, help="Number of splits (default is 5)")
    args = parser.parse_args()

    base_dir = Path(args.base_dir)
    output_dir = Path(args.output_dir)
    k = args.k

    split_dataset(base_dir, k, output_dir)


