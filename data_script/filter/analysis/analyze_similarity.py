import os
import torch
import numpy as np
from tqdm import tqdm
from sklearn.metrics.pairwise import cosine_similarity
import argparse
import json
from pathlib import Path
import csv # <--- Added import

# Import shared tools
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../clip_sim')))
from clip_utils import model, preprocess, ImageDataset, collate_fn_skip_error, device

def analyze_group(group_dir, batch_size, num_workers):
    """
    Analyzes a single group directory, calculates the similarity matrix of all images within it, and saves it as a CSV.
    """
    image_paths = [str(p) for p in Path(group_dir).glob('*') if p.suffix.lower() in ['.png', '.jpg', '.jpeg']]
    if len(image_paths) < 2:
        return

    # 1. Load images and extract features (logic unchanged)
    dataset = ImageDataset(image_paths, preprocess)
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        collate_fn=collate_fn_skip_error
    )

    all_paths_loaded = []
    embeddings = []
    for batch_tensors, batch_paths in dataloader:
        if not batch_paths:
            continue
        all_paths_loaded.extend(batch_paths)
        with torch.no_grad():
            batch_features = model.encode_image(batch_tensors.to(device))
            batch_features /= batch_features.norm(dim=-1, keepdim=True)
            embeddings.append(batch_features.cpu().numpy())

    if not embeddings:
        print(f"Warning: All images in directory {group_dir} failed to load.")
        return

    embeddings = np.vstack(embeddings)
    
    # 2. Calculate similarity matrix (logic unchanged)
    sim_matrix = cosine_similarity(embeddings)
    
    # --- 3. Build and save as CSV file (logic modified) ---
    node_ids = [Path(p).stem for p in all_paths_loaded]
    
    output_path = Path(group_dir) / "similarity_matrix.csv"
    try:
        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            
            # Write header (first row), with the first cell empty
            writer.writerow([''] + node_ids)
            
            # Write data row by row
            for i, node_id in enumerate(node_ids):
                # The first element of each row is the node_id, followed by the similarity values for that row
                row_data = ["{:.4f}".format(val) for val in sim_matrix[i]] # Format to 4 decimal places
                writer.writerow([node_id] + row_data)

    except Exception as e:
        print(f"Error: Unable to write CSV file {output_path}: {e}")

def main(groups_root_dir, batch_size, num_workers):
    """
    Main function, iterates through all group directories and performs analysis.
    """
    if not os.path.isdir(groups_root_dir):
        print(f"Error: Input directory '{groups_root_dir}' does not exist!")
        return

    group_dirs = [d.path for d in os.scandir(groups_root_dir) if d.is_dir()]
    if not group_dirs:
        print(f"No group subdirectories found in '{groups_root_dir}'.")
        return

    print(f"Found {len(group_dirs)} similar groups, starting analysis one by one...")
    
    for group_dir in tqdm(group_dirs, desc="Analyzing similar groups progress"):
        analyze_group(group_dir, batch_size, num_workers)
        
    print("\n" + "="*40)
    print("All similar group analysis complete!")
    print(f"Analysis results have been saved to 'similarity_matrix.csv' files in each group directory.")
    print("="*40)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Analyzes similar groups generated in the inter_filekey stage, calculates the similarity matrix of images within each group, and saves it as a CSV.")
    parser.add_argument('--input_dir', 
                        type=str, 
                        default='output/page_filter/clipsim_filtered/inter_similar_groups', 
                        help='Root directory containing all group_X subdirectories')
    parser.add_argument('--batch_size', type=int, default=256, help='Number of images to process at once on the GPU')
    parser.add_argument('--num_workers', type=int, default=16, help='Number of threads to use for reading images')
    
    args = parser.parse_args()
    main(args.input_dir, args.batch_size, args.num_workers)