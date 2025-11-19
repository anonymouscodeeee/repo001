import os
import torch
import numpy as np
from tqdm import tqdm
from sklearn.metrics.pairwise import cosine_similarity
import shutil
import argparse
import json
from pathlib import Path

from clip_utils import model, preprocess, ImageDataset, collate_fn_skip_error, get_best_image_from_group, device, save_similar_group

def main(root_dir, output_dir, batch_size, sim_threshold, num_workers):
    """
    Main function to perform global deduplication of images across all filekeys and correctly
    place the retained images back into their original filekey's corresponding directory.
    """
    if not os.path.isdir(root_dir):
        print(f"Error: Input root directory '{root_dir}' does not exist! Please run the intra_filekey.py script first.")
        return

    final_retained_dir = Path(output_dir) / "inter_filekey"
    global_groups_dir = Path(output_dir) / "inter_similar_groups"

    # 1. Globally collect all image paths
    print(f"Starting global search in the intermediate directory {root_dir}...")
    all_img_paths = [str(p) for p in Path(root_dir).rglob('*') if p.suffix.lower() in ['.png', '.jpg', '.jpeg']]
    path_to_filekey = {p: Path(p).parent.name for p in all_img_paths}
    
    # --- Core fix: handle cases with fewer than 2 images ---
    if len(all_img_paths) < 2:
        print("Total number of images is less than 2, no global deduplication needed, copying all files directly.")
        final_retained_dir.mkdir(parents=True, exist_ok=True)
        for path in all_img_paths:
            original_filekey = path_to_filekey.get(path)
            if original_filekey:
                dest_dir = final_retained_dir / original_filekey
                dest_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy(path, dest_dir)
        print(f"Copied {len(all_img_paths)} images to the output directory: {final_retained_dir}")
        return

    print(f"Found a total of {len(all_img_paths)} images for global comparison")

    # 2. Load images and extract features
    dataset = ImageDataset(all_img_paths, preprocess)
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, num_workers=num_workers, shuffle=False, collate_fn=collate_fn_skip_error
    )
    all_paths_loaded, embeddings = [], []
    for batch_tensors, batch_paths in tqdm(dataloader, desc="Loading and extracting global features"):
        if not batch_paths: continue
        all_paths_loaded.extend(batch_paths)
        with torch.no_grad():
            batch_features = model.encode_image(batch_tensors.to(device)); batch_features /= batch_features.norm(dim=-1, keepdim=True); embeddings.append(batch_features.cpu().numpy())
    if not embeddings: print("All images failed to load, cannot continue."); return
    embeddings = np.vstack(embeddings)
    sim_matrix = cosine_similarity(embeddings)
    
    # 3. Global grouping and deduplication to determine the final set of images to keep
    visited = set()
    retained_paths_global = set()
    group_counter = 0
    
    for i in tqdm(range(len(all_paths_loaded)), desc="Global grouping and deduplication"):
        if i in visited: continue
        
        similar_indices = np.where(sim_matrix[i] >= sim_threshold)[0]
        group_paths = [all_paths_loaded[idx] for idx in similar_indices]

        best_image_path = get_best_image_from_group(group_paths)
        if best_image_path:
            retained_paths_global.add(best_image_path)
        
        if len(group_paths) > 1:
            save_similar_group(group_paths, best_image_path, global_groups_dir, group_counter)
            group_counter += 1

        for idx in similar_indices:
            visited.add(idx)

    # 4. Copy the final retained images to their original filekey's corresponding output directory
    print(f"Copying {len(retained_paths_global)} final retained images to the output directory...")
    final_retained_dir.mkdir(parents=True, exist_ok=True)
    for path in retained_paths_global:
        original_filekey = path_to_filekey.get(path)
        if original_filekey:
            dest_dir = final_retained_dir / original_filekey
            dest_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy(path, dest_dir)

    # 5. Generate a summary report for each filekey
    filekey_original_images = {}
    for p in all_paths_loaded:
        fn = path_to_filekey.get(p)
        if fn: filekey_original_images.setdefault(fn, set()).add(p)
        
    total_retained_final, total_removed_final = 0, 0
    
    for filekey_name, original_paths in filekey_original_images.items():
        retained_in_filekey = {p for p in retained_paths_global if path_to_filekey.get(p) == filekey_name}
        removed_in_filekey = original_paths - retained_in_filekey
        retained_node_ids = sorted([Path(p).stem for p in retained_in_filekey])
        removed_node_ids = sorted([Path(p).stem for p in removed_in_filekey])
        summary = {
            "total_images_before_inter_filter": len(original_paths),
            "retained_images_count": len(retained_node_ids),
            "removed_images_count": len(removed_node_ids),
            "retained_node_ids": retained_node_ids,
            "removed_node_ids": removed_node_ids
        }
        filekey_output_dir = final_retained_dir / filekey_name
        if retained_in_filekey:
            filekey_output_dir.mkdir(parents=True, exist_ok=True)
            with open(filekey_output_dir / "summary.json", 'w', encoding='utf-8') as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)
        total_retained_final += len(retained_node_ids)
        total_removed_final += len(removed_node_ids)

    # 6. Generate a global summary report
    global_summary = {"total_retained_images": total_retained_final, "total_removed_images": total_removed_final}
    with open(final_retained_dir / "summary.json", 'w', encoding='utf-8') as f: json.dump(global_summary, f, indent=2, ensure_ascii=False)
    print("\n" + "="*40); print("All cross-file global deduplication tasks are complete!"); print(f"A total of {total_retained_final} globally unique images were retained, and {total_removed_final} similar images were removed."); print(f"Final retained images have been saved to the directory: {final_retained_dir}");
    if group_counter > 0: print(f"Similar image groups have been saved to the directory: {global_groups_dir}")
    print("="*40)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Perform global similarity search and deduplication on images from all filekeys.")
    parser.add_argument('--input_dir', type=str, default='output/page_filter/clipsim_filtered/intra_filekey', help='Directory containing all filekey subdirectories that have undergone intra-file deduplication')
    parser.add_argument('--output_dir', type=str, default='output/page_filter/clipsim_filtered', help='Main output directory to save global deduplication results')
    parser.add_argument('--batch_size', type=int, default=256, help='Number of images to process at once on the GPU')
    parser.add_argument('--sim_threshold', type=float, default=0.95, help='Cosine similarity threshold for identifying similar images (0.0 - 1.0)')
    parser.add_argument('--num_workers', type=int, default=16, help='Number of threads to use for reading images')
    args = parser.parse_args()
    main(args.input_dir, args.output_dir, args.batch_size, args.sim_threshold, args.num_workers)