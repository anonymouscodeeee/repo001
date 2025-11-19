import os
import torch
import numpy as np
from tqdm import tqdm
from sklearn.metrics.pairwise import cosine_similarity
import shutil
import argparse
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

# Import shared global model instances and utility functions, including new ones
from clip_utils import model, preprocess, ImageDataset, collate_fn_skip_error, get_best_image_from_group, device, save_similar_group

def process_single_filekey(filekey_path, json_filter_dir, output_base_dir, batch_size, sim_threshold, num_workers_per_task):
    """
    Process a single filekey directory (this function will run in a separate thread).
    """
    filekey_name = os.path.basename(filekey_path)
    filekey_output_dir = Path(output_base_dir) / filekey_name # Define the output directory for the filekey
    
    # ... (The previous data loading and filtering logic remains unchanged) ...
    json_summary_path = Path(json_filter_dir) / filekey_name / "summary.json"
    if not json_summary_path.exists(): retained_node_ids = None
    else:
        with open(json_summary_path, 'r', encoding='utf-8') as f:
            json_summary = json.load(f)
            retained_node_ids = set(json_summary.get("retained_node_ids", []))

    all_img_paths = [str(p) for p in Path(filekey_path).rglob('*') if p.suffix.lower() in ['.png', '.jpg', '.jpeg']]
    img_paths = [p for p in all_img_paths if retained_node_ids is None or Path(p).stem in retained_node_ids]

    if len(img_paths) < 2:
        filekey_output_dir.mkdir(parents=True, exist_ok=True)
        retained_node_ids_final = []
        for p in img_paths:
            shutil.copy(p, filekey_output_dir)
            retained_node_ids_final.append(Path(p).stem)
        summary = {"total_images": len(img_paths), "retained_images_count": len(retained_node_ids_final), "removed_images_count": 0}
        with open(filekey_output_dir / "summary.json", 'w', encoding='utf-8') as f:
            summary_to_write = summary.copy(); summary_to_write["retained_node_ids"] = retained_node_ids_final; summary_to_write["removed_node_ids"] = []; json.dump(summary_to_write, f, indent=2, ensure_ascii=False)
        return summary

    dataset = ImageDataset(img_paths, preprocess)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, num_workers=num_workers_per_task, shuffle=False, collate_fn=collate_fn_skip_error)

    all_paths_loaded, embeddings = [], []
    for batch_tensors, batch_paths in dataloader:
        if not batch_paths: continue
        all_paths_loaded.extend(batch_paths)
        with torch.no_grad():
            batch_features = model.encode_image(batch_tensors.to(device)); batch_features /= batch_features.norm(dim=-1, keepdim=True); embeddings.append(batch_features.cpu().numpy())
    
    if not embeddings: return None

    embeddings = np.vstack(embeddings)
    sim_matrix = cosine_similarity(embeddings)

    visited = set()
    retained_paths = set()
    group_counter = 0  # Initialize group counter for the current filekey
    for i in range(len(all_paths_loaded)):
        if i in visited: continue
        
        similar_indices = np.where(sim_matrix[i] >= sim_threshold)[0]
        group_paths = [all_paths_loaded[idx] for idx in similar_indices]
        
        # Only groups with more than one member are considered similar groups
        if len(group_paths) > 1:
            best_image_path = get_best_image_from_group(group_paths)
            if best_image_path:
                retained_paths.add(best_image_path)
            
                # --- New logic: save similar groups ---
                # The save path for the group is the output directory of the current filekey
                save_similar_group(group_paths, best_image_path, filekey_output_dir, group_counter)
                group_counter += 1
                # --- End of new logic ---
        else:
            if group_paths:
                retained_paths.add(group_paths[0])
        
        for idx in similar_indices:
            visited.add(idx)

    # ... (The subsequent copy and report generation logic remains unchanged) ...
    filekey_output_dir.mkdir(parents=True, exist_ok=True)
    for path in retained_paths:
        shutil.copy(path, filekey_output_dir / Path(path).name)

    removed_paths = set(all_paths_loaded) - retained_paths
    retained_node_ids_final = sorted([Path(p).stem for p in retained_paths])
    removed_node_ids_final = sorted([Path(p).stem for p in removed_paths])
    
    summary = {"total_images": len(img_paths), "retained_images_count": len(retained_node_ids_final), "removed_images_count": len(removed_node_ids_final)}
    with open(filekey_output_dir / "summary.json", 'w', encoding='utf-8') as f:
        summary_to_write = summary.copy(); summary_to_write["retained_node_ids"] = retained_node_ids_final; summary_to_write["removed_node_ids"] = removed_node_ids_final; json.dump(summary_to_write, f, indent=2, ensure_ascii=False)
    return summary

def main(root_dir, json_filter_dir, output_dir, batch_size, sim_threshold, num_workers, max_concurrent_tasks):
    # ... (main function remains unchanged) ...
    if not os.path.isdir(root_dir): print(f"Error: Root directory '{root_dir}' does not exist!"); return
    filekey_dirs = [d.path for d in os.scandir(root_dir) if d.is_dir()]
    if not filekey_dirs: print(f"No filekey subdirectories found in '{root_dir}'."); return
    print(f"Detected {torch.cuda.device_count()} GPUs. Will use {max_concurrent_tasks} parallel threads to process {len(filekey_dirs)} filekey directories...")
    sole_filekey_dir = Path(output_dir) / "intra_filekey"
    sole_filekey_dir.mkdir(parents=True, exist_ok=True)
    total_retained, total_removed = 0, 0
    with ThreadPoolExecutor(max_workers=max_concurrent_tasks) as executor:
        futures = {executor.submit(process_single_filekey, directory, json_filter_dir, sole_filekey_dir, batch_size, sim_threshold, num_workers): directory for directory in filekey_dirs}
        with tqdm(total=len(futures), desc="Intra-filekey deduplication progress") as pbar:
            for future in as_completed(futures):
                try:
                    summary = future.result()
                    if summary: total_retained += summary["retained_images_count"]; total_removed += summary["removed_images_count"]
                except Exception as e: print(f"Thread processing directory {futures[future]} encountered an error: {e}")
                pbar.update(1)
    global_summary = {"total_retained_images": total_retained, "total_removed_images": total_removed}
    with open(sole_filekey_dir / "summary.json", 'w', encoding='utf-8') as f: json.dump(global_summary, f, indent=2, ensure_ascii=False)
    print("\n" + "="*40); print("All intra-filekey deduplication tasks complete!"); print(f"Total retained {total_retained} images, removed {total_removed} similar images."); print(f"Results saved to directory: {sole_filekey_dir}"); print("="*40)

if __name__ == '__main__':
    # ... (argparse section remains unchanged) ...
    parser = argparse.ArgumentParser(description="Independently find and remove duplicate images within each filekey subdirectory."); 
    parser.add_argument('--input_dir', type=str, default='output/page_filter/candidate', help='Root directory containing all filekey subdirectories'); 
    parser.add_argument('--json_filter_dir', type=str, default='output/page_filter/json_filtered', help='Directory for JSON logical filtering results'); 
    parser.add_argument('--output_dir', type=str, default='output/page_filter/clipsim_filtered', help='Main output directory to save all deduplication results'); 
    parser.add_argument('--batch_size', type=int, default=32, help='Number of images processed by the GPU at one time'); 
    parser.add_argument('--sim_threshold', type=float, default=0.95, help='Cosine similarity threshold for judging image similarity (0.0 - 1.0)'); 
    parser.add_argument('--num_workers', type=int, default=4, help='Number of threads for reading images within each task'); 
    parser.add_argument('--max_concurrent_tasks', type=int, default=8, help='Maximum number of concurrent filekey tasks to process in parallel'); 
    args = parser.parse_args(); 
    main(args.input_dir, args.json_filter_dir, args.output_dir, args.batch_size, args.sim_threshold, args.num_workers, args.max_concurrent_tasks)