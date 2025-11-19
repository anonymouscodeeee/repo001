import os
import torch
from PIL import Image
from clip import clip
import json
import shutil
from pathlib import Path

# ---------------- Initialize Model (Globally Shared) ----------------
print("Initializing CLIP model (global shared mode), please wait...")
device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)
model.eval()
print(f"Model initialization complete, using device: {device}")

class ImageDataset(torch.utils.data.Dataset):
    """Custom dataset for DataLoader."""
    def __init__(self, image_paths, transform):
        self.image_paths = image_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = self.image_paths[idx]
        try:
            image = Image.open(path).convert("RGB")
            tensor = self.transform(image)
            return tensor, path
        except Exception:
            return None, path

def collate_fn_skip_error(batch):
    """Collate function for DataLoader to filter out failed samples (None) from a batch."""
    batch = list(filter(lambda x: x[0] is not None, batch))
    if not batch:
        return torch.Tensor(), []
    tensors, paths = zip(*batch)
    return torch.stack(tensors, 0), list(paths)

def get_best_image_from_group(image_paths):
    """Selects the image with the largest file size from a group of image paths."""
    if not image_paths:
        return None
    return max(image_paths, key=lambda p: os.path.getsize(p))

# --- Added Helper Functions ---
def save_similar_group(group_paths, best_image_path, base_output_dir, group_index):
    """
    Saves a group of similar images to a specified directory.
    
    Args:
        group_paths (list): A list containing all image paths in the group.
        best_image_path (str): The path of the image selected to be retained from the group.
        base_output_dir (Path): The root directory to save these groups.
        group_index (int): The group number, used to create the 'group_X' folder.
    """
    group_dir = Path(base_output_dir) / f"group_{group_index}"
    group_dir.mkdir(parents=True, exist_ok=True)

    group_node_ids = []
    for path in group_paths:
        try:
            shutil.copy(path, group_dir)
            group_node_ids.append(Path(path).stem)
        except Exception as e:
            print(f"Warning: Failed to copy file {path} to {group_dir}: {e}")

    retained_node_id = Path(best_image_path).stem
    removed_node_ids = sorted([nid for nid in group_node_ids if nid != retained_node_id])

    summary = {
        "group_index": group_index,
        "total_images_in_group": len(group_paths),
        "retained_node_id": retained_node_id,
        "removed_node_ids": removed_node_ids,
        "all_node_ids_in_group": sorted(group_node_ids)
    }
    try:
        with open(group_dir / "summary.json", 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print(f"Warning: Failed to write group summary file {group_dir / 'summary.json'}: {e}")