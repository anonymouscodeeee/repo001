from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from PIL import Image
from datetime import datetime
from vendors.openrouter import gpt
from tqdm import tqdm
import json

# ===== Logging =====
def log(msg, logfile=None, console=True):
    timestamp = datetime.now().strftime("[%Y-%m-%d %H:%M:%S]")
    line = f"{timestamp} {msg}"
    if console:
        print(line, flush=True)
    if logfile:
        with open(logfile, "a", encoding="utf-8") as f:
            f.write(line + "\n")

# ===== Valid values for the four fields =====
ALLOWED = {
    "platform": ["mobile", "tablet", "desktop", "unknown"],
    "complexity": ["low", "mid", "high", "hard"],
    "quality_rating": [1, 2, 3, 4, 5],
    "theme": ["light", "dark", "unknown"],
}

def fields_valid(ann: dict) -> bool:
    if not isinstance(ann, dict):
        return False
    for k, options in ALLOWED.items():
        if k not in ann or ann[k] not in options:
            return False
    return True

def needs_reannotate(ann: dict) -> bool:
    if not isinstance(ann, dict):
        return True
    if "error" in ann:
        return True
    for v in ann.values():
        if isinstance(v, str) and "auto" in v.lower():
            return True
    return not fields_valid(ann)

def sanitize_fields(ann: dict) -> dict:
    for k, options in ALLOWED.items():
        if k not in ann or ann[k] not in options:
            ann[k] = "unknown" if k != "quality_rating" else 3
    return ann

# ===== Single image annotation =====
def annotate_one(img_path, prompt, model, retries=1):
    try:
        image = Image.open(img_path)
        res = gpt(prompt, texts_imgs=[image], model=model)
        try:
            ann = json.loads(res)
        except Exception:
            ann = {"error": "invalid json"}
        if not fields_valid(ann) and retries > 0:
            return annotate_one(img_path, prompt, model, retries - 1)
        return img_path.stem, sanitize_fields(ann)
    except Exception as e:
        if retries > 0:
            return annotate_one(img_path, prompt, model, retries - 1)
        return img_path.stem, {"error": str(e)}

# ===== Main function =====
def reannotate_fields(base_dir: Path, prompt_file: Path,
                      model="openai/gpt-4o-mini",
                      output_file="annotations.json",
                      log_file="reannotate.log",
                      max_workers=1,
                      target_imgs=None):  # New parameter
    """
    target_imgs: list of Path objects, only annotate these images. If None, then process all or re-annotate error/auto in the folder.
    """
    prompt = Path(prompt_file).read_text(encoding="utf-8").strip()
    fk_dirs = [d for d in base_dir.iterdir() if d.is_dir()]
    total_reannot = 0

    with tqdm(total=len(fk_dirs), desc="Folder Progress", ncols=100) as folder_pbar:
        for fk_dir in fk_dirs:
            out_path = fk_dir / output_file
            annotations = {}
            if out_path.exists():
                try:
                    annotations = json.loads(out_path.read_text(encoding="utf-8"))
                except Exception:
                    annotations = {}

            img_paths_all = {p.stem: p for p in fk_dir.glob("*.png")}

            if target_imgs:
                # Only process specified images
                img_paths = {p.stem: p for p in target_imgs if p.parent == fk_dir}
            else:
                # Default to processing those that need re-annotation
                img_paths = {pid: p for pid, p in img_paths_all.items()
                             if pid not in annotations or needs_reannotate(annotations[pid])}

            if not img_paths:
                log(f"✅ {fk_dir.name} No re-annotation needed", log_file)
                folder_pbar.update(1)
                continue

            log(f" {fk_dir.name} Start re-annotating {len(img_paths)} images", log_file)
            with tqdm(total=len(img_paths), desc=f"{fk_dir.name} Image Progress", leave=False, ncols=100) as img_pbar:
                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    futures = [executor.submit(annotate_one, p, prompt, model) for p in img_paths.values()]
                    for f in as_completed(futures):
                        page_id, ann = f.result()
                        annotations[page_id] = ann
                        total_reannot += 1
                        img_pbar.update(1)
                        out_path.write_text(json.dumps(annotations, ensure_ascii=False, indent=2), encoding="utf-8")

            # Output clickable absolute path
            folder_path = fk_dir.resolve()
            file_path = out_path.resolve()
            log(f'📄 "{folder_path}" has been saved to "{file_path}"', log_file)

            folder_pbar.update(1)

    log("=" * 50, log_file)
    log(f" Total re-annotated {total_reannot} items", log_file)
