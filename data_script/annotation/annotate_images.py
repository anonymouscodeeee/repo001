import json
from pathlib import Path
from PIL import Image
from concurrent.futures import ThreadPoolExecutor, as_completed
from vendors.openrouter import gpt
from datetime import datetime
from tqdm import tqdm

def log(msg, logfile=None, console=False):
    """Write a log (optional: print to console)"""
    timestamp = datetime.now().strftime("[%Y-%m-%d %H:%M:%S]")
    line = f"{timestamp} {msg}"
    if console:
        print(line, flush=True)
    if logfile:
        with open(logfile, "a", encoding="utf-8") as f:
            f.write(line + "\n")

def annotate_one(img_path, prompt, model, log_file=None, console_log=False):
    """Annotate a single image and log errors"""
    try:
        image = Image.open(img_path)
        res = gpt(prompt, texts_imgs=[image], model=model)
        try:
            return img_path.stem, json.loads(res)
        except Exception:
            return img_path.stem, res
    except Exception as e:
        log(f"❌ Error calling API for {img_path.name}: {e}", log_file, console_log)
        return img_path.stem, {"error": str(e)}

def annotate_images(base_dir: Path, prompt_file: Path, 
                    model="openai/gpt-4o-mini", 
                    output_file="annotations.json", 
                    max_workers=1,
                    log_file="annotate.log",
                    console_log=False,
                    force=False):   # 👈 New parameter

    prompt = Path(prompt_file).read_text(encoding="utf-8").strip()
    filekey_dirs = [d for d in base_dir.iterdir() if d.is_dir()]
    log(f"Found {len(filekey_dirs)} filekey folders", log_file, console_log)

    total_imgs, total_done = 0, 0

    with tqdm(total=len(filekey_dirs), desc="Overall Progress", unit="folder") as folder_bar:
        for fk_dir in filekey_dirs:
            out_path = fk_dir / output_file

            # Read existing annotations
            annotations = {}
            if out_path.exists():
                try:
                    annotations = json.loads(out_path.read_text(encoding="utf-8"))
                except Exception:
                    annotations = {}

            img_paths = sorted(fk_dir.glob("*.png"))
            if not img_paths:
                folder_bar.update(1)
                continue

            if force:
                # Force re-run, annotate all images
                img_paths = img_paths
            else:
                # Default logic: unannotated + with error
                # img_paths = [p for p in img_paths if p.stem not in annotations or "error" in annotations[p.stem]]
                # Re-annotate: unannotated + containing "error" key
                img_paths = [p for p in img_paths if p.stem not in annotations or ("error" in annotations[p.stem])]



            if not img_paths:
                log(f"✅ All images in {fk_dir.name} have been successfully annotated, skipping", log_file, console_log)
                folder_bar.update(1)
                continue

            done_count = 0 if force else sum(1 for v in annotations.values() if "error" not in v)
            total_count = len(img_paths) + (0 if force else done_count)

            log(f" Start processing {fk_dir.name} ({len(img_paths)} images to be annotated)", log_file, console_log)

            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = [executor.submit(annotate_one, p, prompt, model, log_file, console_log) for p in img_paths]

                with tqdm(total=len(img_paths), desc=f"Folder {fk_dir.name}", unit="img") as pbar:
                    for f in as_completed(futures):
                        try:
                            page_id, result = f.result()
                        except Exception as e:
                            log(f"❌ Task exception in {fk_dir.name}: {e}", log_file, console_log)
                            continue

                        annotations[page_id] = result
                        done_count += 1
                        pbar.update(1)

                        percent = done_count / total_count * 100 if total_count else 100
                        log(f"{fk_dir.name}: {done_count}/{total_count} ({percent:.1f}%) annotated", log_file, console_log)

                        out_path.write_text(json.dumps(annotations, ensure_ascii=False, indent=2), encoding="utf-8")

            total_imgs += total_count
            total_done += done_count
            log(f"📄 {fk_dir.name} saved to {out_path}", log_file, console_log)

            folder_bar.update(1)

    if total_imgs > 0:
        log("="*50, log_file, console_log)
        log(f" Total progress: {total_done}/{total_imgs} ({total_done/total_imgs*100:.1f}%) completed", log_file, console_log)

