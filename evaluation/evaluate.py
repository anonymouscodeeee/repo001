
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys, os
sys.path.append(os.path.abspath('.'))
os.environ['https_proxy'] = 'http://127.0.0.1:7895'
os.environ['http_proxy'] = 'http://127.0.0.1:7895'

import argparse
from pathlib import Path
from typing import Dict, Any, List
import numpy as np
import pandas as pd
from PIL import Image
import torch
import tqdm
import json

import visual
import quality
from utils.html2shot_sync import html2shot
from utils.log import logger, init_logger
init_logger(logger, logfile = "./output/logs/evaluate.log")


def render_html_to_image(html_path: str, view_width, view_height) -> Image.Image:
    img = html2shot(html_file_path=html_path, use_viewport=True, viewport={'width': view_width, 'height': view_height})
    if not isinstance(img, Image.Image):
        raise TypeError("html2shot must return a PIL.Image.Image")
    return img.convert("RGB")


def compute_visual_metrics(ref_img: Image.Image, pred_img: Image.Image, device: str = "auto", lpips_size: int = 256) -> Dict[str, Any]:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # The reference image is already cropped; the predicted image is aligned by scaling and padding to match the reference image size.
    pred_img_aligned = visual.resize_to_ref(pred_img, ref_img.size)

    ref_np = np.array(ref_img.convert("RGB"))
    pred_np = np.array(pred_img.convert("RGB"))
    pred_np_aligned = np.array(pred_img_aligned.convert("RGB"))

    metrics = {}
    metrics["PSNR"] = visual.psnr(ref_np, pred_np_aligned)
    metrics["SSIM"] = visual.ssim(ref_np, pred_np_aligned)
    metrics["LPIPS"] = visual.compute_lpips(ref_np, pred_np_aligned, size=lpips_size, device=device)
    metrics["MAE_px"] = visual.mae(ref_np, pred_np_aligned)
    metrics["MSE_px"] = visual.mse(ref_np, pred_np_aligned)
    try:
        metrics["CLIP"] = visual.clip_sim(ref_img, pred_img, device=device)
    except Exception:
        metrics["CLIP"] = np.nan
    try:
        metrics["MAE_embed"] = visual.vit_mae(ref_np, pred_np, device=device)
    except Exception:
        metrics["MAE_embed"] = np.nan
    try:
        metrics["DINOv2"] = visual.dinov2(ref_np, pred_np, device=device)
    except Exception:
        metrics["DINOv2"] = np.nan
    return metrics


def _flatten_quality_metrics(qres: Dict[str, Any]) -> Dict[str, Any]:
    flat: Dict[str, Any] = {}
    if not isinstance(qres, dict):
        return flat

    resp = qres.get("responsiveness")
    if isinstance(resp, dict):
        for k, v in resp.items():
            flat[f"RESP_{k}"] = v

    maint = qres.get("maintainability")
    if isinstance(maint, dict):
        for k, v in maint.items():
            flat[f"MAINT_{k}"] = v

    # Legacy fallback: copy numeric/bool keys with heuristic prefix
    if not flat:
        for k, v in qres.items():
            if isinstance(v, (int, float, bool)):
                name = k.lower()
                if any(x in name for x in ["unit","breakpoint","flex","grid","absolute","fixed","viewport","responsive","container"]):
                    flat[f"RESP_{k}"] = v
                elif any(x in name for x in ["semantic","dom","inline","duplicate","class","selector","arbitrary"]):
                    flat[f"MAINT_{k}"] = v
    return flat


def compute_html_quality(html_path: str) -> Dict[str, Any]:
    res = quality.analyze(Path(html_path))
    if not isinstance(res, dict):
        return {}
    return _flatten_quality_metrics(res)



def iter_html_files(folder: Path) -> List[Path]:
    return sorted([p for p in folder.glob("*.html") if p.is_file()])


def evaluate_folder(root: Path, device: str = "auto", lpips_size: int = 256) -> pd.DataFrame:
    rows = []
    for sub in tqdm.tqdm(sorted([d for d in root.iterdir() if d.is_dir()])):
        ref = sub / "root.png"
        if not ref.exists():
            continue

        # Preprocess the original design image
        ref_img = Image.open(ref).convert("RGB")
        # Since it was saved larger, resize it to the size in the json
        json_path = sub / "processed_metadata.json"
        with open(json_path, 'r') as f:
            meta_data = json.load(f)        
        bbox = meta_data['document']['absoluteBoundingBox']
        width = int(bbox.get('width', 0))
        height = int(bbox.get('height', 0))
        if width > 0 and height > 0:
            ref_img = ref_img.resize((width, height), Image.Resampling.LANCZOS) 
        # Crop white borders
        ref_img = visual.crop_nonwhite_border_pil(ref_img)

        for html in iter_html_files(sub):
            tqdm.tqdm.write(f"Evaluating {html} ...")
            result_name = html.stem

            pred_img = render_html_to_image(str(html), width, height).convert("RGB")
            pred_img = visual.crop_nonwhite_border_pil(pred_img)

            vis_metrics = compute_visual_metrics(ref_img, pred_img, device=device, lpips_size=lpips_size)
            q_metrics = compute_html_quality(str(html))

            row = {"folder": sub.name, "result_name": result_name}
            row.update(vis_metrics)
            row.update(q_metrics)  # already prefixed
            rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    key_cols = ["folder", "result_name"]
    vis_cols = ["PSNR", "SSIM", "LPIPS", "MAE_px", "MSE_px", "CLIP", "MAE_embed", "DINOv2"]
    resp_cols = sorted([c for c in df.columns if c.startswith("RESP_")])
    maint_cols = sorted([c for c in df.columns if c.startswith("MAINT_")])
    ordered_cols = key_cols + [c for c in vis_cols if c in df.columns] + resp_cols + maint_cols
    return df[ordered_cols]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--csv-name", default="results.csv")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--lpips-size", type=int, default=256)
    args = parser.parse_args()

    root = Path(args.input)
    df = evaluate_folder(root, device=args.device, lpips_size=args.lpips_size)
    out_csv = root / args.csv_name
    if not df.empty:
        df.to_csv(out_csv, index=False, encoding="utf-8-sig")
        print(f"Written to {out_csv}")
    else:
        print("No eligible evaluation results found")


if __name__ == "__main__":
    main()
