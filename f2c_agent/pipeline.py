import sys,os
if __name__ == "__main__":
    sys.path.append(os.path.abspath('.'))
    os.environ['https_proxy'] = 'http://127.0.0.1:7895'
    os.environ['http_proxy'] = 'http://127.0.0.1:7895'
from PIL import Image
import json
import numpy as np
from pathlib import Path

from vendors.openrouter import GPT, MODELS
from .critic import run_critic
from .refiner import run_refiner
from .ir_to_tailwind import IRtoTailwind
from .figma_to_ir import FigmatoIR

from utils.log import logger,init_logger
from evaluation.visual import crop_nonwhite_border_pil, resize_to_ref,dinov2, mae
from utils.html2shot_sync import html2shot

def calc_visual_score(ref_img: Image.Image, pred_html: Path) -> float:
    pred_img = html2shot(str(pred_html), str(pred_html.with_suffix(".png")),
                         use_viewport=True, viewport={'width': ref_img.width, 'height': ref_img.height})
    
    # Calculate visual similarity score (DINOv2)
    pred_img_aligned = resize_to_ref(pred_img, ref_img.size)
    ref_np = np.array(ref_img.convert("RGB"))
    pred_np = np.array(pred_img.convert("RGB"))
    pred_np_aligned = np.array(pred_img_aligned.convert("RGB"))
    ves = dinov2(ref_np, pred_np, device="cuda")
    mae_px = mae(ref_np, pred_np_aligned)
    return {"ves":ves, "mae": mae_px, "mix": (ves - mae_px) / 2.0}

def process_ref_image(image_path: str, data_dir: Path) -> Image.Image:
    # Preprocess the original design image
    ref_img = Image.open(image_path).convert("RGB")
    # Since it was saved larger, resize it to the size in the json
    json_path = data_dir / "processed_metadata.json"
    with open(json_path, 'r') as f:
        meta_data = json.load(f)        
    bbox = meta_data['document']['absoluteBoundingBox']
    width = int(bbox.get('width', 0))
    height = int(bbox.get('height', 0))
    if width > 0 and height > 0:
        ref_img = ref_img.resize((width, height), Image.Resampling.LANCZOS) 
    # Crop white borders
    ref_img = crop_nonwhite_border_pil(ref_img)
    
    return ref_img

def ReactGeneration(data_dir, backbone_critic, backbone_refiner, max_stpes=5) -> str:
    data_dir = Path(data_dir)
    
    tmp_prefix = "_tmp_"
    metda_json_path = data_dir / "processed_metadata.json"
    ref_image_path = data_dir / "root.png"
    ref_img = process_ref_image(ref_image_path, data_dir)
     
    IRNode_json_path = data_dir / f"{tmp_prefix}ir.json"
    initial_html_path = data_dir / f"{tmp_prefix}rule_convension.html"
    
    # 1. Initial code generation
    alt_nodes = FigmatoIR(str(metda_json_path), str(IRNode_json_path))
    initial_html = IRtoTailwind(alt_nodes, str(initial_html_path))
    initial_score = calc_visual_score(ref_img, initial_html_path)
    logger.info(f"Initial visual score: {initial_score}")
 
    ref_image_key = data_dir.name    
    # # 1.5. Run refiner_safe once for initial safe cleanup
    # logger.debug("Running refiner_safe for initial cleanup...")
    # try:
    #     safe_refined_html = run_refiner_safe(backbone_refiner, initial_html, image_key)
    #     safe_refined_html_path = data_dir / "refined_safe.html"
    #     with open(safe_refined_html_path, "w", encoding="utf-8") as f:
    #         f.write(safe_refined_html)
    #     logger.info(f"Initial safe refinement saved to {safe_refined_html_path}")
        
    #     safe_refined_score = calc_visual_score(ref_img, safe_refined_html_path)
    #     logger.info(f"Visual score after safe refinement: {safe_refined_score}")
        
    #     if safe_refined_html['mix'] >= initial_score['mix']*0.95: # Can't be too bad, otherwise give up
    #         logger.debug(f"Initial safe refinement improved visual score from {initial_score} to {safe_refined_score}, accept.")
    #         html_to_refine = safe_refined_html
    #     else:
    #         html_to_refine = initial_html
    #         logger.debug(f"Initial safe refinement decreased visual score from {initial_score} to {safe_refined_score}, reject.")        

    # except Exception as e:
    #     logger.error(f"Exception during refiner_safe step: {e}")
    #     html_to_refine = initial_html

    html_to_refine = initial_html
    best_score = None
    for step in range(max_stpes):
    
        logger.debug(f"Running critic, step {step} ...")
        try:
            # 2. Critic step
            # First, save the current HTML to a temporary file to take a screenshot
            current_html_path = data_dir / f"{tmp_prefix}current_to_refine.html"
            with open(current_html_path, "w", encoding="utf-8") as f:
                f.write(html_to_refine)

            # Generate the screenshot for the current HTML
            rendered_image = html2shot(str(current_html_path), str(current_html_path.with_suffix(".png")),
            use_viewport=True, viewport={'width': ref_img.width, 'height': ref_img.height})
            
            critique_json = run_critic(
                backbone_critic, 
                html_to_refine, 
                ref_image_key, 
                rendered_image, 
                metrics=["visual"]
            )
            with open(data_dir / f"{tmp_prefix}critique_{step}.json", "w", encoding="utf-8") as f:
                json.dump(critique_json, f, indent=2, ensure_ascii=False)
                
            if critique_json.get("error", None):
                logger.info(f"Critic returned error: {critique_json['error']}, abort refinement.")
                continue
                
            if len(critique_json.get("critique", [])) == 0:
                logger.info(f"Step {step}: No critique found, abort refinement.")
                continue
            
            # 3. Refiner step
            logger.debug("Running refiner...")
            # Note: refiner still only takes one image, the reference design.
            refined_html = run_refiner(backbone_refiner, html_to_refine, ref_image_key, critique_json)
        except Exception as e:  
            logger.error(f"Exception during critic/refiner steps: {e}")
            continue        
        
        refined_html_path = data_dir / f"{tmp_prefix}refined_agent_{step}.html"
        with open(refined_html_path, "w", encoding="utf-8") as f:
            f.write(refined_html)
        
        new_score = calc_visual_score(ref_img, refined_html_path)
        logger.info(f"New visual score {new_score}")
        
        if new_score["mix"] <= initial_score["mix"]*0.90: # Can't be too bad, otherwise give up
            logger.debug(f"Step {step}: Significant decrease in visual score {new_score} <= {initial_score}), absort.")
        else:
            if not best_score or new_score["mix"] > best_score["mix"]:
                logger.debug(f"Step {step}: best visual score tranforms from {best_score} to {new_score}.")
                best_score = new_score        
                html_to_refine = refined_html
                
    logger.info(f"Cleaning up temporary files with prefix '{tmp_prefix}' in {data_dir}...")
    for temp_file in data_dir.glob(f"{tmp_prefix}*"):
        try:
            if temp_file.is_file():
                temp_file.unlink() # Delete file
        except OSError as e:
            logger.error(f"Error deleting file {temp_file}: {e}")

        
    return str(html_to_refine)


if __name__ == "__main__":
    data_dir = Path("agent_workflow/testset4/5UdIcjFHQLIyVVhtadFyDN_9_10")
    init_logger(logger, logfile="agent_workflow/testset4/5UdIcjFHQLIyVVhtadFyDN_9_10/agent_workflow.log")       
    model = "ernie4_5_vl_424b_a47b" 
    backbone_critic = GPT(MODELS[model]["model"], base_url=MODELS[model]["base_url"], best_provider=True, temperature=0.5)
    backbone_refiner = GPT(MODELS[model]["model"], base_url=MODELS[model]["base_url"], best_provider=True, temperature=0)
    html_str = ReactGeneration(data_dir, backbone_critic, backbone_refiner, max_stpes=10)
    with open(data_dir / "agent.html", "w", encoding="utf-8") as f:
        f.write(html_str)
