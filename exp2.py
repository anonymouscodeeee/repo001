import sys,os
sys.path.append(os.path.abspath('.'))
# add proxy settings if needed
# os.environ['https_proxy'] = 'http://127.0.0.1:7895'
# os.environ['http_proxy'] = 'http://127.0.0.1:7895'
from PIL import Image
from pathlib import Path
from tqdm import tqdm
import time
import argparse
from utils.log import logger,init_logger
import logging
import json 
import traceback

from vendors.openrouter import GPT,MODELS
from baselines.design2code.methods import direct_prompting, text_augmented_prompting # image direct, image text-augmented
from baselines.direct import direct_generation # figma direct, figma_image direct
from f2c_agent.pipeline import ReactGeneration

###--------------------- benchmarking methods ------------------------####
### (1) image-based methods
## latecoder is executed separately, so it is omitted here

def image_direct(data_dir: Path, backbone):
    return direct_prompting(str(data_dir / "root.png"), backbone)

def image_text_augmeted(data_dir: Path, backbone):  
    return text_augmented_prompting(str(data_dir / "root.png"),  str(data_dir / "processed_metadata.json"), backbone)

def figma_image_agent(data_dir: Path, backbone_critic, backbone_refiner):
    """
    Figma + Image + Agent-based method
    """
    return ReactGeneration(str(data_dir), backbone_critic, backbone_refiner, max_stpes=10)


### (2) metadata-based methods
## FigmatoCode is executed separately using a plugin, so it is omitted here
## Use the direct_generation interface, with input_type="figma"
def metadata_direct(data_dir: Path, backbone):
    return direct_generation(str(data_dir), backbone, input_type="figma", cot=False)

### (3) metadata+image-based methods
## direct, already included in experiment 1
## Agent-based method

METHODS = [
    ("image_direct", image_direct),
    ("image_text_augmeted", image_text_augmeted),
    ("figma_direct", metadata_direct),
    ("figma_image_agent", figma_image_agent),
]

###--------------------- benchmarking methods ------------------------####
if __name__ == "__main__":
    argparser = argparse.ArgumentParser()
    argparser.add_argument("--data_dir", type=str, default="")
    argparser.add_argument("--replace", action="store_true", help="whether to replace existing html files")
    argparser.add_argument("--method", type=int, choices=[0,1,2,3], help="0: image_direct; 1: image_text_augmeted; 2: figma_direct, 3: figma_image_agent")
    args = argparser.parse_args()
    
    model_name = "ernie4_5_vl_424b_a47b"
    
    logfile = Path(f"./output/logs/exp2_{METHODS[args.method][0]}_{model_name}_{time.strftime('%Y%m%d_%H%M%S')}.log")
    if not logfile.parent.exists():
        logfile.parent.mkdir(parents=True, exist_ok=True)
    
    init_logger(logger, logfile=logfile, consol_level=logging.DEBUG, file_level=logging.DEBUG)
    
    gpt_func = GPT(MODELS[model_name]["model"], base_url=MODELS[model_name]["base_url"], 
                   max_tokens= None, img_max_width=1024, best_provider=True)
    if args.method == 3:
        gpt_func_critic = GPT(MODELS[model_name]["model"], base_url=MODELS[model_name]["base_url"], 
                       max_tokens= None, img_max_width=1024, best_provider=True, temperature=0.5)
        gpt_func = {"backbone_critic": gpt_func_critic, "backbone_refiner": gpt_func}
    else:
        gpt_func = {"backbone": gpt_func}
    
    dataset_dir = Path(args.data_dir)

    logger.info(f"Using model: {model_name}")
    logger.info(f"Dataset directory: {dataset_dir}")
    if not dataset_dir.exists():
        logger.error(f"Dataset directory {dataset_dir} does not exist.")
        sys.exit(1)
    
   
    files = []
    for f in os.listdir(dataset_dir):
        data_dir = dataset_dir / f
        if not data_dir.is_dir():
            continue
        files.append(f)
        
    logger.info(f"Found {len(files)} files in the dataset directory.")
    with tqdm(files) as pbar:
        for i, file in enumerate(pbar):
            logger.debug(f"Processing file {i+1}/{len(files)}: {file}")
            pbar.set_postfix_str(f"Processing file: {file}")
            data_dir = dataset_dir / file
            html_path = data_dir / f"{METHODS[args.method][0]}.html"
            if html_path.exists() and not args.replace:
                logger.debug(f"HTML already exists for {file}, skipping.")
                continue
            try:
                html = METHODS[args.method][1](data_dir, **gpt_func)
                with open(html_path, "w", encoding="utf-8") as f:
                    f.write(html)
                logger.debug(f"Successfully saved HTML at {html_path}")
            except Exception as e:
                logger.error(f"Error processing {file}: {e}") 
                traceback_str = traceback.format_exc()
                logger.error(f"Traceback: {traceback_str}")

    logger.info("Processing completed.")

