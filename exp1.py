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
import re

from baselines.direct import direct_generation
from vendors.openrouter import GPT,MODELS

def extract_outlen_keys_from_log(log_file_path):
    """
    Extract unique keys from log entries containing context length errors.
    
    Args:
        log_file_path: Path to the log file
        
    Returns:
        Set of unique keys found
    """
    keys = set()
    
    # Pattern to match the error line with the key
    # Looking for: ERROR: Error processing [KEY]: Content generation failed
    # where the error contains "maximum context length"
    error_pattern = re.compile(r'ERROR: Error processing ([A-Za-z0-9_]+): Content generation failed')
    
    try:
        with open(log_file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            
        # Process lines
        for i, line in enumerate(lines):
            # Check if this line contains the error processing message
            if 'ERROR: Error processing' in line and 'Content generation failed' in line:
                # Check if the error is about context length
                # Look at the same line or next few lines for the context length message
                context_found = False
                
                # Check current line
                if "maximum context length" in line:
                    context_found = True
                # Check next few lines (in case the error spans multiple lines)
                elif i + 1 < len(lines):
                    # Check next line for context length error
                    next_line = lines[i + 1]
                    if "maximum context length" in line or "maximum context length" in next_line:
                        context_found = True
                
                if context_found:
                    # Extract the key from the error line
                    match = error_pattern.search(line)
                    if match:
                        key = match.group(1)
                        keys.add(key)
                        
    except FileNotFoundError:
        print(f"Error: File '{log_file_path}' not found.")
        sys.exit(1)
    except Exception as e:
        print(f"Error reading file: {e}")
        sys.exit(1)
    
    return keys


if __name__ == "__main__":
    argparser = argparse.ArgumentParser()
    argparser.add_argument("--model", type=str, choices=list(MODELS.keys()))
    argparser.add_argument("--data_dir", type=str, default="/mnt/onelab0/vision2ui/figma2code_bench/output/experiment1")
    argparser.add_argument("--replace", action="store_true", help="whether to replace existing html files")
    args = argparser.parse_args()
    prefix = f"exp1_{args.model}_{time.strftime('%Y%m%d_%H%M%S')}"
    init_logger(logger, logfile=f"./output/logs/{prefix}.log", consol_level=logging.INFO, file_level=logging.DEBUG)
    
    gpt_func = GPT(MODELS[args.model]["model"], base_url=MODELS[args.model]["base_url"], 
                   max_tokens= None, img_max_width=1024, best_provider=True)
    
    dataset_dir = Path(args.data_dir)
    #dataset_dir = Path("/mnt/onelab0/vision2ui/figma2code_bench/output/testset")
    input_type = "figma_url"  # "figma", "figma_image", "figma_url"
    logger.info(f"Input type: {input_type}")


    logger.info(f"Using model: {args.model}")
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
            data_dir = dataset_dir / file          
            logger.debug(f"Processing file {i+1}/{len(files)}: {file}")
            pbar.set_postfix_str(f"Processing file: {file}")

            html_path = data_dir / f"{args.model}.html"
            if html_path.exists() and not args.replace:
                logger.debug(f"HTML already exists for {file}, skipping.")
                continue
            try:
                html = direct_generation(str(data_dir), gpt_func, input_type=input_type, 
                                         cot=False, 
                                         # claude's maximum allowed image size is 5M for base64
                                         use_small_img = (args.model=='claude_opus_4_1'), 
                                         )
                with open(html_path, "w", encoding="utf-8") as f:
                    f.write(html)
                logger.debug(f"Successfully saved HTML at {html_path}")
            except Exception as e:
                logger.error(f"Error processing {file}: {e}") 
                traceback_str = traceback.format_exc()
                logger.error(f"Traceback: {traceback_str}")

    logger.info("################################################\n Processing completed.\n################################################")
