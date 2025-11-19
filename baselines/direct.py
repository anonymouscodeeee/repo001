import json
import re
from pathlib import Path
from .utils import remove_empty, load_image, parse_output
import json
from utils.image_process import get_root_url

def build_system_prompt_json(input_type,cot: bool = False) -> str:
    """_summary_

    Args:
        input_type (_type_): , [figma, figma_image]
        cot (bool, optional): _description_. Defaults to False.

    Returns:
        str: _description_
    """
    if input_type == "figma":
        return json.dumps({
            "task": (
                "Generate a complete HTML document using Tailwind CSS classes from the provided Figma JSON. "
                "Adjust the generation strategy according to the preprocessing_notes in inputs_contract. "
                "Implementation should ensure that the code not only reproduces the design draft visually, but also enhances responsiveness and maintainability. "
                "Figma JSON is the primary source for layout, spacing, sizing, colors, typography, borders, radii, "
                "shadows/effects and asset bindings."
            ),
            "inputs_contract": {
                "contains": [
                    "figma_json (JSON)"
                ],
                "preprocessing_notes": [
                "The provided Figma JSON is preprocessed.",
                "Originally, Figma JSON used imageRef as opaque IDs (e.g. '347ba7a7c57adabed33deffd9e936c9b285f611e').",
                "We have downloaded these images and replaced imageRef with the actual local relative path (e.g. 'assets/foo.png', 'assets/bar.svg').",
                "Some vectors were merged and exported as local SVG files. A Rectangle node was created to hold each exported SVG, and the local file path is written into its imageRef.",
                "Unnecessary properties have been removed to simplify the JSON."
                ]
            },
            "output": {
                "format": "html_only (valid HTML document with no extra text before or after).",
                "example": "<!DOCTYPE html>\n<html lang=\"en\">\n<head> ... </head>\n<body> ... </body>\n</html>",
                "requirements": [
                    "Return ONLY the complete HTML document.",
                    "Do not wrap the output in JSON or any other structure.",
                    "The HTML must use Tailwind CSS classes and preserve visual fidelity of the design."
                ]},
            "constraints": [
                "IMAGE ASSET BINDING — MANDATORY: For every visible node whose fills include an IMAGE with a non-empty, case-sensitive 'imageRef' value (already a local relative path), you MUST render that exact asset path in the HTML. This is a hard requirement.",
                "ALLOWED RENDERING FOR imageRef: Prefer <img src=\"{imageRef}\"> for placed/raster/SVG assets. Use CSS background-image only when the design explicitly uses the image as a background fill. When using Tailwind arbitrary values, escape properly: bg-[url('assets/foo.png')].",
                "DO NOT ALTER PATHS (SEMANTICS)",
                "NO HALLUCINATED ASSETS",
                "No external URLs except Tailwind CDN.",
            ],
        }, ensure_ascii=False)
    elif input_type in ["figma_image", "figma_url"]:
        return json.dumps({
            "task": (
                "Generate a complete HTML document using Tailwind CSS from the provided preprocessed Figma JSON and page screenshot. "
                "Adjust the generation strategy according to the preprocessing_notes in inputs_contract. "
                "The output must preserve the visual fidelity of the design while improving responsiveness and maintainability. "
                "The Figma JSON is the authoritative source for layout, spacing, sizing, colors, typography, borders, radii, "
                "shadows/effects, and asset bindings. "
                "The screenshot is only a secondary reference to resolve ambiguities or fill in missing details, and must never override explicit JSON values."
            ),
            "inputs_contract": {
                "contains": [
                    "figma_json (JSON)",
                    "page_screenshot (image)"
                ],
                "preprocessing_notes": [
                    "The provided Figma JSON is preprocessed.",
                    "Originally, Figma JSON imageRef values were opaque IDs (e.g. '347ba7a7c57adabed33deffd9e936c9b285f611e').",
                    "These have been replaced with actual local relative paths (e.g. 'assets/foo.png', 'assets/bar.svg').",
                    "Some vectors were merged and exported as local SVG files. Rectangle nodes were created to hold these SVGs, with their file paths written into imageRef.",
                    "Unnecessary properties have been removed to simplify the JSON."
                ]
            },
            "output": {
                "format": "html_only (valid HTML document with no extra text before or after).",
                "example": "<!DOCTYPE html>\n<html lang=\"en\">\n<head> ... </head>\n<body> ... </body>\n</html>",
                "requirements": [
                    "Return ONLY the complete HTML document.",
                    "Do not wrap the output in JSON or any other structure.",
                    "The HTML must use Tailwind CSS classes and preserve visual fidelity of the design."
                ]},
            "constraints": [
                "IMAGE ASSET BINDING — MANDATORY: For every visible node whose fills include an IMAGE with a non-empty, case-sensitive 'imageRef' value (already a local relative path), you MUST render that exact asset path in the HTML. This is a hard requirement.",
                "ALLOWED RENDERING FOR imageRef: Prefer <img src=\"{imageRef}\"> for placed/raster/SVG assets. Use CSS background-image only when the design explicitly uses the image as a background fill. When using Tailwind arbitrary values, escape properly: bg-[url('assets/foo.png')].",
                "DO NOT ALTER PATHS (SEMANTICS)",
                "NO HALLUCINATED ASSETS",
                "No external URLs except Tailwind CDN.",
            ],

        }, ensure_ascii=False)


def build_user_contents(data_dir: str, input_type: str, use_small_img, ablation_func = None) -> list:
    """_summary_

    Args:
        data_dir (str): _description_
        input_type (str): _description_ [figma, fimga_image, figma_url]

    Returns:
        list: _description_
    """
    assert input_type in ["figma", "figma_image", "figma_url"]
    data_dir = Path(data_dir)  # Note: you will pass an absolute path
    page_image = data_dir / "root.png"
    figma_json_path = data_dir / "processed_metadata.json"


    texts_imgs = []

    # 1) Overview
    overview = {
        "input_overview": {
            "description": "The following parts are provided in this exact order.",
            "order": [
                {"part_1": "figma_json", "type": "json", "purpose": "Structured design data from Figma"},
                {"part_2": "page_screenshot", "type": "image", "purpose": "Visual reference for the layout and content"} if input_type in ["figma_image", "figma_url"] else None

            ],
            # "notes": [
            #     "All asset paths are relative to the current HTML file location.",
            #     "Paths may include URL-encoding for unsafe characters (e.g., spaces -> %20, colon -> %3A). Do not alter them.",
            #     "Ignore fields like: description / desc / comment / comments."
            # ]
        }
    }
    texts_imgs.append(json.dumps(overview, ensure_ascii=False))

    # 1) Figma JSON
    # dumps into a compact format (no extra newlines and spaces)
    with open(figma_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        data = remove_empty(data)   # remove empty fields
        if ablation_func:
            data = ablation_func(data)
            with open(figma_json_path.with_name(f"{ablation_func.__name__}.json"), "w", encoding="utf-8") as f2:
                json.dump(data, f2, indent=2, ensure_ascii=False)
        
        json_str = json.dumps(data, ensure_ascii=False, separators=(",", ":")) # remove extra spaces and newlines to save tokens
        
    texts_imgs.append("## PART 1: FIGMA JSON (entire file, plain JSON)")
    texts_imgs.append(json_str)
    
    # 2) Page screenshot (optional)
    if input_type == "figma_image":
        img = load_image(page_image)
        if img:
            texts_imgs.append("## PART 2: PAGE SCREENSHOT")
            texts_imgs.append(img)
    elif input_type == "figma_url":
        key = data_dir.name
        texts_imgs.append("## PART 2: PAGE SCREENSHOT")
        texts_imgs.append(get_root_url(key, use_small_img))


    return texts_imgs

def direct_generation(data_dir: str, backbone, input_type:str, cot: bool = False, use_small_img = False, ablation_func = None) -> dict:
    """_summary_

    Args:
        data_dir (str): data directory containing "root.png" and "processed_metadata.json"
        backbone (_type_): the gpt function or similar interface
        input_type (str): string, [figma, figma_image, figma_url]
        cot (bool, optional):  Whether to use chain-of-thought prompting. Defaults to False
        img_max_width (int, optional):  Maximum width for image inputs, automaticly compress the image if the size exceeds the max width. 
        Defaults to 1800.

    Raises:
        RuntimeError: raised if the model output is not valid JSON or missing required fields.

    Returns:
        dict: resulting HTML string
    """
    system_prompt_json = build_system_prompt_json(input_type,cot)
    user_payload = build_user_contents(data_dir, input_type, use_small_img, ablation_func=ablation_func)

    raw = backbone(prompt=system_prompt_json, texts_imgs=user_payload)

    try:
        result = parse_output(raw)
    except Exception as e:
        raise RuntimeError(f"Model did not return valid output. Got: {raw}") from e


    # You previously returned an HTML string; if you want to keep the JSON, return result
    return result["html"]
