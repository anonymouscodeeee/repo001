from datetime import datetime
import random
import os,sys
from pathlib import Path
import numpy as np
import torch
from tqdm import tqdm
import traceback
import argparse
import PIL
import re
from .utils_ import extract_text_from_html, html2shot, image2md5, parse_content
from utils.image_process import get_root_url
from typing import List
import json
from PIL import Image

def extract_texts_from_figma(figma_json_path: str):
    texts = []

    # Example of reading a file
    with open(figma_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    def walk(node):
        if isinstance(node, dict):
            if node.get("type") == "TEXT" and "characters" in node:
                texts.append(node["characters"])
            for child in node.get("children", []):
                walk(child)

    walk(data.get("document", {}))
    return texts

def extract_html_block(text: str) -> str:
    """
    Extracts the HTML code block (between <!DOCTYPE html> and </html>) from the given text.
    Automatically removes Markdown code block symbols and extra surrounding characters.
    """
    # First, remove the leading ```html or ``` (possibly with spaces)
    cleaned = re.sub(r"^```(?:html)?\s*", "", text.strip(), flags=re.IGNORECASE | re.MULTILINE)
    # Then, remove the trailing ``` (possibly with spaces, newlines)
    cleaned = re.sub(r"\s*```(?:\s*)$", "", cleaned, flags=re.MULTILINE)

    # Extract content between <!DOCTYPE html> and </html>
    match = re.search(r"(<!DOCTYPE\s+html.*?</html>)", cleaned, flags=re.IGNORECASE | re.DOTALL)
    if match:
        return match.group(1).strip()
    
    # Fallback: if DOCTYPE is not found, return the content after removing code block symbols
    return cleaned.strip()


def direct_prompting(image_path:str, backbone, image_type="url"):
    '''
    {original input image + prompt} -> {output html}
    '''

    ## the prompt 
    direct_prompt = ""
    direct_prompt += "You are an expert web developer who specializes in HTML and CSS.\n"
    direct_prompt += "A user will provide you with a screenshot of a webpage.\n"
    direct_prompt += "You need to return a single html file that uses HTML and CSS to reproduce the given website.\n"
    direct_prompt += "Include all CSS code in the HTML file itself.\n"
    direct_prompt += "If it involves any images, use \"rick.jpg\" as the placeholder.\n"
    direct_prompt += "Some images on the webpage are replaced with a blue rectangle as the placeholder, use \"rick.jpg\" for those as well.\n"
    direct_prompt += "Do not hallucinate any dependencies to external files. You do not need to include JavaScript scripts for dynamic interactions.\n"
    direct_prompt += "Pay attention to things like size, text, position, and color of all the elements, as well as the overall layout.\n"
    direct_prompt += "Respond with the content of the HTML+CSS file:\n"
    
    ## call 
    if not isinstance(image_path, Path):
        image_path = Path(image_path)
    key = image_path.parent.name
    if image_type=="url":
        input_image = get_root_url(key)
    else:
        input_image = Image.open(image_path).convert("RGB")
    html = backbone(direct_prompt,[input_image])
    return parse_content(html)

def text_augmented_prompting(image_path:str, figma_json_path, backbone):
    '''
    {original input image + extracted text + prompt} -> {output html}
    '''
    texts = extract_texts_from_figma(figma_json_path) # Text extracted using Figma JSON
    texts = "\n".join(texts)

    ## the prompt
    text_augmented_prompt = ""
    text_augmented_prompt += "You are an expert web developer who specializes in HTML and CSS.\n"
    text_augmented_prompt += "A user will provide you with a screenshot of a webpage, along with all texts that they want to put on the webpage.\n"
    text_augmented_prompt += "The text elements are:\n" + texts + "\n"
    text_augmented_prompt += "You should generate the correct layout structure for the webpage, and put the texts in the correct places so that the resultant webpage will look the same as the given one.\n"
    text_augmented_prompt += "You need to return a single html file that uses HTML and CSS to reproduce the given website.\n"
    text_augmented_prompt += "Include all CSS code in the HTML file itself.\n"
    text_augmented_prompt += "If it involves any images, use \"rick.jpg\" as the placeholder.\n"
    text_augmented_prompt += "Some images on the webpage are replaced with a blue rectangle as the placeholder, use \"rick.jpg\" for those as well.\n"
    text_augmented_prompt += "Do not hallucinate any dependencies to external files. You do not need to include JavaScript scripts for dynamic interactions.\n"
    text_augmented_prompt += "Pay attention to things like size, text, position, and color of all the elements, as well as the overall layout.\n"
    text_augmented_prompt += "Respond with the content of the HTML+CSS file (directly start with the code, do not add any additional explanation):\n"

    ## call
    if not isinstance(image_path, Path):
        image_path = Path(image_path)
    key = image_path.parent.name
    url = get_root_url(key)
    html = backbone(text_augmented_prompt,[url])

    return parse_content(html)

def visual_revision_prompting(input_image,html_content, orig_image,orig_html, backbone):
    '''
    {input image + initial output image + initial output html + oracle extracted text} -> {revised output html}
    '''

    texts = "\n".join(extract_text_from_html(html_content))

    prompt = ""
    prompt += "You are an expert web developer who specializes in HTML and CSS.\n"
    prompt += "I have an HTML file for implementing a webpage but it has some missing or wrong elements that are different from the original webpage. The current implementation I have is:\n" + orig_html + "\n\n"
    prompt += "I will provide the reference webpage that I want to build as well as the rendered webpage of the current implementation.\n"
    prompt += "I also provide you all the texts that I want to include in the webpage here:\n"
    prompt += "\n".join(texts) + "\n\n"
    prompt += "Please compare the two webpages and refer to the provided text elements to be included, and revise the original HTML implementation to make it look exactly like the reference webpage. Make sure the code is syntactically correct and can render into a well-formed webpage. You can use \"rick.jpg\" as the placeholder image file.\n"
    prompt += "Pay attention to things like size, text, position, and color of all the elements, as well as the overall layout.\n"
    prompt += "Respond directly with the content of the new revised and improved HTML file without any extra explanations:\n"

    text = "the first image is reference webpage,and the second image is current webpage"
    html = backbone(prompt,[text,input_image, orig_image])
    return parse_content(html)





