import json
from pathlib import Path
from urllib.parse import quote
from PIL import Image
import re


# ---------- Path Normalization: Relative & URL Encoding ----------
def to_relative_encoded(path_str: str, root_dir: Path) -> str:
    """
    Converts any path to a relative path to root_dir (if possible), and URL-encodes unsafe characters.
    Rule: Retain '/', '-', '.', '_', others need to be encoded (space→%20, colon→%3A, etc.)
    """
    p = Path(path_str)

    # 1) First get the relative path (if inside root_dir)
    rel: str
    try:
        rel_path = p if not p.is_absolute() else p.resolve().relative_to(root_dir.resolve())
        rel = rel_path.as_posix()
    except Exception:
        # Not inside root_dir or cannot be made relative: fall back to the original POSIX string
        rel = p.as_posix()

    # 2) URL encode (preserving the separator '/', and common safe characters)
    rel_safe = quote(rel, safe="/-._")
    return rel_safe

def clean_json_output(raw: str) -> str:
    """
    Remove markdown code fences and trim extra whitespace from model output.
    """
    raw = re.sub(r"^```(?:json)?\s*", "", raw.strip(), flags=re.IGNORECASE)
    raw = re.sub(r"\s*```$", "", raw)
    return raw.strip()

def parse_output(raw: str):
    """
    Tries to extract and parse JSON or HTML from the model output.
    Compatible with the following cases:
    - Directly returns JSON
    - Wrapped in ```json ... ```
    - Has extra text before and after, as long as it contains { ... } in the middle
    - Returns HTML (```html ... ``` or raw HTML)
    """
    text = raw.strip()

    # 1) Remove markdown code blocks (json/html)
    if text.startswith("```"):
        text = re.sub(r"^```(?:json|html)?", "", text, flags=re.IGNORECASE).strip()
        text = re.sub(r"```$", "", text).strip()
        
    # 2) If it contains "<html" or starts with "<!DOCTYPE html>", extract the complete <html>...</html>
    text_lower = text.lower()
    if text_lower.startswith("<!doctype html") or text_lower.startswith("<html"):
        m = re.search(r"(?is)<html.*?</html>", text)
        if m:
            return {"type": "html", "html": m.group(0).strip()}
        return {"type": "html", "html": text}

    # 3) Try to extract JSON
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        candidate = match.group(0)
        try:
            return json.loads(candidate)
        except Exception:
            raise ValueError(f"Found JSON-like block but failed to parse:\n{candidate[:200]}...")

    # 4) If all else fails, raise an error
    raise ValueError(f"Unable to parse JSON or HTML from output:\n{text[:200]}...")


def load_image(path_or_img: Path):
    if isinstance(path_or_img, Image.Image):
        return path_or_img
    if isinstance(path_or_img, Path) and path_or_img.exists():
        return Image.open(path_or_img).convert("RGBA")
    return None

def remove_empty(obj:json):
    if isinstance(obj, dict):
        cleaned = {}
        for k, v in obj.items():
            cv = remove_empty(v)          # First, recursively clean the sub-items
            # If the sub-item becomes an empty dict/list after cleaning, discard it
            if not (isinstance(cv, (dict, list)) and len(cv) == 0):
                cleaned[k] = cv
        return cleaned
    elif isinstance(obj, list):
        cleaned_list = []
        for v in obj:
            cv = remove_empty(v)          # Recursively clean the elements first
            if not (isinstance(cv, (dict, list)) and len(cv) == 0):
                cleaned_list.append(cv)
        return cleaned_list
    else:
        return obj





