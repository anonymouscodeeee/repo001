import io
import os
import hashlib
import re
import base64
from typing import Optional, Tuple
from PIL import Image, ImageOps


def encode_image_data_url(
    img: Image.Image,
    prefer: str = "PNG",                 # "PNG" | "WEBP" | "JPEG"
    max_width: Optional[int] = 1600,     # Limit max width to avoid unnecessary token overhead
    png_compress_level: int = 6,         # 0-9, the larger the smaller but slower
    jpeg_quality: int = 90,              # 85-92 is relatively stable
    webp_quality: int = 90,              # Quality of lossy WebP
    webp_lossless: bool = False,         # Use lossless WebP when True
    background: Tuple[int, int, int] = (255, 255, 255),
    size_limit_bytes: Optional[int] = None,  # Size threshold, can automatically fall back if exceeded
    fallback_format: str = "WEBP",       # Fallback target when the limit is exceeded: "WEBP" or "JPEG"
) -> Tuple[str, str, int]:
    """
    Normalize and encode an image to a data URL.
    Returns: (data_url, mime, byte_size)

    Steps:
    1) EXIF orientation correction
    2) Scale to max_width (proportionally)
    3) Unify to the target format (prefer)
    4) Optional size threshold fallback (fallback_format)
    """
    # 1) Orientation correction (many mobile screenshots have EXIF rotation)
    img = ImageOps.exif_transpose(img)

    # 2) Limit resolution (a width of 1200~1600 is more suitable for UI scenarios)
    if max_width and img.width > max_width:
        ratio = max_width / img.width
        new_size = (max_width, max(1, int(img.height * ratio)))
        img = img.resize(new_size, Image.LANCZOS)

    def _encode(image: Image.Image, fmt: str) -> Tuple[bytes, str]:
        fmt = fmt.upper()
        buf = io.BytesIO()
        if fmt == "PNG":
            # Try to preserve transparency
            image = image.convert("RGBA") if "A" in image.getbands() else image.convert("RGB")
            image.save(buf, format="PNG", optimize=True, compress_level=png_compress_level)
            return buf.getvalue(), "image/png"
        elif fmt in ("JPG", "JPEG"):
            # JPEG does not support transparency: if there is an alpha channel, fill with a white background (can be changed to a custom color)
            if "A" in image.getbands():
                bg = Image.new("RGB", image.size, background)
                bg.paste(image, mask=image.split()[-1])
                image = bg
            else:
                image = image.convert("RGB")
            image.save(buf, format="JPEG", quality=jpeg_quality, optimize=True, progressive=True)
            return buf.getvalue(), "image/jpeg"
        elif fmt == "WEBP":
            # WebP can be lossless or lossy; in most cases, it is size-friendly
            image = image.convert("RGBA") if "A" in image.getbands() else image.convert("RGB")
            if webp_lossless:
                image.save(buf, format="WEBP", lossless=True, method=6)
            else:
                image.save(buf, format="WEBP", quality=webp_quality, method=6)
            return buf.getvalue(), "image/webp"
        else:
            raise ValueError(f"Unsupported format: {fmt}")

    # 3) Preferred encoding
    data, mime = _encode(img, prefer)

    # 4) If a size threshold is set and exceeded, automatically fall back to a more size-efficient format
    if size_limit_bytes and len(data) > size_limit_bytes and prefer.upper() != fallback_format.upper():
        data, mime = _encode(img, fallback_format)

    b64 = base64.b64encode(data).decode("ascii")
    #data_url = f"data:{mime};base64,{b64}"
    return b64 ##, mime, len(data)

def image2md5(image):
    image_bytes = io.BytesIO()
    image.save(image_bytes, format='PNG')
    image_data = image_bytes.getvalue()
    md5_hash = hashlib.md5(image_data)
    md5_hex = md5_hash.hexdigest()
    return str(md5_hex)
    
def remove_code_markers(code):
    # Use regular expressions to remove code block markers starting with ``` and ending with ```
    cleaned_code = re.sub(r'^```html\s*|\s*```$', '', code, flags=re.MULTILINE)
    return cleaned_code

def crop_image(image, bbox):
    # Get the width and height of the image
    width, height = image.size

    # Calculate the coordinates of the crop area
    left = bbox[0] * width
    top = bbox[1] * height
    right = bbox[2] * width
    bottom = bbox[3] * height

    # Define the crop area
    crop_area = (left, top, right, bottom)

    # Use the crop method to crop the image
    cropped_image = image.crop(crop_area)

    return cropped_image

def assemble_node_list(node_list):
    prompt = ''
    for node in node_list:
        prompt += f"""
## {node['name']}
### bbox
({', '.join([str(x) for x in node['bbox']])})
### html
{node['html']}
"""
    return prompt
