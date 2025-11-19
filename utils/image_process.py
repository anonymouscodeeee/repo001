from PIL import Image
import io
import base64
import os
from typing import Tuple

def get_root_url(subdir_name: str, get_small:bool = False) -> str:
    # get_small, use the compressed image version, which will be compressed to a base64 encoding of less than 5m (Claude 4.1 requirement)
    # The default version provides a file size of less than 10M (gpt5 requirement)
    # Note that only images in the test set can be indexed
    if get_small:
        prefix = "https://raw.githubusercontent.com/xxx/img_hub/main/figma_small/"
    else:
        prefix = "https://raw.githubusercontent.com/xxx/img_hub/main/figma/"

    return f"{prefix}{subdir_name}.png"

def _base64_size_mb(img_bytes: bytes) -> float:
    """Calculate the size after base64 encoding (MB)"""
    return len(base64.b64encode(img_bytes)) / (1024 * 1024)

def compress_png_to_target(
    input_path: str,
    output_path: str,
    target_base64_mb: float = 5.0,
    min_dimension: int = 512,
    preserve_transparency: bool = True,
    ratio: float = 0.9,           # The ratio of each reduction
    max_iters: int = 50           # Maximum number of iterations to avoid infinite loops
) -> Tuple[bool, str, float]:
    """
    Compress a PNG image to a target base64 size
    """
    try:
        img = Image.open(input_path)
        original_width, original_height = img.size
        print(f"Original dimensions: {original_width}x{original_height}")

        # Handle transparency
        if preserve_transparency:
            if img.mode == "P":
                img = img.convert("RGBA")
            elif img.mode == "LA":
                img = img.convert("RGBA")
        else:
            if img.mode != "RGB":
                if img.mode in ("RGBA", "LA"):
                    bg = Image.new("RGB", img.size, (255, 255, 255))
                    bg.paste(img, mask=img.split()[-1])
                    img = bg
                else:
                    img = img.convert("RGB")

        # Target size
        target_mb = target_base64_mb

        # Try the original image
        buf = io.BytesIO()
        img.save(buf, format="PNG", optimize=True, compress_level=9)
        size_mb = _base64_size_mb(buf.getvalue())
        if size_mb <= target_mb:
            save_png(img, output_path)
            return True, f"Kept original size {original_width}x{original_height}", size_mb

        # Loop to shrink
        cur_img = img
        cur_w, cur_h = original_width, original_height
        for i in range(max_iters):
            new_w = max(int(cur_w * ratio), min_dimension)
            new_h = max(int(cur_h * ratio), min_dimension)
            if new_w == cur_w or new_h == cur_h:
                break  # Cannot shrink further

            cur_img = cur_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            cur_img.save(buf, format="PNG", optimize=True, compress_level=9)
            size_mb = _base64_size_mb(buf.getvalue())

            print(f"Iteration {i+1} scaling: {new_w}x{new_h}, {size_mb:.2f}MB")

            if size_mb <= target_mb:
                save_png(cur_img, output_path)
                return True, f"Compressed to {new_w}x{new_h}", size_mb

            cur_w, cur_h = new_w, new_h

        # Finally, save the current smallest version
        save_png(cur_img, output_path)
        return False, f"Compressed to {cur_w}x{cur_h}, but still exceeds target", size_mb

    except Exception as e:
        return False, f"Error: {str(e)}", 0.0

def save_png(img: Image.Image, output_path: str):
    """Save a PNG image to the specified path"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    img.save(output_path, format="PNG", optimize=True, compress_level=9)
    print(f"PNG image saved to: {output_path}")

