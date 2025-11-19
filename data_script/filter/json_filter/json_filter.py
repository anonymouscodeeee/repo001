import os
import json
from pathlib import Path
from tqdm import tqdm
import argparse

def get_node_bbox_area(node):
    """Calculate the area from the node's absoluteBoundingBox"""
    bbox = node.get('absoluteBoundingBox')
    if bbox and 'width' in bbox and 'height' in bbox:
        return bbox['width'] * bbox['height']
    return 0

def process_filekey(filekey_path, output_dir, aspect_ratio_threshold, min_children_threshold, image_area_threshold):
    """Process a single filekey, filtering pages based on logical rules."""
    filekey_name = filekey_path.name
    json_file = filekey_path / f"{filekey_name}.json"

    if not json_file.exists():
        print(f"Warning: Main JSON file not found in {filekey_path}, skipped.")
        return

    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    retained_pages = []
    removed_pages = []

    canvases = data.get('document', {}).get('children', [])
    for canvas in canvases:
        if canvas.get('type') != 'CANVAS':
            continue
        
        pages = canvas.get('children', [])
        for page in pages:
            # Currently, only top-level FRAMEs are processed as pages
            if page.get('type') != 'FRAME':
                continue

            page_id = page.get('id')
            page_bbox = page.get('absoluteBoundingBox', {})
            page_width = page_bbox.get('width', 0)
            page_height = page_bbox.get('height', 0)
            children = page.get('children', [])
            
            reason = ""

            # Filter rule 1: Page size validity
            if page_width <= 0 or page_height <= 0:
                reason = "Invalid page size"
            
            # Filter rule 2: Extreme aspect ratio
            if not reason:
                min_dim = min(page_width, page_height)
                max_dim = max(page_width, page_height)
                if min_dim == 0 or max_dim / min_dim > aspect_ratio_threshold:
                    reason = f"Aspect ratio ({max_dim / min_dim:.1f}) exceeds threshold {aspect_ratio_threshold}"

            # Filter rule 3: Too little content
            if not reason and len(children) < min_children_threshold:
                reason = f"Number of child nodes ({len(children)}) is less than threshold {min_children_threshold}"

            # Filter rule 4: Single image proportion is too large
            if not reason:
                page_area = page_width * page_height
                for child in children:
                    # Recursively find all image fills
                    nodes_to_check = [child]
                    while nodes_to_check:
                        node = nodes_to_check.pop(0)
                        if 'children' in node:
                            nodes_to_check.extend(node['children'])
                        
                        fills = node.get('fills', [])
                        if any(fill.get('type') == 'IMAGE' for fill in fills):
                            img_area = get_node_bbox_area(node)
                            if img_area / page_area > image_area_threshold:
                                reason = f"Single image area proportion ({(img_area / page_area * 100):.1f}%) exceeds threshold {image_area_threshold*100}%"
                                break # Finding one satisfying image is enough
                    if reason:
                        break

            if reason:
                removed_pages.append({"node_id": page_id, "reason": reason})
            else:
                retained_pages.append({"node_id": page_id})
    
    # Generate summary report
    summary = {
        "file_key": filekey_name,
        "retained_pages_count": len(retained_pages),
        "removed_pages_count": len(removed_pages),
        "retained_node_ids": sorted([p['node_id'] for p in retained_pages]),
        "removed_node_ids_with_reason": sorted(removed_pages, key=lambda x: x['node_id'])
    }

    # Save summary file
    filekey_output_dir = Path(output_dir) / filekey_name
    filekey_output_dir.mkdir(parents=True, exist_ok=True)
    with open(filekey_output_dir / "summary.json", 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)


def main(input_dir, output_dir, aspect_ratio_threshold, min_children_threshold, image_area_threshold):
    """Main function, iterates through all filekey directories and processes them."""
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    if not input_path.is_dir():
        print(f"Error: Input directory '{input_dir}' does not exist!")
        return

    filekey_dirs = [d for d in input_path.iterdir() if d.is_dir()]
    
    print(f"Found {len(filekey_dirs)} filekey directories, starting processing...")
    for dir_path in tqdm(filekey_dirs, desc="Overall JSON Filtering Progress"):
        process_filekey(dir_path, output_path, aspect_ratio_threshold, min_children_threshold, image_area_threshold)
    
    print("\nJSON logic filtering completed!")
    print(f"Filtered results have been saved to: {output_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Filter Figma pages based on JSON metadata.")
    parser.add_argument('--input_dir', type=str, default='output/page_filter/candidate', help='Root directory containing all filekey subdirectories')
    parser.add_argument('--output_dir', type=str, default='output/page_filter/json_filtered', help='Output directory to save filtering results (summary.json)')
    parser.add_argument('--aspect_ratio_threshold', type=float, default=5.0, help='Threshold for extreme aspect ratio (e.g., 5 for 5:1 or 1:5)')
    parser.add_argument('--min_children_threshold', type=int, default=2, help='Minimum number of child nodes required to keep a page')
    parser.add_argument('--image_area_threshold', type=float, default=0.8, help='Discard page if a single image area exceeds this threshold of the page area (e.g., 0.8 for 80%)')
    
    args = parser.parse_args()
    main(args.input_dir, args.output_dir, args.aspect_ratio_threshold, args.min_children_threshold, args.image_area_threshold)