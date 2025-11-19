"""
# Figma-to-Code Ablation Study

This document outlines the design of an ablation study to evaluate the importance of different information components in Figma metadata for UI code generation.

## 1. Study Objective

The core question of this study is:
**"Which information in Figma metadata is most critical for generating high-quality front-end code?"**

By systematically removing (ablating) specific parts of the input metadata and observing the degradation of the model's output (e.g., visual similarity score), we can quantify the value of the removed information.

## 2. Experimental Design

We have designed five core ablation experimental groups, corresponding to the fundamental dimensions of design information. All groups will be compared against a "baseline group" that includes complete information.

| Experiment Group       | Information Removed                        | Core Validation Question                                     |
| :--------------------- | :----------------------------------------- | :----------------------------------------------------------- |
| **Baseline (Control)** | (None)                                     | What is the model's best performance?                        |
| **A: Layout Ablation** | **Geometric Layout** (`x`, `y`, `width`, `height`) | Can the model reconstruct the layout from pixels alone?      |
| **B: Style Ablation**  | **All Styles** (color, font, effects, etc.)| Can the model "copy" visual styles correctly from the image? |
| **C: Image Ref Ablation**| **Image References** (`image ref`)         | Is `image ref` crucial for generating image content?         |
| **D: Structure Ablation**| **Node Nesting Structure** (parent-child)  | How important is the DOM hierarchy for layout implementation?|
| **E: Text Ablation**   | **Text Content** (`characters`, etc.)      | Does removing text semantics affect layout/style generation? |

## 3. `process.py` Script

To implement these experiments, we created the `process.py` script.

### Functionality

The script takes a raw Figma metadata JSON file as input and generates a processed, information-ablated JSON file for each of the five experimental groups (A, B, C, D, E).

### Usage

Run the script from the command line, passing the path to the target JSON file:

```bash
python ablation/process.py /path/to/your/figma_file.json
```

### Output

For an input file named `example.json`, the script will generate five new files in the same directory:

- `example.ablate_geometry.json` (geometry info removed)
- `example.ablate_style.json` (style info removed)
- `example.ablate_image_refs.json` (image references removed)
- `example.ablate_structure.json` (node structure flattened)
- `example.ablate_text.json` (text content removed)

These generated files will serve as input for subsequent model training or inference to complete the ablation study.
"""

import json
import os
import argparse
import copy
from collections import Counter

def get_root_node(data: dict):
    """
    Gets the traversable root node.
    Compatible with common structures like direct node objects or top-level wrappers in Figma JSON.
    """
    if isinstance(data, dict):
        # Common top-level keys in Figma API responses
        for key in ("document", "node"):
            if key in data and isinstance(data[key], dict) and "children" in data[key]:
                return data[key]
    return data


def traverse_node(node, ablation_func):
    """
    Recursively traverses the node tree and applies a specified ablation function to each node.

    Args:
        node (dict): The current node.
        ablation_func (function): The ablation function to apply to each node.
    """
    if not isinstance(node, dict):
        return

    # Apply the ablation function to the current node
    ablation_func(node)

    # Recursively traverse child nodes
    if 'children' in node and node['children']:
        for child in node['children']:
            traverse_node(child, ablation_func)

def ablate_geometry(data):
    """
    Removes geometric information (e.g., x, y, width, height) from all nodes.
    """
    data_copy = copy.deepcopy(data)
    
    geom_keys = {
        'x', 'y', 'width', 'height',
        'absoluteBoundingBox', 'absoluteRenderBounds',
        'absoluteTransform', 'relativeTransform', 'rotation'
    }

    def prune_geometry(obj):
        """Recursively removes geometry fields and cleans up references in `overriddenFields`."""
        if isinstance(obj, dict):
            # Remove geometry keys
            for k in list(obj.keys()):
                if k in geom_keys:
                    del obj[k]
            # Clean up references in overrides
            ovs = obj.get('overrides')
            if isinstance(ovs, list):
                for ov in ovs:
                    if isinstance(ov, dict) and isinstance(ov.get('overriddenFields'), list):
                        ov['overriddenFields'] = [s for s in ov['overriddenFields'] if s not in geom_keys]
            # Recurse into child structures
            for v in obj.values():
                if isinstance(v, (dict, list)):
                    prune_geometry(v)
        elif isinstance(obj, list):
            for it in obj:
                prune_geometry(it)

    # Recursively clean the entire JSON to avoid residual geometry info
    prune_geometry(data_copy)
    # Count and print the number of remaining geometry keys
    stats = count_keys_recursive(data_copy, geom_keys)
    print(f"[ablate_geometry] Remaining geometry keys: {stats}")
    return data_copy

def ablate_style(data):
    """
    Removes style information from all nodes.
    """
    data_copy = copy.deepcopy(data)
    # Defines a broad set of style-related keys, excluding layout geometry
    style_keys = {
        'fills', 'strokes', 'strokeWeight', 'strokeAlign', 'cornerRadius',
        'rectangleCornerRadii', 'effects', 'fontName', 'fontSize', 'fontWeight',
        'letterSpacing', 'lineHeight', 'textAlignHorizontal', 'textAlignVertical',
        'textAutoResize', 'textCase', 'textDecoration',
        # Container or additional styles
        'style', 'styles', 'opacity', 'blendMode', 'cornerSmoothing',
        # Background-related
        'background', 'backgroundColor',
        # Additional text and paragraph styles
        'paragraphSpacing', 'paragraphIndent', 'fontFamily', 'fontPostScriptName', 'lineHeightPx',
        # Grid and stroke supplements
        'layoutGrids', 'gridStyleId', 'strokeCap', 'strokesCap', 'strokeJoin', 'strokeMiterAngle', 'strokeDashes',
        # Override tables
        'characterStyleOverrides', 'styleOverrideTable', 'fillOverrideTable',
    }
    
    def prune_styles(obj):
        """Recursively removes style-related fields, including those in nested structures."""
        if isinstance(obj, dict):
            # Remove style keys and style reference IDs from the current level
            for key in list(obj.keys()):
                if key in style_keys:
                    del obj[key]
                    continue
                # Remove style references ending with 'StyleId' (e.g., fillStyleId)
                if key == 'styleId' or (isinstance(key, str) and key.endswith('StyleId')):
                    del obj[key]
                    continue
            # Recurse into child structures
            for v in obj.values():
                if isinstance(v, (dict, list)):
                    prune_styles(v)
        elif isinstance(obj, list):
            for it in obj:
                prune_styles(it)

    # Recursively clean the entire JSON to remove style keys from all areas
    prune_styles(data_copy)
    # Count and print the number of remaining style keys
    stats = count_keys_recursive(data_copy, style_keys)
    print(f"[ablate_style] Remaining style keys: {stats}")
    return data_copy

def ablate_image_refs(data):
    """
    Removes all image references (e.g., imageRef) from nodes.
    """
    data_copy = copy.deepcopy(data)

    # Common keys for image references, which may vary across data sources
    image_keys = {
        'imageRef', 'gifRef', 'imageHash', 'imageURL', 'imageUrl', 'previewImage', 'images'
    }

    def prune_image_refs(obj):
        """Recursively removes image references, including IMAGE fills and `imageRef` keys."""
        if isinstance(obj, dict):
            # Directly remove known image keys
            for key in list(obj.keys()):
                if key in image_keys:
                    del obj[key]
            # Filter out IMAGE items from paint lists (fills, background, strokes)
            if isinstance(obj.get('fills'), list):
                obj['fills'] = [fill for fill in obj['fills'] if not (isinstance(fill, dict) and fill.get('type') == 'IMAGE')]
            if isinstance(obj.get('background'), list):
                obj['background'] = [bg for bg in obj['background'] if not (isinstance(bg, dict) and bg.get('type') == 'IMAGE')]
            if isinstance(obj.get('strokes'), list):
                obj['strokes'] = [st for st in obj['strokes'] if not (isinstance(st, dict) and st.get('type') == 'IMAGE')]
            # Filter image fills from override tables (e.g., fillOverrideTable)
            if isinstance(obj.get('fillOverrideTable'), dict):
                fot = obj['fillOverrideTable']
                for k, v in list(fot.items()):
                    if isinstance(v, list):
                        fot[k] = [fill for fill in v if not (isinstance(fill, dict) and fill.get('type') == 'IMAGE')]
            # Recurse into child structures
            for v in obj.values():
                if isinstance(v, (dict, list)):
                    prune_image_refs(v)
        elif isinstance(obj, list):
            for it in obj:
                prune_image_refs(it)

    # Recursively clean the entire JSON to remove image references from all areas
    prune_image_refs(data_copy)
    # Count and print the number of remaining image reference keys
    stats = count_keys_recursive(data_copy, image_keys)
    print(f"[ablate_image_refs] Remaining image-ref keys: {stats}")
    return data_copy

def ablate_structure(data):
    """
    Flattens the node tree structure using a "collect-then-rebuild" strategy.
    1. Recursively traverse the JSON to collect all unique nodes (by ID) into a map.
    2. Rebuild a completely flat list of nodes from the collected map.
    3. Forcibly clear the `children` property of all nodes in this new list.
    4. Replace the root node's `children` with this flattened list.
    """
    data_copy = copy.deepcopy(data)
    root = get_root_node(data_copy)
    if not isinstance(root, dict):
        print("[ablate_structure] Warning: Not a valid root node to operate on.")
        return data_copy

    all_nodes_map = {}

    def collect_nodes_recursively(obj):
        """Collects all node objects by ID into `all_nodes_map` without modification."""
        if isinstance(obj, dict):
            if 'id' in obj and 'type' in obj:
                if obj['id'] not in all_nodes_map:
                    all_nodes_map[obj['id']] = obj
            
            for value in obj.values():
                collect_nodes_recursively(value)

        elif isinstance(obj, list):
            for item in obj:
                collect_nodes_recursively(item)

    # Start collecting nodes from the entire JSON data (including document, components, etc.)
    collect_nodes_recursively(data_copy)

    # --- Rebuild Phase ---
    
    # 1. Extract all unique node objects from the collected map.
    #    Exclude the root node itself, as it cannot be its own child.
    flattened_list = [node for node_id, node in all_nodes_map.items() if node_id != root.get('id')]

    # 2. Forcibly clear the `children` list of all nodes.
    for node in flattened_list:
        if isinstance(node, dict):
            node['children'] = []

    # 3. Replace the root node's `children` with the completely flattened list.
    root['children'] = flattened_list
    
    # (Statistics calculation remains unchanged)
    def compute_children_depth_and_nonroot(o, is_root=True, depth=0):
        max_depth = depth
        nonroot_holders = 0
        if isinstance(o, dict):
            ch = o.get('children')
            if isinstance(ch, list) and ch:
                if is_root:
                    max_depth = max(max_depth, depth + 1)
                else:
                    nonroot_holders += 1
                    max_depth = max(max_depth, depth + 1)
                for c in ch:
                    d, n = compute_children_depth_and_nonroot(c, is_root=False, depth=depth + 1)
                    max_depth = max(max_depth, d)
                    nonroot_holders += n
        elif isinstance(o, list):
            for it in o:
                d, n = compute_children_depth_and_nonroot(it, is_root=is_root, depth=depth)
                max_depth = max(max_depth, d)
                nonroot_holders += n
        return max_depth, nonroot_holders

    max_depth, nonroot_holders = compute_children_depth_and_nonroot(root, is_root=True, depth=0)
    root_children = root.get('children') if isinstance(root, dict) else []
    root_children_count = len(root_children) if isinstance(root_children, list) else 0
    seen_ids = set()
    duplicate_child_ids = 0
    if isinstance(root_children, list):
        for n in root_children:
            if isinstance(n, dict) and 'id' in n:
                nid = n['id']
                if nid in seen_ids:
                    duplicate_child_ids += 1
                else:
                    seen_ids.add(nid)
    print(
        f"[ablate_structure] Flatten summary: "
        f"{{'root_children': {root_children_count}, "
        f"'nonroot_children_holders': {nonroot_holders}, "
        f"'max_children_depth': {max_depth}, "
        f"'duplicate_child_ids': {duplicate_child_ids}}}"
    )
    return data_copy

def ablate_text(data):
    """
    Removes text content information:
    - Deletes `characters` field from all nodes.
    - For `TEXT` nodes:
        - Deletes optional `text` field.
        - Anonymizes the `name` field to "TEXT" to prevent semantic leakage.
    - Cleans text-related field names from `overrides.overriddenFields`.

    Note: This ablation aims to preserve structure and style while removing only semantic text.
    """
    data_copy = copy.deepcopy(data)

    text_value_keys = {'characters'}
    text_optional_keys = {'text'}

    def prune_text(obj):
        if isinstance(obj, dict):
            node_type = obj.get('type')
            # Remove common text content keys
            for k in list(obj.keys()):
                if k in text_value_keys:
                    # Directly delete keys like 'characters'
                    del obj[k]
                    continue
                # Delete 'text' field only on TEXT nodes
                if node_type == 'TEXT' and k in text_optional_keys:
                    del obj[k]
                    continue
            # Anonymize TEXT node names to prevent leakage via name
            if node_type == 'TEXT' and 'name' in obj and isinstance(obj['name'], str):
                obj['name'] = 'TEXT'

            # Clear TEXT-type values in componentProperties (set to empty string to preserve structure)
            if 'componentProperties' in obj and isinstance(obj['componentProperties'], dict):
                for ck, cv in obj['componentProperties'].items():
                    if isinstance(cv, dict) and cv.get('type') == 'TEXT' and 'value' in cv:
                        cv['value'] = ""

            # Clean up references to text fields in overrides
            ovs = obj.get('overrides')
            if isinstance(ovs, list):
                for ov in ovs:
                    if isinstance(ov, dict) and isinstance(ov.get('overriddenFields'), list):
                        ov['overriddenFields'] = [s for s in ov['overriddenFields'] if s not in (text_value_keys | text_optional_keys)]

            # Recurse
            for v in obj.values():
                if isinstance(v, (dict, list)):
                    prune_text(v)
        elif isinstance(obj, list):
            for it in obj:
                prune_text(it)

    prune_text(data_copy)

    # Statistics: Count remaining text content keys context-sensitively.
    # - Global count of 'characters'.
    # - 'text' key on TEXT nodes (excluding style contexts like styles.text).
    # - Non-empty TEXT values in componentProperties.

    # 1) Global 'characters' count
    char_stats = count_keys_recursive(data_copy, {'characters'})

    # 2) 'text' key count on TEXT nodes
    def count_text_on_text_nodes(obj):
        cnt = 0
        def walk(o, parent_type=None, parent_key=None):
            nonlocal cnt
            if isinstance(o, dict):
                node_type = o.get('type', parent_type)
                for k, v in o.items():
                    # Count 'text' key only if the node type is TEXT and parent is not 'styles'
                    if k == 'text' and node_type == 'TEXT' and parent_key != 'styles':
                        cnt += 1
                    walk(v, node_type, k)
            elif isinstance(o, list):
                for it in o:
                    walk(it, parent_type, parent_key)
        walk(obj)
        return cnt

    text_on_text = count_text_on_text_nodes(data_copy)

    # 3) Non-empty TEXT value count in componentProperties
    def count_component_prop_text_values(obj):
        cnt = 0
        def walk(o):
            nonlocal cnt
            if isinstance(o, dict):
                if 'componentProperties' in o and isinstance(o['componentProperties'], dict):
                    for cv in o['componentProperties'].values():
                        if isinstance(cv, dict) and cv.get('type') == 'TEXT':
                            val = cv.get('value')
                            if isinstance(val, str) and val.strip() != "":
                                cnt += 1
                for v in o.values():
                    walk(v)
            elif isinstance(o, list):
                for it in o:
                    walk(it)
        walk(obj)
        return cnt

    comp_text_vals = count_component_prop_text_values(data_copy)

    print(f"[ablate_text] Remaining text-content keys: {{'characters': {char_stats.get('characters', 0)}, 'text_on_TEXT_nodes': {text_on_text}, 'componentProperties_TEXT_values': {comp_text_vals}}}")
    return data_copy


# -----------------------------
# General Statistics Utility
# -----------------------------
def count_keys_recursive(obj, keys):
    """Counts occurrences of specified keys throughout a JSON tree.

    Args:
        obj: Any JSON-serializable object.
        keys (set[str]): A set of keys to count.
    Returns:
        dict: A dictionary of {key: count}.
    """
    counter = Counter()

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k in keys:
                    counter[k] += 1
                walk(v)
        elif isinstance(o, list):
            for it in o:
                walk(it)
    walk(obj)
    # Return only keys that were actually found
    return {k: c for k, c in counter.items() if c}


def main():
    parser = argparse.ArgumentParser(description="Perform ablation studies on Figma JSON metadata.")
    parser.add_argument("input_json", help="Path to the input Figma JSON file.")
    args = parser.parse_args()

    input_path = args.input_json
    if not os.path.exists(input_path):
        print(f"Error: Input file not found at {input_path}")
        return

    try:
        with open(input_path, 'r', encoding='utf-8') as f:
            original_data = json.load(f)
    except json.JSONDecodeError as e:
        print(f"Error: Failed to parse JSON: {e}")
        return

    # Define the output directory
    output_dir = os.path.dirname(input_path)
    base_name = os.path.basename(input_path).replace('.json', '')

    # Execute and save the result of each ablation experiment
    ablations = {
        'ablate_geometry': ablate_geometry,
        'ablate_style': ablate_style,
        'ablate_image_refs': ablate_image_refs,
        'ablate_structure': ablate_structure,
        'ablate_text': ablate_text,
    }

    for name, func in ablations.items():
        print(f"Processing {name}...")
        ablated_data = func(original_data)
        output_path = os.path.join(output_dir, f"{base_name}.{name}.json")
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(ablated_data, f, indent=2, ensure_ascii=False)
        print(f"Saved to {output_path}")

if __name__ == '__main__':
    main()
