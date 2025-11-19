import os
import json
import pandas as pd
import tiktoken

# ----------------- Configuration -----------------
base_dir = "/mnt/onelab0/vision2ui/figma2code_bench/data/data_test"  # Modify to your path

# Use cl100k_base encoder
enc = tiktoken.get_encoding("cl100k_base")

def count_tokens(text):
    """Count tokens with tiktoken"""
    if not text:
        return 0
    return len(enc.encode(text))

def extract_text_tokens(node):
    """Recursively extract tokens from TEXT nodes"""
    text_tokens = 0
    if isinstance(node, dict):
        if node.get("type") == "TEXT":
            content = node.get("characters", "")  # The content of a TEXT node is usually in 'characters'
            text_tokens += count_tokens(content)
        for child in node.get("children", []):
            text_tokens += extract_text_tokens(child)
    elif isinstance(node, list):
        for item in node:
            text_tokens += extract_text_tokens(item)
    return text_tokens

results = []

for folder in os.listdir(base_dir):
    folder_path = os.path.join(base_dir, folder)
    json_path = os.path.join(folder_path, "processed_metadata.json")
    if os.path.isfile(json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        # Convert the entire JSON to a string to count total tokens
        json_str = json.dumps(data, ensure_ascii=False)
        total_tokens = count_tokens(json_str)

        # Count TEXT node tokens
        text_tokens = extract_text_tokens(data.get("document", {}))

        # Remaining tokens
        other_tokens = total_tokens - text_tokens

        results.append({
            "folder": folder,
            "total_tokens": total_tokens,
            "text_tokens": text_tokens,
            "other_tokens": other_tokens
        })

# Output results
df = pd.DataFrame(results)
print(df)

# Optional: save to csv
df.to_csv("token_stats.csv", index=False)
