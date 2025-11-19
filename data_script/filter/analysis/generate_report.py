import json
from pathlib import Path
import argparse
from tqdm import tqdm

def count_from_json_summaries(directory, key_retained, key_removed):
    """
    Iterates through all filekey subdirectories in a directory, reads summary.json, and aggregates statistics.
    """
    retained_count = 0
    removed_count = 0
    directory = Path(directory)
    
    if not directory.is_dir():
        print(f"Warning: Statistics directory does not exist: {directory}")
        return 0, 0
        
    # Find all filekey subdirectories
    filekey_dirs = [d for d in directory.iterdir() if d.is_dir()]

    for filekey_dir in filekey_dirs:
        summary_path = filekey_dir / "summary.json"
        if summary_path.exists():
            try:
                with open(summary_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    retained_count += data.get(key_retained, 0)
                    removed_count += data.get(key_removed, 0)
            except (json.JSONDecodeError, KeyError) as e:
                print(f"Warning: Failed to read or parse {summary_path}: {e}")
                
    return retained_count, removed_count

def count_files_recursively(directory, filename):
    """
    Recursively counts the number of files with a specific name in a directory.
    """
    directory = Path(directory)
    if not directory.is_dir():
        return 0
    return len(list(directory.rglob(filename)))


def main(base_output_dir, report_output_dir):
    """
    Main function to execute the entire statistics process and generate a report.
    """
    base_path = Path(base_output_dir)
    report_path = Path(report_output_dir)
    
    # Define directory paths for each stage
    json_filtered_dir = base_path / "json_filtered"
    intra_filtered_dir = base_path / "clipsim_filtered" / "intra_filekey"
    inter_filtered_dir = base_path / "clipsim_filtered" / "inter_filekey"
    
    print("Starting to collect filtering pipeline results...")
    
    # --- Stage 1: JSON Logic Filtering ---
    print("Collecting statistics for JSON logic filtering stage...")
    json_retained, json_removed = count_from_json_summaries(
        json_filtered_dir, 
        "retained_pages_count", 
        "removed_pages_count"
    )
    initial_total = json_retained + json_removed
    
    if initial_total == 0:
        print("Error: No page statistics found in the JSON filtering stage. Please run json_filter.py first.")
        return

    # --- Stage 2: Intra-Filekey ClipSim Filtering ---
    print("Collecting statistics for intra-filekey ClipSim filtering stage...")
    # The input for the intra stage is the output of the json stage, so the total is json_retained
    intra_summary_path = intra_filtered_dir / "summary.json"
    intra_removed = 0
    if intra_summary_path.exists():
        with open(intra_summary_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            intra_removed = data.get("total_removed_images", 0)
    else:
        print(f"Warning: Intra-filekey ClipSim summary report not found: {intra_summary_path}")
        
    intra_retained = json_retained - intra_removed

    # --- Stage 3: Inter-Filekey ClipSim Filtering ---
    print("Collecting statistics for inter-filekey ClipSim filtering stage...")
    # The input for the inter stage is the output of the intra stage, so the total is intra_retained
    inter_summary_path = inter_filtered_dir / "summary.json"
    inter_removed = 0
    final_retained = 0
    if inter_summary_path.exists():
        with open(inter_summary_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            inter_removed = data.get("total_removed_images", 0)
            final_retained = data.get("total_retained_images", 0)
    else:
        print(f"Warning: Inter-filekey ClipSim summary report not found: {inter_summary_path}")

    # --- Stage 4: MLLM Annotation Statistics ---
    print("Collecting statistics for MLLM annotation results...")
    annotated_count = count_files_recursively(inter_filtered_dir, "annotation.json")
    
    # --- Build Final Report ---
    print("Generating final report...")
    report = {
        "total_initial_pages": initial_total,
        "filtering_stages": [
            {
                "stage_name": "JSON Logic Filter",
                "pages_in": initial_total,
                "pages_removed": json_removed,
                "removal_percentage": round((json_removed / initial_total) * 100, 2) if initial_total > 0 else 0,
                "pages_out": json_retained
            },
            {
                "stage_name": "Intra-Filekey ClipSim Filter",
                "pages_in": json_retained,
                "pages_removed": intra_removed,
                "removal_percentage": round((intra_removed / json_retained) * 100, 2) if json_retained > 0 else 0,
                "pages_out": intra_retained
            },
            {
                "stage_name": "Inter-Filekey ClipSim Filter",
                "pages_in": intra_retained,
                "pages_removed": inter_removed,
                "removal_percentage": round((inter_removed / intra_retained) * 100, 2) if intra_retained > 0 else 0,
                "pages_out": final_retained
            }
        ],
        "final_summary": {
            "total_pages_retained": final_retained,
            "overall_retention_percentage": round((final_retained / initial_total) * 100, 2) if initial_total > 0 else 0,
            "total_pages_removed": initial_total - final_retained
        },
        "annotation_summary": {
            "annotated_pages_count": annotated_count,
            "annotation_coverage_percentage": round((annotated_count / final_retained) * 100, 2) if final_retained > 0 else 0
        }
    }
    
    # --- Save Report File ---
    report_path.mkdir(parents=True, exist_ok=True)
    report_file = report_path / "filtering_report.json"
    try:
        with open(report_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=4, ensure_ascii=False)
        print("\n" + "="*50)
        print("✅ Statistics report generated successfully!")
        print(f"Report saved to: {report_file}")
        print("="*50)
    except Exception as e:
        print(f"Error: Unable to save report file: {e}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Generate an overall statistical report for the Figma data filtering pipeline.")
    parser.add_argument('--base_dir', 
                        type=str, 
                        default='output/page_filter', 
                        help='Root directory containing the results of all filtering stages')
    parser.add_argument('--output_dir', 
                        type=str, 
                        default='filter/doc', 
                        help='Directory to save the final statistical report')
    
    args = parser.parse_args()
    main(args.base_dir, args.output_dir)