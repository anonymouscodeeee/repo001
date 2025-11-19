import os
import argparse

def count_filekeys(candidate_dir):
    """
    Counts the number of subfolders that are filekeys in the specified directory.

    Args:
        candidate_dir (str): The path to the candidate directory to scan.
    """
    # 1. Check if the target directory exists
    if not os.path.isdir(candidate_dir):
        print(f"Error: Directory does not exist -> '{candidate_dir}'")
        print("Please ensure the path is correct, or run the figma_page_filter.py script first to generate the directory.")
        return

    filekey_count = 0
    
    try:
        # 2. Use os.scandir() to iterate through the directory, which is more efficient than os.listdir()
        with os.scandir(candidate_dir) as entries:
            for entry in entries:
                # 3. Check if each entry is a directory
                if entry.is_dir():
                    filekey_count += 1
        
        # 4. Print the final result
        print(f"Found a total of {filekey_count} filekeys in the directory '{candidate_dir}'.")

    except OSError as e:
        print(f"Error: Cannot access directory '{candidate_dir}'.")
        print(f"Details: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Count the total number of filekeys in the Figma candidate directory.")
    parser.add_argument(
        "--dir",
        type=str,
        default="output/page_filter/candidate",
        help="The path to the candidate directory to count."
    )
    args = parser.parse_args()

    count_filekeys(args.dir)