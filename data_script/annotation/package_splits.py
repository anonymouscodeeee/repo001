#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Packaging script: Package the split_1 to split_5 folders separately with the gradio_filter_and_annotation.py file in the root directory
Generate 5 compressed files and place them in the output/page_filter/split_set directory
"""

import os
import zipfile
import shutil
from pathlib import Path

def package_split_with_gradio(split_num, output_dir):
    """
    Packages the specified split folder with the gradio_filter_and_annotation.py file.
    
    Args:
        split_num (int): The split number (1-5).
        output_dir (str): The output directory path.
    """
    # Build paths
    split_folder = f"split_{split_num}"
    split_path = os.path.join("output", "page_filter", "split_set", split_folder)
    gradio_file = "gradio_filter_and_annotation.py"
    output_zip = os.path.join(output_dir, f"{split_folder}_with_gradio.zip")
    
    # Check if the split folder exists
    if not os.path.exists(split_path):
        print(f"Error: {split_path} does not exist")
        return False
    
    # Check if the gradio file exists
    if not os.path.exists(gradio_file):
        print(f"Error: {gradio_file} does not exist")
        return False
    
    try:
        # Create zip file
        with zipfile.ZipFile(output_zip, 'w', zipfile.ZIP_DEFLATED) as zipf:
            # Add all contents of the split folder
            for root, dirs, files in os.walk(split_path):
                for file in files:
                    file_path = os.path.join(root, file)
                    # Calculate relative path to maintain folder structure
                    arcname = os.path.relpath(file_path, "output/page_filter/split_set")
                    zipf.write(file_path, arcname)
                    print(f"Added: {arcname}")
            
            # Add gradio file to the root directory
            zipf.write(gradio_file, os.path.basename(gradio_file))
            print(f"Added: {gradio_file}")
        
        print(f"Successfully created zip package: {output_zip}")
        return True
        
    except Exception as e:
        print(f"Error creating zip package: {e}")
        return False

def main():
    """Main function"""
    print("Starting to package split folders with gradio file...")
    
    # Output directory
    output_dir = os.path.join("output", "page_filter", "split_set")
    
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    # Package split_1 to split_5
    success_count = 0
    for i in range(1, 6):
        print(f"\nProcessing split_{i}...")
        if package_split_with_gradio(i, output_dir):
            success_count += 1
    
    print(f"\nPackaging complete! Successfully created {success_count}/5 zip packages")
    print(f"Zip package location: {output_dir}")
    
    # List created zip packages
    print("\nCreated zip packages:")
    for i in range(1, 6):
        zip_name = f"split_{i}_with_gradio.zip"
        zip_path = os.path.join(output_dir, zip_name)
        if os.path.exists(zip_path):
            size = os.path.getsize(zip_path) / (1024 * 1024)  # MB
            print(f"  {zip_name} ({size:.2f} MB)")

if __name__ == "__main__":
    main()
