import os
import json
import csv
import shutil
annotation_file = 'final_annotation.json'
api_annotation_file = 'annotations.json'
api_attributes_keep = ['theme', 'language', 'content', 'description']
base_dir = './output/page_filter'
split_base_dir = 'split_set'
dir_list = [os.path.join(base_dir, split_base_dir, split_dir) for split_dir in [f'split_0/split_0{i}' for i in range(4)]+[f'split_{i+1}' for i in range(5)]]

all_annotation = {}
for dir in dir_list:
    path = os.path.join(dir, annotation_file)
    keep_filekey = []
    with open(path, 'r') as f:
        annotation = json.load(f)
        for filekey, annotation in annotation.items():
            filekey_annotation = {}
            for page_id, page_annotation in annotation.items():
                if page_annotation['keep'] == 'yes':
                    filekey_annotation[page_id] = page_annotation
                    filekey_annotation[page_id].pop('keep')
            if filekey_annotation:
                if filekey not in all_annotation:
                    all_annotation[filekey] = filekey_annotation
                else:
                    all_annotation[filekey].update(filekey_annotation)
                keep_filekey.append(filekey)
    for filekey in keep_filekey:
        path = os.path.join(dir,'candidate', filekey, api_annotation_file)
        with open(path, 'r') as f:
            annotation = json.load(f)
            for page_id, page_annotation in annotation.items():
                if page_id in all_annotation[filekey]:
                    all_annotation[filekey][page_id].update({api_attribute: page_annotation[api_attribute] for api_attribute in api_attributes_keep})

with open(os.path.join(base_dir, 'whitelist_filter.csv'), 'w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    # Write header
    header = ['file_key', 'node_id', 'platform', 'complexity', 'quality_rating'] + api_attributes_keep
    writer.writerow(header)
    
    # Write data rows
    for filekey, annotation in all_annotation.items():
        for page_id, page_annotation in annotation.items():
            row = [
                filekey,
                page_id,
                page_annotation['platform'],
                page_annotation['complexity'],
                page_annotation['quality_rating']
            ]
            # Add API attribute fields
            for api_attribute in api_attributes_keep:
                row.append(page_annotation.get(api_attribute, None))
            writer.writerow(row)

# Clear the selected directory
if os.path.exists(os.path.join(base_dir, 'selected_filter')):
    shutil.rmtree(os.path.join(base_dir, 'selected_filter'))
os.makedirs(os.path.join(base_dir, 'selected_filter'), exist_ok=True)

# Update the selected directory
for filekey, annotation in all_annotation.items():
    os.makedirs(os.path.join(base_dir, 'selected_filter', filekey), exist_ok=True)
    for page_id in annotation.keys():
        shutil.copy(os.path.join(base_dir, 'candidate', filekey, page_id + '.png'), os.path.join(base_dir, 'selected_filter', filekey, page_id + '.png'))
            