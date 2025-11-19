import os
import json

input_dir = './data/processed_test_data'
output_file = './doc/page_urls.txt'

urls = []

for root, dirs, files in os.walk(input_dir):
    for file in files:
        if file == 'report.json':
            file_path = os.path.join(root, file)
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                url = data.get('page_url')
                if url:
                    urls.append(url)
            # Create figma_to_code_plugin.html in the filekey directory
            filekey_dir = os.path.dirname(file_path)
            html_path = os.path.join(filekey_dir, 'figma_to_code_plugin.html')
            if not os.path.exists(html_path):
                with open(html_path, 'w', encoding='utf-8') as html_file:
                    html_file.write('')

os.makedirs('./doc', exist_ok=True)
with open(output_file, 'w', encoding='utf-8') as f:
    for url in urls:
        f.write(url + '\n')

print(f'Extracted {len(urls)} links to {output_file}')