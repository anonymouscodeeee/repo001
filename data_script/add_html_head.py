import os

base_dir = './output/processed_test_data'
template = '''<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Tailwind Template</title>
  <script src="https://cdn.tailwindcss.com"></script>
</head>
<body class="flex flex-col min-h-screen">
{body_content}
</body>
</html>
'''

for filekey in os.listdir(base_dir):
    folder = os.path.join(base_dir, filekey)
    html_path = os.path.join(folder, 'figma_to_code_plugin.html')
    if os.path.isfile(html_path):
        with open(html_path, 'r', encoding='utf-8') as f:
            original = f.read().strip()
        # Extract original body content (remove original <html> tags, etc., keeping only the content)
        if original:
            body_content = original
        else:
            body_content = ''
        new_html = template.format(body_content=body_content)
        with open(html_path, 'w', encoding='utf-8') as f:
            f.write(new_html)
        print(f'Processed: {html_path}')

print('All processed!')