from pathlib import Path
import json

DATASET_ROOT = "wiki_data"

def get_all_files(root = DATASET_ROOT):
    return list(Path(root).rglob("*"))

folders = [p.name for p in get_all_files() if p.is_dir()]
files = get_all_files(DATASET_ROOT)
children = [f for f in files if f.is_file()]

print(f"Found {len(files)} files in the dataset. {len(children)} of them are files.")


def read_wiki_file(file_path ):
    articales = []
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            try:
                obj = json.loads(line)
                articales.append(obj["text"])
            except json.JSONDecodeError:
                continue
            
    data = "".join(articales)
    data = data.split(" ")
    return data







# for folder in folders:
#     print(f"\n📁 Processing folder: {folder}")

#     files = sorted([p for p in Path(DATASET_ROOT, folder).iterdir() if p.is_file()])

#     for file_path in files:
#         print(f"   📄 Reading file: {file_path.name}")

#         # your processing logic here
#         # articles = read_wiki_file(file_path)
#         # for art in articles:
#         #     ...
