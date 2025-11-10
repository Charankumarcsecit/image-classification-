import os
import json

def inspect_dataset(path):
    print(f"Inspecting dataset at {path}")
    if not os.path.exists(path):
        print("Path does not exist")
        return

    for root, dirs, files in os.walk(path):
        level = root.replace(path, '').count(os.sep)
        indent = ' ' * 2 * level
        print(f"{indent}{os.path.basename(root)}/")
        subindent = ' ' * 2 * (level + 1)
        for file in files[:5]:  # show first 5 files
            print(f"{subindent}{file}")
        if len(files) > 5:
            print(f"{subindent}... and {len(files) - 5} more files")

    # Check for annotations
    annotation_files = []
    for root, dirs, files in os.walk(path):
        for file in files:
            if 'annotation' in file.lower() or file.endswith('.json') or file.endswith('.xml'):
                annotation_files.append(os.path.join(root, file))

    print(f"Found {len(annotation_files)} potential annotation files:")
    for f in annotation_files[:5]:
        print(f"  {f}")
    if len(annotation_files) > 5:
        print(f"  ... and {len(annotation_files) - 5} more")

    # If there's a json, try to load and show structure
    for f in annotation_files:
        if f.endswith('.json'):
            try:
                with open(f, 'r') as file:
                    data = json.load(file)
                    print(f"Sample from {f}:")
                    if isinstance(data, list) and data:
                        print(json.dumps(data[0], indent=2))
                    elif isinstance(data, dict):
                        print(json.dumps(data, indent=2))
                    break
            except Exception as e:
                print(f"Could not load {f}: {e}")
                break

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        path = r"C:\Users\chara\.cache\kagglehub\datasets\umerhaddii\amazon-product-images-dataset-2025\1"
    else:
        path = sys.argv[1]
    inspect_dataset(path)
