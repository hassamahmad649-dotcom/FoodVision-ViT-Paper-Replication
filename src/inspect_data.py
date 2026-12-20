from pathlib import Path

DATA_DIR = Path("data")

for split in ["train", "test"]:
    split_dir = DATA_DIR / split

    print(f"\n{split.upper()} DATASET")

    if not split_dir.exists():
        print(f"{split} folder not found!")
        continue

    for class_dir in sorted(split_dir.iterdir()):
        if class_dir.is_dir():
            images = list(class_dir.glob("*"))
            print(f"{class_dir.name}: {len(images)} images")