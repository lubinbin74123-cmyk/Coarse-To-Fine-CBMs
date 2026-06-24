import os
from pathlib import Path

ROOT_DIR = r"D:\pyCode\Coarse-To-Fine-CBMs\data\CUB"

def count_imgs(dir_path):
    total = 0
    for class_dir in Path(dir_path).iterdir():
        if class_dir.is_dir():
            imgs = [f for f in class_dir.iterdir() if f.suffix.lower() in ['.jpg','.png']]
            total += len(imgs)
    return total

train_num = count_imgs(os.path.join(ROOT_DIR, "train"))
val_num = count_imgs(os.path.join(ROOT_DIR, "val"))

print(f"Train数量：{train_num} 张（目标5994）")
print(f"Val数量：{val_num} 张（目标约1200）")