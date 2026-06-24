import os
import shutil
from pathlib import Path

# 配置你的CUB根目录
ROOT_DIR = r"D:\pyCode\Coarse-To-Fine-CBMs\data\CUB"


def recover_val_to_train():
    train_dir = Path(ROOT_DIR) / "train"
    val_dir = Path(ROOT_DIR) / "val"

    # 检查val文件夹是否存在
    if not val_dir.exists():
        print("val文件夹不存在，无需恢复")
        return

    total_recovered = 0
    # 遍历val下的每个类别文件夹
    for class_dir in val_dir.iterdir():
        if not class_dir.is_dir():
            continue

        class_name = class_dir.name
        train_class_dir = train_dir / class_name
        if not train_class_dir.exists():
            train_class_dir.mkdir(exist_ok=True)

        # 把val里的图片移回train
        img_files = [f for f in class_dir.iterdir() if f.suffix.lower() in ['.jpg', '.png']]
        for img_file in img_files:
            dst_path = train_class_dir / img_file.name
            if not dst_path.exists():  # 避免重复
                shutil.move(str(img_file), str(dst_path))
                total_recovered += 1

        # 删除空的val类别文件夹
        if not list(class_dir.iterdir()):
            class_dir.rmdir()

    print(f"✅ 恢复完成！共将 {total_recovered} 张图片从val移回train")
    print(f"现在train恢复为原始数量（约5994张），val文件夹已清空")


if __name__ == "__main__":
    recover_val_to_train()