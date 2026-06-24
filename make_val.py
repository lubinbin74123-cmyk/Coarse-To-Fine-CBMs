import os
import shutil
import random
from pathlib import Path

# ====================== 配置项（确认路径正确） ======================
# 你的CUB根目录（train文件夹所在目录）
CUB_ROOT = r"D:\pyCode\Coarse-To-Fine-CBMs\data\CUB"
# 验证集拆分比例（推荐20%，想少拆就改0.1）
VAL_SPLIT_RATIO = 0.2
# 随机种子（固定，保证拆分结果可复现）
RANDOM_SEED = 42


# ====================== 核心拆分逻辑（仅复制，不修改train） ======================
def copy_split_val():
    # 定义路径
    train_dir = Path(CUB_ROOT) / "train"
    val_dir = Path(CUB_ROOT) / "val"

    # 1. 检查train文件夹是否存在且有数据
    if not train_dir.exists():
        raise FileNotFoundError(f"❌ 找不到train文件夹：{train_dir}")
    train_class_num = len([d for d in train_dir.iterdir() if d.is_dir()])
    if train_class_num == 0:
        raise ValueError(f"❌ train文件夹下无类别数据，请确认恢复成功")

    # 2. 创建val文件夹（如果不存在）
    val_dir.mkdir(exist_ok=True)
    random.seed(RANDOM_SEED)

    # 3. 按类别复制拆分val
    total_val_imgs = 0
    print("🔄 开始从train复制图片到val（复制模式，train数量不变）...")

    for class_dir in train_dir.iterdir():
        if not class_dir.is_dir():
            continue

        # 创建val下对应的类别文件夹
        val_class_dir = val_dir / class_dir.name
        val_class_dir.mkdir(exist_ok=True)

        # 获取该类别下所有图片
        img_files = [f for f in class_dir.iterdir() if f.suffix.lower() in ['.jpg', '.png', '.jpeg']]
        if not img_files:
            print(f"⚠️  类别 {class_dir.name} 下无图片，跳过")
            continue

        # 打乱后取前20%作为val
        random.shuffle(img_files)
        val_num = max(1, int(len(img_files) * VAL_SPLIT_RATIO))  # 至少1张
        val_files = img_files[:val_num]

        # 复制到val（train的图片不动）
        for img_file in val_files:
            dst_path = val_class_dir / img_file.name
            if not dst_path.exists():  # 避免重复复制
                shutil.copy(str(img_file), str(dst_path))
                total_val_imgs += 1

    # 4. 验证最终数量
    def count_imgs(dir_path):
        return sum([len([f for f in c.iterdir() if f.suffix.lower() in ['.jpg', '.png']])
                    for c in dir_path.iterdir() if c.is_dir()])

    train_final = count_imgs(train_dir)
    val_final = count_imgs(val_dir)

    # 打印结果
    print("\n🎉 拆分完成！")
    print(f"✅ Train文件夹数量：{train_final} 张（原始数量，未减少）")
    print(f"✅ Val文件夹数量：{val_final} 张（约{int(train_final * VAL_SPLIT_RATIO)}）")
    print(f"✅ Val文件夹路径：{val_dir}")


# ====================== 运行脚本 ======================
if __name__ == "__main__":
    try:
        copy_split_val()
        print("\n✅ 验证集生成成功！可以直接运行训练代码了")
    except Exception as e:
        print(f"\n❌ 拆分失败：{str(e)}")