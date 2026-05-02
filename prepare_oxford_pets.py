"""
Oxford-IIIT Pet Dataset 整理脚本

将下载的 Oxford-IIIT Pet Dataset 整理成标准的类别目录结构，
以便用于 src/evaluate.py 批量测试。

使用方法：
1. 下载并解压图片到 datasets/images/
2. 运行此脚本：python prepare_oxford_pets.py
3. 整理后的数据集会保存在 datasets/oxford_pets/
"""

from pathlib import Path
import shutil
import re


def prepare_oxford_pets():
    # 原始图片目录（解压后的位置）
    raw_dir = Path("datasets/images")
    
    # 整理后的目标目录
    output_dir = Path("datasets/oxford_pets")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if not raw_dir.exists():
        print(f"错误：找不到原始图片目录：{raw_dir}")
        print("请先下载并解压图片到 datasets/images/")
        return
    
    print(f"开始整理 Oxford-IIIT Pet Dataset...")
    print(f"原始目录：{raw_dir}")
    print(f"目标目录：{output_dir}")
    
    image_files = list(raw_dir.glob("*.jpg"))
    if not image_files:
        print(f"错误：在 {raw_dir} 中没有找到 .jpg 图片文件")
        return
    
    print(f"找到 {len(image_files)} 张图片")
    
    stats = {}
    
    for img_path in image_files:
        # 文件名格式示例：
        # Abyssinian_1.jpg
        # american_bulldog_102.jpg
        # Bengal_123.jpg
        
        # 移除文件扩展名
        stem = img_path.stem
        
        # 使用正则表达式提取类别名（去掉最后的数字编号）
        # 匹配模式：类别名_数字
        match = re.match(r"^(.+)_\d+$", stem)
        
        if match:
            class_name = match.group(1)
        else:
            # 如果不匹配标准格式，跳过
            print(f"警告：跳过非标准文件名：{img_path.name}")
            continue
        
        # 创建类别目录
        class_dir = output_dir / class_name
        class_dir.mkdir(exist_ok=True)
        
        # 复制图片到类别目录
        target_path = class_dir / img_path.name
        if not target_path.exists():
            shutil.copy2(img_path, target_path)
        
        # 统计
        stats[class_name] = stats.get(class_name, 0) + 1
    
    print(f"\n整理完成！")
    print(f"总类别数：{len(stats)}")
    print(f"总图片数：{sum(stats.values())}")
    print(f"\n各类别图片数量：")
    
    for class_name in sorted(stats.keys()):
        print(f"  {class_name}: {stats[class_name]} 张")
    
    print(f"\n数据集已保存到：{output_dir.absolute()}")
    print(f"\n现在可以运行测试：")
    print(f"  python -m src.evaluate --dataset .\\datasets\\oxford_pets --top-k 5")


if __name__ == "__main__":
    prepare_oxford_pets()
