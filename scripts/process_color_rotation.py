"""
处理旋转数据的颜色区�?
直接指定文件路径
"""

from color_based_material_segmentation import process_color_based_segmentation
from pathlib import Path
import glob

if __name__ == "__main__":
    # 查找文件
    low_files = glob.glob("**/data/旋转30-35kV/旋转30kv/**/*.JPG", recursive=True) + \
                glob.glob("**/data/旋转30-35kV/旋转30kv/**/*.ARW", recursive=True)
    high_files = glob.glob("**/data/旋转30-35kV/旋转35kv/**/*.JPG", recursive=True) + \
                 glob.glob("**/data/旋转30-35kV/旋转35kv/**/*.ARW", recursive=True)
    
    print("查找文件...")
    print(f"低能文件: {low_files}")
    print(f"高能文件: {high_files}")
    
    if low_files and high_files:
        low_path = low_files[0]
        high_path = high_files[0]
        
        print(f"\n使用文件:")
        print(f"  低能: {low_path}")
        print(f"  高能: {high_path}")
        
        # 处理
        process_color_based_segmentation(
            low_energy_path=low_path,
            high_energy_path=high_path,
            output_dir="outputs/output_color_based_rotation"
        )
    else:
        print("错误: 未找到文�?)
        print("请检查文件路�?)
