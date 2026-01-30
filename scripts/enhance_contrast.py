# -*- coding: utf-8 -*-
"""
对比度增强脚本
批量处理图像，增强对比度和清晰度
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from scripts.contrast_enhancement import ContrastEnhancer
from scripts.dark_field_correction import DarkFieldProcessor
import glob
import numpy as np

def enhance_all_images(apply_dark_correction=True):
    """增强所有图像"""
    enhancer = ContrastEnhancer()
    
    # 如果启用暗场校正，先处理暗场数据
    dark_processor = None
    if apply_dark_correction:
        print("=" * 60)
        print("步骤1: 处理暗场数据")
        print("=" * 60)
        dark_processor = DarkFieldProcessor()
        try:
            dark_images = dark_processor.load_dark_field_images(
                "data/1.22",
                keep_color=True,
                auto_crop=True
            )
            dark_processor.compute_dark_field_statistics(dark_images, method='mean')
            print("✓ 暗场统计量计算完成\n")
        except Exception as e:
            print(f"警告: 暗场处理失败: {e}")
            print("继续处理，但不应用暗场校正\n")
            dark_processor = None
    
    # 处理data/旋转30-35kV数据
    print("=" * 60)
    print("步骤2: 对比度增强处理")
    print("=" * 60)
    
    # 查找所有JPG和ARW文件
    image_files = []
    image_files += glob.glob("data/旋转30-35kV/旋转30kv/**/*.JPG", recursive=True)
    image_files += glob.glob("data/旋转30-35kV/旋转35kv/**/*.JPG", recursive=True)
    image_files += glob.glob("data/旋转30-35kV/旋转30kv/**/*.ARW", recursive=True)
    image_files += glob.glob("data/旋转30-35kV/旋转35kv/**/*.ARW", recursive=True)
    
    # 也处理原始数据
    image_files += glob.glob("data/叠层效果20-50kv/**/*.JPG", recursive=True)
    image_files += glob.glob("data/叠层效果20-50kv/**/*.ARW", recursive=True)
    
    if not image_files:
        print("未找到图像文件")
        return
    
    print(f"找到 {len(image_files)} 个图像文件\n")
    
    output_base = Path("outputs/output_contrast_enhanced")
    output_base.mkdir(parents=True, exist_ok=True)
    
    for img_file in image_files:
        img_path = Path(img_file)
        print(f"\n处理: {img_path.name}")
        
        # 确定输出目录
        # 根据文件所在目录结构组织输出
        if "旋转30kv" in str(img_path):
            output_dir = output_base / "旋转30kv" / img_path.stem
        elif "旋转35kv" in str(img_path):
            output_dir = output_base / "旋转35kv" / img_path.stem
        elif "叠层效果" in str(img_path):
            # 提取电压信息
            parts = img_path.parts
            voltage = None
            for part in parts:
                if "kv" in part.lower():
                    voltage = part
                    break
            if voltage:
                output_dir = output_base / "叠层效果" / voltage / img_path.stem
            else:
                output_dir = output_base / "叠层效果" / img_path.stem
        else:
            output_dir = output_base / img_path.stem
        
        try:
            # 对于彩色相机拍摄的图像，保持彩色
            # JPG和ARW都可能是彩色的
            keep_color = True  # 保持彩色，因为用户使用彩色相机
            
            # 加载图像
            if dark_processor:
                img = dark_processor.load_image(str(img_path.resolve()), keep_color=keep_color)
                if img is None:
                    print(f"  [ERROR] 图像加载失败")
                    continue
                
                # 自动裁剪
                try:
                    from scripts.auto_crop_xray_region import detect_xray_region, crop_xray_region
                    if len(img.shape) == 3:
                        img_gray = (img.mean(axis=2) * 255).astype(np.uint8)
                    else:
                        img_gray = (img * 255).astype(np.uint8) if img.max() <= 1.0 else img.astype(np.uint8)
                    bbox = detect_xray_region(img_gray, threshold_ratio=0.1)
                    img, _ = crop_xray_region(img, bbox)
                except Exception as e:
                    print(f"    警告: 自动裁剪失败: {e}")
                
                # 应用暗场校正
                print(f"    应用暗场校正...")
                img = dark_processor.correct_image(img, method='subtract', clip_negative=True)
                print(f"    ✓ 暗场校正完成")
            
            # 使用对比度增强模块处理
            if dark_processor:
                # 已经加载并校正了图像，直接传入
                enhancer.process_image(
                    image_path=None,
                    output_dir=str(output_dir),
                    keep_color=keep_color,
                    input_image=img
                )
            else:
                # 从文件加载
                enhancer.process_image(
                    str(img_path.resolve()),
                    output_dir=str(output_dir),
                    keep_color=keep_color
                )
            print(f"  [OK] 已保存到: {output_dir}")
        except Exception as e:
            print(f"  [ERROR] {e}")
            import traceback
            traceback.print_exc()
            continue
    
    print("\n" + "=" * 60)
    print("处理完成！")
    print("=" * 60)
    print(f"\n输出目录: {output_base}")
    print("\n增强方法说明:")
    print("  - clahe: CLAHE增强（推荐）")
    print("  - comprehensive: 综合增强（最佳效果）")
    print("  - contrast_stretch: 对比度拉伸")
    print("  - gamma: Gamma校正")
    print("  - unsharp: 非锐化掩蔽（边缘增强）")

if __name__ == "__main__":
    enhance_all_images(apply_dark_correction=True)
