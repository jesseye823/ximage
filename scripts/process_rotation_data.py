"""
处理data/旋转30-35kV数据
直接指定路径处理新数�?
"""

from material_based_segmentation import MaterialBasedSegmenter
from pathlib import Path

if __name__ == "__main__":
    # 直接处理旋转数据
    segmenter = MaterialBasedSegmenter()
    
    # 使用绝对路径
    low_path = Path("data/旋转30-35kV/data/旋转30-35kV/旋转30kv/DSC00588.ARW")
    high_path = Path("data/旋转30-35kV/data/旋转30-35kV/旋转35kv/DSC00590.ARW")
    
    print("=" * 60)
    print("处理data/旋转30-35kV数据")
    print("=" * 60)
    print(f"低能图像: {low_path}")
    print(f"高能图像: {high_path}")
    print(f"文件存在: 低能={low_path.exists()}, 高能={high_path.exists()}")
    
    if low_path.exists() and high_path.exists():
        # 直接处理
        results = segmenter.process_materials(
            str(low_path.resolve()),
            str(high_path.resolve())
        )
        
        # 保存结果
        output_path = Path("outputs/output_rotation_30_35kv")
        output_path.mkdir(parents=True, exist_ok=True)
        
        print("保存结果...")
        
        # 保存标签�?
        import cv2
        import numpy as np
        cv2.imwrite(
            str(output_path / "material_labels.png"),
            (results['labels'] * 255 / 2).astype(np.uint8)
        )
        
        cv2.imwrite(
            str(output_path / "material_labels_refined.png"),
            (results['labels_refined'] * 255 / 2).astype(np.uint8)
        )
        
        # 保存彩色区分�?
        colored_bgr = cv2.cvtColor(results['colored'], cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(output_path / "material_segmentation.png"), colored_bgr)
        
        colored_refined_bgr = cv2.cvtColor(results['colored_refined'], cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(output_path / "material_segmentation_refined.png"), colored_refined_bgr)
        
        # 保存密度�?
        density_uint8 = (results['density'] * 255).astype(np.uint8)
        cv2.imwrite(str(output_path / "material_density.png"), density_uint8)
        
        # 创建对比�?
        from material_based_segmentation import create_material_comparison
        create_material_comparison(results, str(output_path / "material_comparison.png"))
        
        # 创建图例
        segmenter.create_material_legend(str(output_path / "material_legend.png"))
        
        # 统计
        print("\n材料统计:")
        for i, material_key in enumerate(['plastic', 'aluminum', 'iron']):
            material_name = segmenter.material_info[material_key]['name']
            mask = results['labels_refined'] == i
            area = np.sum(mask)
            percentage = area / mask.size * 100
            print(f"  {material_name}: {area} 像素 ({percentage:.2f}%)")
        
        print(f"\n结果已保存到: {output_path}")
    else:
        print("错误: 图像文件不存�?)
        print(f"请检查文件路�?)
