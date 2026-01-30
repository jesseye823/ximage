"""
快速测试脚�?
用于快速验证处理效�?
"""

from scripts.dual_energy_processing import DualEnergyProcessor
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
# 导入中文字体配置
try:
    from scripts import chinese_font_config
except ImportError:
    pass

def quick_test():
    """快速测试单个图像的处理效果"""
    processor = DualEnergyProcessor()
    
    # 测试图像路径
    test_image = "data/叠层效果20-50kv/20kv/DSC00575.JPG"
    
    if not Path(test_image).exists():
        print(f"测试图像不存�? {test_image}")
        return
    
    print("加载图像...")
    img = processor.load_image(test_image)
    
    if img is None:
        print("图像加载失败")
        return
    
    print("预处理图�?..")
    processed = processor.preprocess_image(img)
    
    print("应用增强算法...")
    # 1. CLAHE增强
    clahe_result = processor.clahe_enhancement(processed, clip_limit=3.0)
    
    # 2. 综合增强
    comprehensive_result = processor.comprehensive_enhancement(processed)
    
    # 3. 多尺度增�?
    multiscale_result = processor.multi_scale_enhancement(processed)
    
    # 显示结果
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    
    axes[0, 0].imshow(processed, cmap='gray')
    axes[0, 0].set_title('原图（预处理后）')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(clahe_result, cmap='gray')
    axes[0, 1].set_title('CLAHE增强')
    axes[0, 1].axis('off')
    
    axes[1, 0].imshow(comprehensive_result, cmap='gray')
    axes[1, 0].set_title('综合增强')
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(multiscale_result, cmap='gray')
    axes[1, 1].set_title('多尺度增�?)
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    plt.savefig('quick_test_result.png', dpi=300, bbox_inches='tight')
    print("结果已保存到: quick_test_result.png")
    plt.close()
    
    # 保存处理后的图像
    output_dir = Path("outputs/output_test")
    output_dir.mkdir(exist_ok=True)
    
    processor.save_results(
        {
            'original': processed,
            'clahe': clahe_result,
            'comprehensive': comprehensive_result,
            'multiscale': multiscale_result
        },
        str(output_dir),
        prefix="test"
    )
    
    print("处理完成�?)

if __name__ == "__main__":
    quick_test()
