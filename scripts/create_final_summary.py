"""
创建最终彩色结果汇�?
生成综合的彩色对比图和最佳结果展�?
"""

import numpy as np
import cv2
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import matplotlib
# 导入中文字体配置
try:
    from scripts import chinese_font_config
except ImportError:
    # 备用配置
    matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'DejaVu Sans']
    matplotlib.rcParams['axes.unicode_minus'] = False


def create_final_summary(colorized_dir: str = "outputs/output_colorized",
                        output_file: str = "final_colorized_summary.png"):
    """
    创建最终彩色结果汇总图
    """
    color_dir = Path(colorized_dir)
    
    if not color_dir.exists():
        print(f"彩色输出目录不存�? {colorized_dir}")
        return
    
    # 创建大图
    fig = plt.figure(figsize=(24, 16))
    gs = GridSpec(4, 6, figure=fig, hspace=0.4, wspace=0.3)
    
    # 第一部分：不同电压的综合增强对比
    print("创建电压对比...")
    single_voltage_dir = color_dir / "single_voltage"
    voltages = ['20kv', '25kv', '30kv', '35kv', '40kv', '45kv', '50kv']
    
    for idx, voltage in enumerate(voltages[:6]):
        voltage_path = single_voltage_dir / voltage / "arw"
        if voltage_path.exists():
            # 找comprehensive_enhanced的彩色版�?
            for f in voltage_path.glob("*comprehensive_enhanced*colorized.png"):
                img = cv2.imread(str(f))
                if img is not None:
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    ax = fig.add_subplot(gs[0, idx])
                    ax.imshow(img_rgb)
                    ax.set_title(f'{voltage}', fontsize=12, fontweight='bold')
                    ax.axis('off')
                    break
    
    # 第二部分：双能减影和材料分解
    print("创建双能处理结果...")
    dual_energy_dir = color_dir / "dual_energy" / "20kv_vs_50kv" / "arw"
    
    if dual_energy_dir.exists():
        # 双能减影
        for f in dual_energy_dir.glob("*dual_energy_subtraction*colorized.png"):
            img = cv2.imread(str(f))
            if img is not None:
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                ax = fig.add_subplot(gs[1, 0])
                ax.imshow(img_rgb)
                ax.set_title('Dual Energy Subtraction', fontsize=12, fontweight='bold')
                ax.axis('off')
                break
        
        # 自适应双能减影
        for f in dual_energy_dir.glob("*adaptive_dual_energy_subtraction*colorized.png"):
            img = cv2.imread(str(f))
            if img is not None:
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                ax = fig.add_subplot(gs[1, 1])
                ax.imshow(img_rgb)
                ax.set_title('Adaptive Dual Energy', fontsize=12, fontweight='bold')
                ax.axis('off')
                break
        
        # 软组�?
        for f in dual_energy_dir.glob("*soft_tissue*colorized.png"):
            if "iterative" not in f.name:
                img = cv2.imread(str(f))
                if img is not None:
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    ax = fig.add_subplot(gs[1, 2])
                    ax.imshow(img_rgb)
                    ax.set_title('Soft Tissue', fontsize=12, fontweight='bold')
                    ax.axis('off')
                    break
        
        # 骨骼材料
        for f in dual_energy_dir.glob("*bone_material*colorized.png"):
            if "iterative" not in f.name:
                img = cv2.imread(str(f))
                if img is not None:
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    ax = fig.add_subplot(gs[1, 3])
                    ax.imshow(img_rgb)
                    ax.set_title('Bone Material', fontsize=12, fontweight='bold')
                    ax.axis('off')
                    break
        
        # 迭代软组�?
        for f in dual_energy_dir.glob("*soft_tissue_iterative*colorized.png"):
            img = cv2.imread(str(f))
            if img is not None:
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                ax = fig.add_subplot(gs[1, 4])
                ax.imshow(img_rgb)
                ax.set_title('Soft Tissue (Iterative)', fontsize=12, fontweight='bold')
                ax.axis('off')
                break
        
        # 迭代骨骼
        for f in dual_energy_dir.glob("*bone_material_iterative*colorized.png"):
            img = cv2.imread(str(f))
            if img is not None:
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                ax = fig.add_subplot(gs[1, 5])
                ax.imshow(img_rgb)
                ax.set_title('Bone Material (Iterative)', fontsize=12, fontweight='bold')
                ax.axis('off')
                break
    
    # 第三部分：不同增强算法对比（选择50kv作为代表�?
    print("创建算法对比...")
    voltage_50kv = single_voltage_dir / "50kv" / "arw"
    if voltage_50kv.exists():
        algorithms = [
            ('original', 'Original'),
            ('clahe_enhanced', 'CLAHE'),
            ('comprehensive_enhanced', 'Comprehensive'),
            ('multiscale_enhanced', 'Multi-scale'),
        ]
        
        for idx, (name_part, title) in enumerate(algorithms):
            for f in voltage_50kv.glob(f"*{name_part}*colorized.png"):
                img = cv2.imread(str(f))
                if img is not None:
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    ax = fig.add_subplot(gs[2, idx])
                    ax.imshow(img_rgb)
                    ax.set_title(f'{title} (50kv)', fontsize=12, fontweight='bold')
                    ax.axis('off')
                    break
    
    # 第四部分：低能和高能增强对比
    print("创建低能高能对比...")
    if dual_energy_dir.exists():
        comparisons = [
            ('low_energy_enhanced', 'Low Energy Enhanced'),
            ('high_energy_enhanced', 'High Energy Enhanced'),
            ('low_energy_multiscale', 'Low Energy Multi-scale'),
            ('high_energy_multiscale', 'High Energy Multi-scale'),
            ('low_energy_retinex', 'Low Energy Retinex'),
            ('high_energy_retinex', 'High Energy Retinex'),
        ]
        
        for idx, (name_part, title) in enumerate(comparisons):
            if idx >= 6:
                break
            for f in dual_energy_dir.glob(f"*{name_part}*colorized.png"):
                img = cv2.imread(str(f))
                if img is not None:
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    ax = fig.add_subplot(gs[3, idx])
                    ax.imshow(img_rgb)
                    ax.set_title(title, fontsize=11, fontweight='bold')
                    ax.axis('off')
                    break
    
    # 添加总标�?
    fig.suptitle('X-Ray Dual Energy Imaging - Colorized Results Summary', 
                 fontsize=20, fontweight='bold', y=0.98)
    
    # 保存
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"\n最终彩色汇总图已保�? {output_file}")
    plt.close()


def create_best_results(colorized_dir: str = "outputs/output_colorized",
                        output_file: str = "best_colorized_results.png"):
    """
    创建最佳结果展示（精选最重要的结果）
    """
    color_dir = Path(colorized_dir)
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    # 1. 最佳电压的综合增强（选择50kv�?
    single_voltage_dir = color_dir / "single_voltage" / "50kv" / "arw"
    if single_voltage_dir.exists():
        for f in single_voltage_dir.glob("*comprehensive_enhanced*colorized.png"):
            img = cv2.imread(str(f))
            if img is not None:
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                axes[0].imshow(img_rgb)
                axes[0].set_title('Best Single Voltage (50kv)', fontsize=14, fontweight='bold')
                axes[0].axis('off')
                break
    
    # 2-6. 双能处理的最佳结�?
    dual_energy_dir = color_dir / "dual_energy" / "20kv_vs_50kv" / "arw"
    if dual_energy_dir.exists():
        best_results = [
            ('dual_energy_subtraction', 'Dual Energy Subtraction'),
            ('adaptive_dual_energy_subtraction', 'Adaptive Dual Energy'),
            ('soft_tissue', 'Soft Tissue Decomposition'),
            ('bone_material', 'Bone Material Decomposition'),
            ('low_energy_enhanced', 'Low Energy Enhanced'),
        ]
        
        for idx, (name_part, title) in enumerate(best_results, start=1):
            if idx >= 6:
                break
            for f in dual_energy_dir.glob(f"*{name_part}*colorized.png"):
                if "iterative" not in f.name or name_part in ['soft_tissue', 'bone_material']:
                    img = cv2.imread(str(f))
                    if img is not None:
                        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        axes[idx].imshow(img_rgb)
                        axes[idx].set_title(title, fontsize=14, fontweight='bold')
                        axes[idx].axis('off')
                        break
    
    plt.suptitle('Best Colorized Results - X-Ray Dual Energy Imaging', 
                 fontsize=18, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"最佳结果图已保�? {output_file}")
    plt.close()


def main():
    """主函�?""
    print("=" * 60)
    print("创建最终彩色结果汇�?)
    print("=" * 60)
    
    # 创建完整汇�?
    create_final_summary(
        colorized_dir="outputs/output_colorized",
        output_file="final_colorized_summary.png"
    )
    
    # 创建最佳结�?
    create_best_results(
        colorized_dir="outputs/output_colorized",
        output_file="best_colorized_results.png"
    )
    
    print("\n" + "=" * 60)
    print("完成�?)
    print("=" * 60)
    print("\n生成的文�?")
    print("  - final_colorized_summary.png: 完整彩色结果汇�?)
    print("  - best_colorized_results.png: 最佳彩色结果展�?)


if __name__ == "__main__":
    main()
