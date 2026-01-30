"""
增强的元�?材料区分
更精细地识别和区分不同元素，使用更先进的算法
"""

import numpy as np
import cv2
from pathlib import Path
from scipy import ndimage
from skimage import measure, morphology, filters
from scripts.dual_energy_processing import DualEnergyProcessor
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
try:
    from scripts import chinese_font_config
except ImportError:
    pass

# 导入自动裁剪功能
try:
    from scripts.auto_crop_xray_region import detect_xray_region, crop_xray_region
    AUTO_CROP_AVAILABLE = True
except ImportError:
    AUTO_CROP_AVAILABLE = False
    print("警告: 自动裁剪模块未找�?)


class EnhancedElementSegmenter:
    """增强的元素区分器"""
    
    def __init__(self):
        self.processor = DualEnergyProcessor()
        
        # 定义高对比度颜色方案（支持更多元素）
        # 使用HSV色彩空间确保颜色区分明显，特别是元素3�?
        self.element_colors = {
            0: [0, 0, 255],        # 蓝色 - 最低密�?
            1: [0, 255, 255],      # 青色 - 低密�?
            2: [0, 255, 128],      # 青绿 - 中低密度
            3: [0, 200, 255],      # 天蓝�?- 中密度（改为天蓝色，与元�?明显区分�?
            4: [255, 180, 0],      # 金黄�?- 中高密度（改为金黄色，与元素3明显区分�?
            5: [255, 100, 0],      # 橙红�?- 高密�?
            6: [255, 0, 0],        # 红色 - 很高密度
            7: [255, 0, 150],      # 粉红 - 极高密度
            8: [150, 0, 255],      # 紫色 - 最高密�?
        }
    
    def calculate_effective_atomic_number(self, low_energy: np.ndarray,
                                          high_energy: np.ndarray) -> np.ndarray:
        """
        计算有效原子序数（Zeff�?
        基于双能成像理论，不同元素有不同的有效原子序�?
        """
        eps = 1e-8
        low_safe = np.clip(low_energy, eps, 1.0)
        high_safe = np.clip(high_energy, eps, 1.0)
        
        # 计算衰减系数�?
        # μ_low / μ_high 与原子序数相�?
        attenuation_ratio = -np.log(low_safe + eps) / (-np.log(high_safe + eps) + eps)
        
        # 归一化到0-1范围
        ratio_norm = (attenuation_ratio - attenuation_ratio.min()) / \
                    (attenuation_ratio.max() - attenuation_ratio.min() + eps)
        
        return ratio_norm
    
    def segment_by_effective_z(self, low_energy: np.ndarray,
                               high_energy: np.ndarray,
                               n_elements: int = 6) -> np.ndarray:
        """
        基于有效原子序数进行分割
        """
        # 计算有效原子序数
        zeff = self.calculate_effective_atomic_number(low_energy, high_energy)
        
        # 计算强度（作为辅助特征）
        intensity = (low_energy + high_energy) / 2.0
        
        # 组合特征：有效Z和强�?
        combined = zeff * 0.7 + intensity * 0.3
        
        # 使用自适应阈值分�?
        # 基于直方图的多阈值分�?
        hist, bins = np.histogram(combined.flatten(), bins=256)
        
        # 找到峰值作为分割点
        from scipy.signal import find_peaks
        peaks, _ = find_peaks(hist, distance=20, height=hist.max() * 0.1)
        
        # 如果峰值不够，使用分位�?
        if len(peaks) < n_elements - 1:
            thresholds = np.percentile(combined, np.linspace(0, 100, n_elements + 1))
        else:
            # 使用峰值对应的值作为阈�?
            peak_values = bins[peaks[:n_elements-1]]
            thresholds = np.concatenate([[combined.min()], 
                                       np.sort(peak_values), 
                                       [combined.max()]])
        
        # 创建标签
        labels = np.zeros_like(combined, dtype=np.int32)
        for i in range(n_elements):
            if i == 0:
                mask = combined <= thresholds[i+1]
            elif i == n_elements - 1:
                mask = combined > thresholds[i]
            else:
                mask = (combined > thresholds[i]) & (combined <= thresholds[i+1])
            labels[mask] = i
        
        return labels, zeff
    
    def apply_element_colors(self, labels: np.ndarray, n_elements: int) -> np.ndarray:
        """
        为不同元素应用不同颜�?
        """
        colored = np.zeros((*labels.shape, 3), dtype=np.uint8)
        
        # 为每个元素分配颜�?
        for i in range(n_elements):
            mask = labels == i
            
            if i < len(self.element_colors):
                color = self.element_colors[i]
            else:
                # 使用HSV生成更多颜色
                hue = int(180 * i / n_elements)
                color_hsv = np.uint8([[[hue, 255, 255]]])
                color_bgr = cv2.cvtColor(color_hsv, cv2.COLOR_HSV2BGR)[0, 0]
                color = color_bgr.tolist()
            
            colored[mask] = color
        
        return colored
    
    def refine_segmentation(self, labels: np.ndarray, 
                           low_energy: np.ndarray,
                           high_energy: np.ndarray) -> np.ndarray:
        """
        细化分割结果
        使用边缘信息和区域生�?
        """
        # 计算边缘
        edges_low = filters.sobel(low_energy)
        edges_high = filters.sobel(high_energy)
        edges = (edges_low + edges_high) / 2.0
        
        # 在边缘处保持边界
        edge_mask = edges > np.percentile(edges, 90)
        
        # 形态学操作平滑区域
        labels_uint8 = (labels * 255 / labels.max()).astype(np.uint8)
        
        # 闭运算填充小�?
        kernel = np.ones((3, 3), np.uint8)
        labels_closed = cv2.morphologyEx(labels_uint8, cv2.MORPH_CLOSE, kernel, iterations=2)
        
        # 开运算去除小区�?
        labels_opened = cv2.morphologyEx(labels_closed, cv2.MORPH_OPEN, kernel, iterations=1)
        
        # 转换回标�?
        labels_refined = (labels_opened * labels.max() / 255).astype(np.int32)
        
        return labels_refined
    
    def segment_elements(self, low_energy_path: str, high_energy_path: str,
                        n_elements: int = 6) -> dict:
        """
        分割不同元素
        """
        # 加载图像
        low_img = self.processor.load_image(low_energy_path)
        high_img = self.processor.load_image(high_energy_path)
        
        if low_img is None or high_img is None:
            raise ValueError("图像加载失败")
        
        # 预处�?
        low_processed = self.processor.preprocess_image(low_img)
        high_processed = self.processor.preprocess_image(high_img)
        
        # 自动裁剪X射线成像区域（如果可用）
        if AUTO_CROP_AVAILABLE:
            try:
                # 检测有效区�?
                bbox = detect_xray_region((low_processed * 255).astype(np.uint8), threshold_ratio=0.1)
                # 裁剪
                low_processed, _ = crop_xray_region(low_processed, bbox)
                high_processed, _ = crop_xray_region(high_processed, bbox)
                print(f"已自动裁剪X射线成像区域: {bbox}")
            except Exception as e:
                print(f"自动裁剪失败，使用完整图�? {e}")
        
        # 确保尺寸一�?
        if low_processed.shape != high_processed.shape:
            h, w = min(low_processed.shape[0], high_processed.shape[0]), \
                   min(low_processed.shape[1], high_processed.shape[1])
            low_processed = cv2.resize(low_processed, (w, h))
            high_processed = cv2.resize(high_processed, (w, h))
        
        # 执行分割
        labels, zeff = self.segment_by_effective_z(
            low_processed, high_processed, n_elements=n_elements
        )
        
        # 细化分割
        labels_refined = self.refine_segmentation(
            labels, low_processed, high_processed
        )
        
        # 应用颜色
        colored = self.apply_element_colors(labels, n_elements)
        colored_refined = self.apply_element_colors(labels_refined, n_elements)
        
        results = {
            'labels': labels,
            'labels_refined': labels_refined,
            'colored': colored,
            'colored_refined': colored_refined,
            'zeff': zeff,
            'low_energy': low_processed,
            'high_energy': high_processed,
            'n_elements': n_elements
        }
        
        return results
    
    def create_element_legend(self, n_elements: int, output_path: str = None):
        """创建元素图例"""
        fig, ax = plt.subplots(figsize=(12, 2))
        
        labels_text = [
            '元素1 (最低密�? - 蓝色',
            '元素2 (低密�? - 青色',
            '元素3 (中低密度) - 青绿',
            '元素4 (中密�? - 天蓝',
            '元素5 (中高密度) - 金黄',
            '元素6 (高密�? - 橙红',
            '元素7 (很高密度) - 红色',
            '元素8 (极高密度) - 粉红',
            '元素9 (最高密�? - 紫色',
        ]
        
        for i in range(min(n_elements, 9)):
            if i < len(self.element_colors):
                color = np.array(self.element_colors[i]) / 255.0
            else:
                hue = 180 * i / n_elements
                color_hsv = np.array([[[hue, 255, 255]]], dtype=np.uint8)
                color_bgr = cv2.cvtColor(color_hsv, cv2.COLOR_HSV2BGR)[0, 0]
                color = color_bgr / 255.0
            
            ax.barh(0, 1, left=i, height=0.8, color=color, edgecolor='black', linewidth=2)
            ax.text(i + 0.5, 0.4, labels_text[i] if i < len(labels_text) else f'元素{i+1}',
                   ha='center', va='center', fontsize=11, fontweight='bold', color='white')
        
        ax.set_xlim(0, n_elements)
        ax.set_ylim(-0.5, 0.5)
        ax.axis('off')
        ax.set_title('元素区分颜色图例', fontsize=14, fontweight='bold', pad=20)
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        else:
            plt.tight_layout()
        
        plt.close()


def process_enhanced_segmentation(data_dir: str = "data/叠层效果20-50kv",
                                  output_dir: str = "outputs/output_element_segmentation",
                                  low_voltage: str = "20kv",
                                  high_voltage: str = "50kv",
                                  n_elements: int = 6):
    """
    处理增强的元素分�?
    """
    segmenter = EnhancedElementSegmenter()
    
    data_path = Path(data_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 获取图像路径
    low_dir = data_path / low_voltage
    high_dir = data_path / high_voltage
    
    low_arw = list(low_dir.glob("*.ARW")) + list(low_dir.glob("*.arw"))
    high_arw = list(high_dir.glob("*.ARW")) + list(high_dir.glob("*.arw"))
    
    if not low_arw or not high_arw:
        print(f"未找到ARW文件: {low_voltage} �?{high_voltage}")
        return
    
    low_path = low_arw[0]
    high_path = high_arw[0]
    
    print("=" * 60)
    print("增强元素区分处理")
    print("=" * 60)
    print(f"低能图像: {low_voltage} - {low_path.name}")
    print(f"高能图像: {high_voltage} - {high_path.name}")
    print(f"元素数量: {n_elements}")
    print()
    
    # 执行元素分割
    print("执行元素分割...")
    results = segmenter.segment_elements(
        str(low_path.resolve()),
        str(high_path.resolve()),
        n_elements=n_elements
    )
    
    # 保存结果
    print("保存结果...")
    
    # 保存标签�?
    cv2.imwrite(
        str(output_path / "element_labels.png"),
        (results['labels'] * 255 / results['n_elements']).astype(np.uint8)
    )
    
    cv2.imwrite(
        str(output_path / "element_labels_refined.png"),
        (results['labels_refined'] * 255 / results['n_elements']).astype(np.uint8)
    )
    
    # 保存彩色区分�?
    colored_bgr = cv2.cvtColor(results['colored'], cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(output_path / "element_segmentation.png"), colored_bgr)
    
    colored_refined_bgr = cv2.cvtColor(results['colored_refined'], cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(output_path / "element_segmentation_refined.png"), colored_refined_bgr)
    
    # 保存有效原子序数�?
    zeff_uint8 = (results['zeff'] * 255).astype(np.uint8)
    cv2.imwrite(str(output_path / "effective_atomic_number.png"), zeff_uint8)
    
    # 创建对比�?
    print("创建对比�?..")
    create_element_comparison(results, str(output_path / "element_comparison.png"))
    
    # 创建图例
    segmenter.create_element_legend(
        n_elements, 
        str(output_path / "element_legend.png")
    )
    
    print("\n" + "=" * 60)
    print("处理完成�?)
    print("=" * 60)
    print(f"\n输出目录: {output_path}")
    print("生成的文�?")
    print("  - element_segmentation.png: 元素区分彩色�?)
    print("  - element_segmentation_refined.png: 细化后的元素区分�?)
    print("  - element_labels.png: 元素标签�?)
    print("  - element_comparison.png: 对比�?)
    print("  - element_legend.png: 颜色图例")


def create_element_comparison(results: dict, output_path: str):
    """创建元素分割结果对比�?""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 原图（低能）
    axes[0, 0].imshow(results['low_energy'], cmap='gray')
    axes[0, 0].set_title('低能图像', fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')
    
    # 原图（高能）
    axes[0, 1].imshow(results['high_energy'], cmap='gray')
    axes[0, 1].set_title('高能图像', fontsize=12, fontweight='bold')
    axes[0, 1].axis('off')
    
    # 有效原子序数
    axes[0, 2].imshow(results['zeff'], cmap='jet')
    axes[0, 2].set_title('有效原子序数 (Zeff)', fontsize=12, fontweight='bold')
    axes[0, 2].axis('off')
    
    # 元素标签
    axes[1, 0].imshow(results['labels'], cmap='tab10')
    axes[1, 0].set_title('元素标签（原始）', fontsize=12, fontweight='bold')
    axes[1, 0].axis('off')
    
    # 元素区分（原始）
    axes[1, 1].imshow(results['colored'])
    axes[1, 1].set_title('元素区分（原始）', fontsize=12, fontweight='bold')
    axes[1, 1].axis('off')
    
    # 元素区分（细化后�?
    axes[1, 2].imshow(results['colored_refined'])
    axes[1, 2].set_title('元素区分（细化后�?, fontsize=12, fontweight='bold')
    axes[1, 2].axis('off')
    
    plt.suptitle('元素/材料区分结果对比', fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"对比图已保存: {output_path}")


def main():
    """主函�?""
    import argparse
    
    parser = argparse.ArgumentParser(description='增强元素/材料区分处理')
    parser.add_argument('--low', type=str, default='20kv', help='低能电压')
    parser.add_argument('--high', type=str, default='50kv', help='高能电压')
    parser.add_argument('--n-elements', type=int, default=6, help='元素数量')
    parser.add_argument('--output', type=str, default='outputs/output_element_segmentation',
                       help='输出目录')
    
    args = parser.parse_args()
    
    process_enhanced_segmentation(
        data_dir="data/叠层效果20-50kv",
        output_dir=args.output,
        low_voltage=args.low,
        high_voltage=args.high,
        n_elements=args.n_elements
    )


if __name__ == "__main__":
    main()
