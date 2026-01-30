"""
材料/元素区分和伪彩色映射
基于X射线双能成像区分不同元素/材料，并用不同颜色标�?
"""

import numpy as np
import cv2
from pathlib import Path
from scipy import ndimage
from skimage import segmentation, morphology, measure
from scripts.dual_energy_processing import DualEnergyProcessor
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import matplotlib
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


class MaterialSegmenter:
    """材料/元素区分�?""
    
    def __init__(self):
        self.processor = DualEnergyProcessor()
        
        # 定义不同材料/元素的颜色映�?
        # 基于X射线吸收特性，不同元素会有不同的双能比�?
        self.material_colors = {
            'low_density': (0, 0, 255),      # 蓝色 - 低密度材料（如空气、塑料）
            'medium_density': (0, 255, 0),   # 绿色 - 中等密度（如软组织、水�?
            'high_density': (255, 255, 0),   # 黄色 - 高密度（如骨骼、金属）
            'very_high_density': (255, 0, 0), # 红色 - 极高密度（如重金属）
            'unknown': (128, 128, 128),      # 灰色 - 未知材料
        }
        
        # 创建彩色映射�?
        self.create_colormap()
    
    def create_colormap(self):
        """创建材料区分彩色映射"""
        # 定义5种材料的颜色（从低密度到高密度）
        colors = [
            [0, 0, 1.0],      # 蓝色 - 低密�?
            [0, 1.0, 0],      # 绿色 - 中低密度
            [1.0, 1.0, 0],    # 黄色 - 中高密度
            [1.0, 0.5, 0],    # 橙色 - 高密�?
            [1.0, 0, 0],      # 红色 - 极高密度
        ]
        self.material_cmap = ListedColormap(colors, name='material')
    
    def calculate_dual_energy_ratio(self, low_energy: np.ndarray, 
                                    high_energy: np.ndarray) -> np.ndarray:
        """
        计算双能比�?
        不同材料对低能和高能X射线的吸收不同，比值可以区分材�?
        """
        # 避免除零
        eps = 1e-8
        low_safe = np.clip(low_energy, eps, 1.0)
        high_safe = np.clip(high_energy, eps, 1.0)
        
        # 计算比值（低能/高能�?
        ratio = low_safe / (high_safe + eps)
        
        # 归一�?
        ratio_norm = (ratio - ratio.min()) / (ratio.max() - ratio.min() + eps)
        
        return ratio_norm
    
    def segment_by_density(self, low_energy: np.ndarray,
                          high_energy: np.ndarray,
                          n_materials: int = 5) -> np.ndarray:
        """
        基于密度进行材料分割
        使用双能比值和强度信息进行分割
        """
        # 计算双能比�?
        ratio = self.calculate_dual_energy_ratio(low_energy, high_energy)
        
        # 计算平均强度（作为密度指标）
        intensity = (low_energy + high_energy) / 2.0
        
        # 组合特征：比值和强度
        # 使用K-means或阈值分�?
        features = np.stack([ratio, intensity], axis=-1)
        features_flat = features.reshape(-1, 2)
        
        # 归一化特�?
        features_norm = (features_flat - features_flat.min(axis=0)) / \
                       (features_flat.max(axis=0) - features_flat.min(axis=0) + 1e-8)
        
        # 使用阈值分割（更稳定）
        # 基于比值和强度组合进行分割
        combined = ratio * 0.6 + intensity * 0.4
        
        # 分位数分�?
        thresholds = np.percentile(combined, np.linspace(0, 100, n_materials + 1))
        
        # 创建分割标签
        labels = np.zeros_like(combined, dtype=np.int32)
        for i in range(n_materials):
            mask = (combined >= thresholds[i]) & (combined < thresholds[i+1])
            if i == n_materials - 1:  # 最后一个包含最大�?
                mask = combined >= thresholds[i]
            labels[mask] = i
        
        return labels
    
    def segment_by_ratio_clustering(self, low_energy: np.ndarray,
                                   high_energy: np.ndarray,
                                   n_clusters: int = 5) -> np.ndarray:
        """
        基于双能比值的聚类分割
        """
        from sklearn.cluster import KMeans
        
        # 计算双能比�?
        ratio = self.calculate_dual_energy_ratio(low_energy, high_energy)
        intensity = (low_energy + high_energy) / 2.0
        
        # 准备特征
        features = np.stack([ratio.flatten(), intensity.flatten()], axis=1)
        
        # K-means聚类
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels_flat = kmeans.fit_predict(features)
        
        # 重塑为图像形�?
        labels = labels_flat.reshape(ratio.shape)
        
        # 根据平均强度排序标签（从低密度到高密度）
        label_order = []
        for i in range(n_clusters):
            mask = labels == i
            if np.any(mask):
                mean_intensity = np.mean(intensity[mask])
                label_order.append((mean_intensity, i))
        
        label_order.sort()
        label_map = {old: new for new, (_, old) in enumerate(label_order)}
        
        # 重新映射标签
        labels_remapped = np.zeros_like(labels)
        for old_label, new_label in label_map.items():
            labels_remapped[labels == old_label] = new_label
        
        return labels_remapped
    
    def apply_material_colors(self, labels: np.ndarray) -> np.ndarray:
        """
        为材料标签应用颜�?
        """
        n_materials = labels.max() + 1
        colored = np.zeros((*labels.shape, 3), dtype=np.uint8)
        
        # 为每个材料分配颜�?
        for i in range(n_materials):
            mask = labels == i
            
            # 根据材料数量选择颜色（高对比度方案）
            if n_materials <= 5:
                # 使用预定义的高对比度颜色映射
                color_idx = min(i, 4)
                colors_list = [
                    [0, 0, 255],      # 蓝色 - 最低密�?
                    [0, 255, 255],    # 青色 - 低密度（改为青色，与蓝色区分明显�?
                    [0, 255, 128],    # 青绿 - 中低密度
                    [255, 200, 0],    # 金黄�?- 中高密度（改为金黄色，区分明显）
                    [255, 0, 0],      # 红色 - 高密�?
                ]
                color = colors_list[color_idx]
            else:
                # 使用HSV颜色空间生成更多颜色
                hue = int(180 * i / n_materials)
                color_hsv = np.uint8([[[hue, 255, 255]]])
                color_bgr = cv2.cvtColor(color_hsv, cv2.COLOR_HSV2BGR)[0, 0]
                color = color_bgr.tolist()
            
            colored[mask] = color
        
        return colored
    
    def segment_materials(self, low_energy_path: str, high_energy_path: str,
                         method: str = 'ratio_clustering',
                         n_materials: int = 5) -> dict:
        """
        分割材料并生成彩色区分图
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
        
        # 计算双能比�?
        ratio = self.calculate_dual_energy_ratio(low_processed, high_processed)
        
        # 材料分割
        if method == 'ratio_clustering':
            try:
                labels = self.segment_by_ratio_clustering(
                    low_processed, high_processed, n_clusters=n_materials
                )
            except ImportError:
                print("警告: sklearn未安装，使用阈值分割方�?)
                labels = self.segment_by_density(
                    low_processed, high_processed, n_materials=n_materials
                )
        else:
            labels = self.segment_by_density(
                low_processed, high_processed, n_materials=n_materials
            )
        
        # 应用颜色
        colored = self.apply_material_colors(labels)
        
        # 后处理：形态学操作去除噪声
        labels_cleaned = self.clean_labels(labels)
        colored_cleaned = self.apply_material_colors(labels_cleaned)
        
        results = {
            'labels': labels,
            'labels_cleaned': labels_cleaned,
            'colored': colored,
            'colored_cleaned': colored_cleaned,
            'ratio': ratio,
            'n_materials': n_materials
        }
        
        return results
    
    def clean_labels(self, labels: np.ndarray, min_size: int = 100) -> np.ndarray:
        """
        清理标签：去除小区域，填充孔�?
        """
        labels_cleaned = labels.copy()
        
        # 去除小区�?
        for label_id in np.unique(labels):
            mask = labels == label_id
            labeled_mask, num_features = measure.label(mask, return_num=True)
            
            for feature_id in range(1, num_features + 1):
                feature_mask = labeled_mask == feature_id
                if np.sum(feature_mask) < min_size:
                    # 将小区域分配给最近的邻居
                    labels_cleaned[feature_mask] = self.find_nearest_label(
                        labels, feature_mask, label_id
                    )
        
        # 形态学闭运算填充小�?
        for label_id in np.unique(labels_cleaned):
            mask = (labels_cleaned == label_id).astype(np.uint8)
            kernel = np.ones((3, 3), np.uint8)
            mask_closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
            labels_cleaned[mask_closed > 0] = label_id
        
        return labels_cleaned
    
    def find_nearest_label(self, labels: np.ndarray, mask: np.ndarray, 
                          current_label: int) -> int:
        """找到最近的标签"""
        # 找到mask的边�?
        kernel = np.ones((3, 3), np.uint8)
        dilated = cv2.dilate(mask.astype(np.uint8), kernel, iterations=1)
        boundary = dilated - mask.astype(np.uint8)
        
        # 找到边界上的标签
        boundary_labels = labels[boundary > 0]
        boundary_labels = boundary_labels[boundary_labels != current_label]
        
        if len(boundary_labels) > 0:
            # 返回最常见的标�?
            unique, counts = np.unique(boundary_labels, return_counts=True)
            return unique[np.argmax(counts)]
        else:
            return current_label
    
    def create_material_legend(self, n_materials: int, output_path: str = None):
        """创建材料图例"""
        fig, ax = plt.subplots(figsize=(8, 2))
        
        colors_list = [
            [0, 0, 255],      # 蓝色 - 低密�?
            [0, 255, 255],    # 青色 - 中低密度（改为青色）
            [0, 255, 128],    # 青绿 - 中密�?
            [255, 200, 0],    # 金黄�?- 中高密度（改为金黄色�?
            [255, 0, 0],      # 红色 - 极高密度
        ]
        
        labels_text = [
            '低密度材�?- 蓝色',
            '中低密度材料 - 青色',
            '中密度材�?- 青绿',
            '中高密度材料 - 金黄',
            '极高密度材料 - 红色'
        ]
        
        for i in range(min(n_materials, 5)):
            color = np.array(colors_list[i]) / 255.0
            ax.barh(0, 1, left=i, height=0.8, color=color, edgecolor='black')
            ax.text(i + 0.5, 0.4, labels_text[i], ha='center', va='center',
                   fontsize=12, fontweight='bold')
        
        ax.set_xlim(0, n_materials)
        ax.set_ylim(-0.5, 0.5)
        ax.axis('off')
        ax.set_title('材料区分颜色图例', fontsize=14, fontweight='bold', pad=20)
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        else:
            plt.tight_layout()
        
        plt.close()


def process_material_segmentation(data_dir: str = "data/叠层效果20-50kv",
                                  output_dir: str = "outputs/output_material_segmentation",
                                  low_voltage: str = "20kv",
                                  high_voltage: str = "50kv",
                                  n_materials: int = 5):
    """
    处理材料分割
    """
    segmenter = MaterialSegmenter()
    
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
    print("材料/元素区分处理")
    print("=" * 60)
    print(f"低能图像: {low_voltage} - {low_path.name}")
    print(f"高能图像: {high_voltage} - {high_path.name}")
    print(f"材料数量: {n_materials}")
    print()
    
    # 执行材料分割
    print("执行材料分割...")
    results = segmenter.segment_materials(
        str(low_path.resolve()),
        str(high_path.resolve()),
        method='ratio_clustering',
        n_materials=n_materials
    )
    
    # 保存结果
    print("保存结果...")
    
    # 保存标签图（灰度�?
    cv2.imwrite(
        str(output_path / "material_labels.png"),
        (results['labels'] * 255 / results['n_materials']).astype(np.uint8)
    )
    
    cv2.imwrite(
        str(output_path / "material_labels_cleaned.png"),
        (results['labels_cleaned'] * 255 / results['n_materials']).astype(np.uint8)
    )
    
    # 保存彩色区分�?
    colored_bgr = cv2.cvtColor(results['colored'], cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(output_path / "material_segmentation.png"), colored_bgr)
    
    colored_cleaned_bgr = cv2.cvtColor(results['colored_cleaned'], cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(output_path / "material_segmentation_cleaned.png"), colored_cleaned_bgr)
    
    # 保存双能比值图
    ratio_uint8 = (results['ratio'] * 255).astype(np.uint8)
    cv2.imwrite(str(output_path / "dual_energy_ratio.png"), ratio_uint8)
    
    # 创建对比�?
    print("创建对比�?..")
    create_segmentation_comparison(results, str(output_path / "material_comparison.png"))
    
    # 创建图例
    segmenter.create_material_legend(
        n_materials, 
        str(output_path / "material_legend.png")
    )
    
    print("\n" + "=" * 60)
    print("处理完成�?)
    print("=" * 60)
    print(f"\n输出目录: {output_path}")
    print("生成的文�?")
    print("  - material_segmentation.png: 材料区分彩色�?)
    print("  - material_segmentation_cleaned.png: 清理后的材料区分�?)
    print("  - material_labels.png: 材料标签�?)
    print("  - material_comparison.png: 对比�?)
    print("  - material_legend.png: 颜色图例")


def create_segmentation_comparison(results: dict, output_path: str):
    """创建分割结果对比�?""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 原图（低能）
    axes[0, 0].imshow(results.get('low_energy', np.zeros((100, 100))), cmap='gray')
    axes[0, 0].set_title('低能图像', fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')
    
    # 原图（高能）
    axes[0, 1].imshow(results.get('high_energy', np.zeros((100, 100))), cmap='gray')
    axes[0, 1].set_title('高能图像', fontsize=12, fontweight='bold')
    axes[0, 1].axis('off')
    
    # 双能比�?
    axes[0, 2].imshow(results['ratio'], cmap='jet')
    axes[0, 2].set_title('双能比�?, fontsize=12, fontweight='bold')
    axes[0, 2].axis('off')
    
    # 材料标签
    axes[1, 0].imshow(results['labels'], cmap='tab10')
    axes[1, 0].set_title('材料标签（原始）', fontsize=12, fontweight='bold')
    axes[1, 0].axis('off')
    
    # 材料区分（原始）
    axes[1, 1].imshow(results['colored'])
    axes[1, 1].set_title('材料区分（原始）', fontsize=12, fontweight='bold')
    axes[1, 1].axis('off')
    
    # 材料区分（清理后�?
    axes[1, 2].imshow(results['colored_cleaned'])
    axes[1, 2].set_title('材料区分（清理后�?, fontsize=12, fontweight='bold')
    axes[1, 2].axis('off')
    
    plt.suptitle('材料/元素区分结果对比', fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"对比图已保存: {output_path}")


def main():
    """主函�?""
    import argparse
    
    parser = argparse.ArgumentParser(description='材料/元素区分处理')
    parser.add_argument('--low', type=str, default='20kv', help='低能电压')
    parser.add_argument('--high', type=str, default='50kv', help='高能电压')
    parser.add_argument('--n-materials', type=int, default=5, help='材料数量')
    parser.add_argument('--output', type=str, default='outputs/output_material_segmentation',
                       help='输出目录')
    
    args = parser.parse_args()
    
    process_material_segmentation(
        data_dir="data/叠层效果20-50kv",
        output_dir=args.output,
        low_voltage=args.low,
        high_voltage=args.high,
        n_materials=args.n_materials
    )


if __name__ == "__main__":
    main()
