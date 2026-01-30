"""
基于已知材料的元素区�?
根据实际材料（铁、铝、塑料）调整颜色映射和分割算�?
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


class MaterialBasedSegmenter:
    """基于已知材料的区分器"""
    
    def __init__(self):
        self.processor = DualEnergyProcessor()
        
        # 根据实际材料定义颜色映射
        # �?> �?> 塑料（按密度排序�?
        self.material_info = {
            'iron': {
                'name': '铁片',
                'color': [255, 0, 0],      # 红色 - 最高密�?
                'density_range': (0.7, 1.0),  # 高密度范�?
            },
            'aluminum': {
                'name': '铝片',
                'color': [255, 200, 0],    # 金黄�?- 中高密度
                'density_range': (0.4, 0.7),  # 中高密度范围
            },
            'plastic': {
                'name': '塑料',
                'color': [0, 150, 255],   # 天蓝�?- 低密�?
                'density_range': (0.0, 0.4),  # 低密度范�?
            },
        }
    
    def calculate_material_density(self, low_energy: np.ndarray,
                                   high_energy: np.ndarray) -> np.ndarray:
        """
        计算材料密度指标
        在X射线图像中：
        - 高密度材料（铁）吸收更多X射线，显示为暗（低灰度值）
        - 低密度材料（塑料）吸收少，显示为亮（高灰度值）
        """
        # 直接使用图像灰度�?
        # 在归一化的图像中，低�?= 高密度，高�?= 低密�?
        # 所以密�?= 1 - 灰度�?
        density_low = 1.0 - low_energy
        density_high = 1.0 - high_energy
        
        # 高密度材料对低能X射线更敏�?
        # 组合两个能量的密度信�?
        density = density_low * 0.7 + density_high * 0.3
        
        # 归一化到0-1
        eps = 1e-8
        density_norm = (density - density.min()) / (density.max() - density.min() + eps)
        
        return density_norm
    
    def segment_materials(self, low_energy: np.ndarray,
                        high_energy: np.ndarray) -> np.ndarray:
        """
        分割三种材料：铁、铝、塑�?
        使用双能比值和密度特征
        """
        # 计算密度指标（高密度=低灰度值）
        density = self.calculate_material_density(low_energy, high_energy)
        
        # 计算双能比�?
        # 不同材料对低能和高能X射线的吸收不�?
        eps = 1e-8
        low_safe = np.clip(low_energy, eps, 1.0)
        high_safe = np.clip(high_energy, eps, 1.0)
        
        # 计算衰减系数（负对数�?
        attenuation_low = -np.log(low_safe + eps)
        attenuation_high = -np.log(high_safe + eps)
        
        # 双能比值：高原子序数材料在低能下衰减更�?
        ratio = attenuation_low / (attenuation_high + eps)
        ratio_norm = (ratio - ratio.min()) / (ratio.max() - ratio.min() + eps)
        
        # 使用K-means聚类
        try:
            from sklearn.cluster import KMeans
            
            # 特征：密度和双能比�?
            features = np.stack([density.flatten(), ratio_norm.flatten()], axis=1)
            
            # 标准化特�?
            features_mean = features.mean(axis=0)
            features_std = features.std(axis=0) + eps
            features_norm = (features - features_mean) / features_std
            
            kmeans = KMeans(n_clusters=3, random_state=42, n_init=20, max_iter=300)
            labels_flat = kmeans.fit_predict(features_norm)
            labels = labels_flat.reshape(density.shape)
            
            # 根据聚类中心的密度值排序标�?
            centers = kmeans.cluster_centers_
            # 反标准化中心�?
            centers_denorm = centers * features_std + features_mean
            density_centers = centers_denorm[:, 0]  # 第一个特征是密度
            
            # 排序：密度最低的是塑�?0)，中等是�?1)，最高是�?2)
            sorted_indices = np.argsort(density_centers)
            label_map = {sorted_indices[i]: i for i in range(3)}
            
            # 重新映射标签
            labels_remapped = np.zeros_like(labels)
            for old_label, new_label in label_map.items():
                labels_remapped[labels == old_label] = new_label
            labels = labels_remapped
            
            print(f"聚类中心密度�? {density_centers[sorted_indices]}")
            print(f"标签映射: {label_map}")
            
        except ImportError:
            # 如果sklearn不可用，使用分位数阈�?
            # 组合特征
            combined = density * 0.6 + ratio_norm * 0.4
            
            # 使用分位数作为阈�?
            p33 = np.percentile(combined, 33)
            p67 = np.percentile(combined, 67)
            
            labels = np.zeros_like(combined, dtype=np.int32)
            
            # 塑料 - 低密度（最�?3%�?
            labels[combined < p33] = 0
            
            # �?- 中高密度（中�?4%�?
            labels[(combined >= p33) & (combined < p67)] = 1
            
            # �?- 高密度（最�?3%�?
            labels[combined >= p67] = 2
        
        return labels, density
    
    def apply_material_colors(self, labels: np.ndarray) -> np.ndarray:
        """
        应用材料颜色
        """
        colored = np.zeros((*labels.shape, 3), dtype=np.uint8)
        
        # 塑料 - 天蓝�?
        plastic_mask = labels == 0
        colored[plastic_mask] = self.material_info['plastic']['color']
        
        # �?- 金黄�?
        aluminum_mask = labels == 1
        colored[aluminum_mask] = self.material_info['aluminum']['color']
        
        # �?- 红色
        iron_mask = labels == 2
        colored[iron_mask] = self.material_info['iron']['color']
        
        return colored
    
    def refine_segmentation(self, labels: np.ndarray,
                          low_energy: np.ndarray,
                          high_energy: np.ndarray) -> np.ndarray:
        """
        细化分割结果
        对每个标签分别进行形态学操作，避免标签值混�?
        """
        labels_refined = labels.copy()
        
        # 对每个标签分别进行形态学操作
        for label_id in range(3):
            # 创建二值掩�?
            mask = (labels == label_id).astype(np.uint8) * 255
            
            # 闭运算填充小�?
            kernel = np.ones((5, 5), np.uint8)
            mask_closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
            
            # 开运算去除小区�?
            mask_opened = cv2.morphologyEx(mask_closed, cv2.MORPH_OPEN, kernel, iterations=1)
            
            # 更新标签（只更新�?变成255的区域，即新填充的区域）
            new_pixels = (mask_opened > mask)
            labels_refined[new_pixels] = label_id
        
        # 处理重叠区域（如果某个像素被多个标签填充，选择密度最接近的）
        # 先找出重叠区�?
        label_counts = np.zeros_like(labels, dtype=np.int32)
        for label_id in range(3):
            label_counts += (labels_refined == label_id).astype(np.int32)
        
        overlap_mask = label_counts > 1
        
        if np.any(overlap_mask):
            # 对于重叠区域，使用原始标�?
            labels_refined[overlap_mask] = labels[overlap_mask]
        
        # 去除小区域（小于500像素的连通区域）
        for label_id in range(3):
            mask = labels_refined == label_id
            labeled_mask, num_features = measure.label(mask, return_num=True)
            
            for feature_id in range(1, num_features + 1):
                feature_mask = labeled_mask == feature_id
                if np.sum(feature_mask) < 500:  # 小于500像素的区�?
                    # 分配给最近的邻居
                    labels_refined[feature_mask] = self.find_nearest_label(
                        labels_refined, feature_mask, label_id
                    )
        
        return labels_refined
    
    def find_nearest_label(self, labels: np.ndarray, mask: np.ndarray,
                          current_label: int) -> int:
        """找到最近的标签"""
        kernel = np.ones((3, 3), np.uint8)
        dilated = cv2.dilate(mask.astype(np.uint8), kernel, iterations=1)
        boundary = dilated - mask.astype(np.uint8)
        
        boundary_labels = labels[boundary > 0]
        boundary_labels = boundary_labels[boundary_labels != current_label]
        
        if len(boundary_labels) > 0:
            unique, counts = np.unique(boundary_labels, return_counts=True)
            return unique[np.argmax(counts)]
        else:
            return current_label
    
    def process_materials(self, low_energy_path: str, high_energy_path: str) -> dict:
        """
        处理三种材料的分�?
        """
        # 加载图像
        low_img = self.processor.load_image(low_energy_path)
        high_img = self.processor.load_image(high_energy_path)
        
        if low_img is None or high_img is None:
            raise ValueError("图像加载失败")
        
        # 预处�?
        low_processed = self.processor.preprocess_image(low_img)
        high_processed = self.processor.preprocess_image(high_img)
        
        # 自动裁剪X射线成像区域
        if AUTO_CROP_AVAILABLE:
            try:
                bbox = detect_xray_region((low_processed * 255).astype(np.uint8), threshold_ratio=0.1)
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
        
        # 执行材料分割
        labels, density = self.segment_materials(low_processed, high_processed)
        
        # 细化分割
        labels_refined = self.refine_segmentation(
            labels, low_processed, high_processed
        )
        
        # 应用颜色
        colored = self.apply_material_colors(labels)
        colored_refined = self.apply_material_colors(labels_refined)
        
        results = {
            'labels': labels,
            'labels_refined': labels_refined,
            'colored': colored,
            'colored_refined': colored_refined,
            'density': density,
            'low_energy': low_processed,
            'high_energy': high_processed
        }
        
        return results
    
    def create_material_legend(self, output_path: str = None):
        """创建材料图例"""
        fig, ax = plt.subplots(figsize=(10, 2))
        
        materials = ['plastic', 'aluminum', 'iron']
        colors = [
            self.material_info[m]['color'] for m in materials
        ]
        names = [
            self.material_info[m]['name'] for m in materials
        ]
        
        for i, (color, name) in enumerate(zip(colors, names)):
            color_norm = np.array(color) / 255.0
            ax.barh(0, 1, left=i, height=0.8, color=color_norm, 
                   edgecolor='black', linewidth=2)
            ax.text(i + 0.5, 0.4, name, ha='center', va='center',
                   fontsize=14, fontweight='bold', color='white')
        
        ax.set_xlim(0, 3)
        ax.set_ylim(-0.5, 0.5)
        ax.axis('off')
        ax.set_title('材料区分颜色图例', fontsize=16, fontweight='bold', pad=20)
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        else:
            plt.tight_layout()
        
        plt.close()


def process_material_based_segmentation(data_dir: str = "data/叠层效果20-50kv",
                                       output_dir: str = "outputs/output_material_based",
                                       low_voltage: str = "20kv",
                                       high_voltage: str = "50kv",
                                       use_arw: bool = True):
    """
    处理基于已知材料的分�?
    """
    segmenter = MaterialBasedSegmenter()
    
    data_path = Path(data_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 获取图像路径（支持不同的目录结构�?
    # 先尝试直接路�?
    low_dir = data_path / low_voltage
    high_dir = data_path / high_voltage
    
    # 如果不存在，尝试递归查找
    if not low_dir.exists():
        # 递归查找包含该名称的目录
        for root_dir in [data_path, Path(".")]:
            possible_dirs = list(root_dir.rglob(f"*{low_voltage}*"))
            if possible_dirs:
                # 选择是目录的那个
                for d in possible_dirs:
                    if d.is_dir():
                        low_dir = d
                        break
                if low_dir.exists():
                    break
    
    if not high_dir.exists():
        for root_dir in [data_path, Path(".")]:
            possible_dirs = list(root_dir.rglob(f"*{high_voltage}*"))
            if possible_dirs:
                for d in possible_dirs:
                    if d.is_dir():
                        high_dir = d
                        break
                if high_dir.exists():
                    break
    
    print(f"低能目录: {low_dir.resolve()} (存在: {low_dir.exists()})")
    print(f"高能目录: {high_dir.resolve()} (存在: {high_dir.exists()})")
    
    if not low_dir.exists() or not high_dir.exists():
        print(f"错误: 无法找到目录")
        print(f"  数据目录: {data_path.resolve()}")
        print(f"  尝试查找的目�? {low_voltage}, {high_voltage}")
        return
    
    # 查找图像文件（优先ARW，如果没有则用JPG�?
    if use_arw:
        low_files = list(low_dir.glob("*.ARW")) + list(low_dir.glob("*.arw"))
        high_files = list(high_dir.glob("*.ARW")) + list(high_dir.glob("*.arw"))
    
    if not use_arw or not low_files or not high_files:
        # 尝试JPG文件
        low_files = list(low_dir.glob("*.JPG")) + list(low_dir.glob("*.jpg"))
        high_files = list(high_dir.glob("*.JPG")) + list(high_dir.glob("*.jpg"))
    
    if not low_files or not high_files:
        print(f"未找到图像文�? {low_voltage} �?{high_voltage}")
        print(f"  低能目录文件: {list(low_dir.glob('*')) if low_dir.exists() else '目录不存�?}")
        print(f"  高能目录文件: {list(high_dir.glob('*')) if high_dir.exists() else '目录不存�?}")
        return
    
    low_path = low_files[0]
    high_path = high_files[0]
    
    print("=" * 60)
    print("基于已知材料的区分处�?)
    print("=" * 60)
    print(f"低能图像: {low_voltage} - {low_path.name}")
    print(f"高能图像: {high_voltage} - {high_path.name}")
    print("\n材料信息:")
    print("  - 铁片: 红色 (高密�?")
    print("  - 铝片: 金黄�?(中高密度)")
    print("  - 塑料: 天蓝�?(低密�?")
    print()
    
    # 执行材料分割
    print("执行材料分割...")
    results = segmenter.process_materials(
        str(low_path.resolve()),
        str(high_path.resolve())
    )
    
    # 保存结果
    print("保存结果...")
    
    # 保存标签�?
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
    print("创建对比�?..")
    create_material_comparison(results, str(output_path / "material_comparison.png"))
    
    # 创建图例
    segmenter.create_material_legend(str(output_path / "material_legend.png"))
    
    # 统计各材料的面积
    print("\n材料统计（原始标签）:")
    for i, material_key in enumerate(['plastic', 'aluminum', 'iron']):
        material_name = segmenter.material_info[material_key]['name']
        mask = results['labels'] == i
        area = np.sum(mask)
        percentage = area / mask.size * 100
        print(f"  {material_name}: {area} 像素 ({percentage:.2f}%)")
    
    print("\n材料统计（细化后标签�?")
    for i, material_key in enumerate(['plastic', 'aluminum', 'iron']):
        material_name = segmenter.material_info[material_key]['name']
        mask = results['labels_refined'] == i
        area = np.sum(mask)
        percentage = area / mask.size * 100
        print(f"  {material_name}: {area} 像素 ({percentage:.2f}%)")
    
    # 显示标签的唯一�?
    print(f"\n原始标签唯一�? {np.unique(results['labels'])}")
    print(f"细化后标签唯一�? {np.unique(results['labels_refined'])}")
    
    print("\n" + "=" * 60)
    print("处理完成�?)
    print("=" * 60)
    print(f"\n输出目录: {output_path}")
    print("生成的文�?")
    print("  - material_segmentation_refined.png: 材料区分彩色图（推荐�?)
    print("  - material_comparison.png: 对比�?)
    print("  - material_legend.png: 颜色图例")


def create_material_comparison(results: dict, output_path: str):
    """创建材料分割结果对比�?""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 原图（低能）
    axes[0, 0].imshow(results['low_energy'], cmap='gray')
    axes[0, 0].set_title('低能图像', fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')
    
    # 原图（高能）
    axes[0, 1].imshow(results['high_energy'], cmap='gray')
    axes[0, 1].set_title('高能图像', fontsize=12, fontweight='bold')
    axes[0, 1].axis('off')
    
    # 密度�?
    axes[0, 2].imshow(results['density'], cmap='jet')
    axes[0, 2].set_title('材料密度�?, fontsize=12, fontweight='bold')
    axes[0, 2].axis('off')
    
    # 材料标签
    axes[1, 0].imshow(results['labels'], cmap='tab10')
    axes[1, 0].set_title('材料标签（原始）', fontsize=12, fontweight='bold')
    axes[1, 0].axis('off')
    
    # 材料区分（原始）
    axes[1, 1].imshow(results['colored'])
    axes[1, 1].set_title('材料区分（原始）', fontsize=12, fontweight='bold')
    axes[1, 1].axis('off')
    
    # 材料区分（细化后�?
    axes[1, 2].imshow(results['colored_refined'])
    axes[1, 2].set_title('材料区分（细化后�?, fontsize=12, fontweight='bold')
    axes[1, 2].axis('off')
    
    plt.suptitle('材料区分结果对比 - 铁片/铝片/塑料', fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"对比图已保存: {output_path}")


def main():
    """主函�?""
    import argparse
    
    parser = argparse.ArgumentParser(description='基于已知材料的区分处�?)
    parser.add_argument('--low', type=str, default='20kv', help='低能电压')
    parser.add_argument('--high', type=str, default='50kv', help='高能电压')
    parser.add_argument('--output', type=str, default='outputs/output_material_based',
                       help='输出目录')
    parser.add_argument('--data-dir', type=str, default=None,
                       help='数据目录（默认自动检测）')
    
    args = parser.parse_args()
    
    # 自动检测数据目�?
    if args.data_dir is None:
        # 尝试常见的数据目�?
        possible_dirs = [
            "data/叠层效果20-50kv",
            "data/旋转30-35kV",
            "旋转30-35kv",
        ]
        data_dir = None
        for dir_name in possible_dirs:
            if Path(dir_name).exists():
                data_dir = dir_name
                break
        if data_dir is None:
            print("错误: 未找到数据目录，请使�?--data-dir 指定")
            return
    else:
        data_dir = args.data_dir
    
    process_material_based_segmentation(
        data_dir=data_dir,
        output_dir=args.output,
        low_voltage=args.low,
        high_voltage=args.high
    )


if __name__ == "__main__":
    main()
