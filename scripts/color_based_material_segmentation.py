"""
基于颜色的材料区�?
利用彩色相机拍摄的原始颜色信息来区分不同材料
根据发光光谱特征进行材料识别
"""

import numpy as np
import cv2
from pathlib import Path
from scipy import ndimage
from skimage import measure, morphology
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


class ColorBasedMaterialSegmenter:
    """基于颜色的材料区分器"""
    
    def __init__(self):
        self.processor = DualEnergyProcessor()
        
        # 根据光谱信息定义材料特征
        # Film-GC: 红色发光，在615-620nm有强峰（对应RGB中的红色通道�?
        # GC: 绿色发光，在545nm有峰（对应RGB中的绿色通道�?
        # BGO: 几乎不发光（低强度）
        
        self.material_info = {
            'film_gc': {
                'name': 'Film-GC (上层)',
                'color': [255, 0, 0],      # 红色 - 强红色发�?
                'rgb_range': {
                    'r': (0.6, 1.0),      # 红色通道�?
                    'g': (0.0, 0.4),      # 绿色通道�?
                    'b': (0.0, 0.3),      # 蓝色通道�?
                }
            },
            'gc': {
                'name': 'GC (下层)',
                'color': [0, 255, 0],      # 绿色 - 绿色发光
                'rgb_range': {
                    'r': (0.0, 0.5),      # 红色通道中等
                    'g': (0.5, 1.0),      # 绿色通道�?
                    'b': (0.0, 0.4),      # 蓝色通道�?
                }
            },
            'bgo': {
                'name': 'BGO (背景)',
                'color': [128, 128, 128],  # 灰色 - 几乎不发�?
                'rgb_range': {
                    'r': (0.0, 0.3),      # 所有通道都弱
                    'g': (0.0, 0.3),
                    'b': (0.0, 0.3),
                }
            },
        }
    
    def load_color_image(self, image_path: str) -> np.ndarray:
        """
        加载彩色图像（保持RGB信息�?
        """
        path = Path(image_path)
        
        # 确保路径存在
        if not path.exists():
            # 尝试使用绝对路径
            abs_path = Path(image_path).resolve()
            if abs_path.exists():
                path = abs_path
            else:
                # 尝试在当前目录下查找
                possible_files = list(Path(".").rglob(path.name))
                if possible_files:
                    path = possible_files[0]
                else:
                    raise FileNotFoundError(f"图像文件不存�? {image_path}")
        
        if path.suffix.upper() == '.ARW':
            # 处理Sony RAW格式
            try:
                import rawpy
                with rawpy.imread(str(path)) as raw:
                    rgb = raw.postprocess(
                        use_camera_wb=True,
                        half_size=False,
                        no_auto_bright=True,
                        output_bps=16
                    )
                    # 归一化到0-1
                    rgb_norm = rgb.astype(np.float32) / 65535.0
                    return rgb_norm
            except Exception as e:
                print(f"ARW读取失败: {e}")
                return None
        else:
            # 读取JPG/PNG等格式（彩色�?
            # 使用numpy读取，避免路径编码问�?
            try:
                img = cv2.imread(str(path.resolve()), cv2.IMREAD_COLOR)
            except:
                # 如果resolve失败，尝试直接使用路�?
                img = cv2.imread(str(path), cv2.IMREAD_COLOR)
            
            if img is None:
                # 尝试使用numpy和PIL作为备�?
                try:
                    from PIL import Image
                    pil_img = Image.open(str(path.resolve()))
                    img = np.array(pil_img)
                    if len(img.shape) == 3 and img.shape[2] == 3:
                        # PIL默认是RGB，cv2是BGR，需要转�?
                        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                except Exception as e:
                    raise ValueError(f"无法读取图像: {path.resolve()}, 错误: {e}")
            
            if img is None:
                raise ValueError(f"无法读取图像: {path.resolve()}")
            
            # 转换为RGB并归一�?
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img_norm = img_rgb.astype(np.float32) / 255.0
            return img_norm
    
    def analyze_color_features(self, rgb_img: np.ndarray) -> dict:
        """
        分析颜色特征
        根据RGB通道的强度来识别材料
        """
        r, g, b = rgb_img[:, :, 0], rgb_img[:, :, 1], rgb_img[:, :, 2]
        
        # 计算颜色特征
        # 1. 红色强度（Film-GC特征�?
        red_intensity = r
        
        # 2. 绿色强度（GC特征�?
        green_intensity = g
        
        # 3. 总强�?
        total_intensity = (r + g + b) / 3.0
        
        # 4. 红色/绿色比值（区分Film-GC和GC�?
        eps = 1e-8
        red_green_ratio = red_intensity / (green_intensity + eps)
        
        # 5. 红色/总强度比�?
        red_total_ratio = red_intensity / (total_intensity + eps)
        
        # 6. 绿色/总强度比�?
        green_total_ratio = green_intensity / (total_intensity + eps)
        
        features = {
            'r': r,
            'g': g,
            'b': b,
            'red_intensity': red_intensity,
            'green_intensity': green_intensity,
            'total_intensity': total_intensity,
            'red_green_ratio': red_green_ratio,
            'red_total_ratio': red_total_ratio,
            'green_total_ratio': green_total_ratio,
        }
        
        return features
    
    def segment_by_color(self, low_energy_rgb: np.ndarray,
                        high_energy_rgb: np.ndarray) -> np.ndarray:
        """
        基于颜色进行材料分割
        """
        # 分析颜色特征
        low_features = self.analyze_color_features(low_energy_rgb)
        high_features = self.analyze_color_features(high_energy_rgb)
        
        # 组合低能和高能的颜色特征
        # Film-GC在低能下红色发光更强
        red_combined = (low_features['red_intensity'] * 0.7 + 
                       high_features['red_intensity'] * 0.3)
        green_combined = (low_features['green_intensity'] * 0.6 + 
                         high_features['green_intensity'] * 0.4)
        total_combined = (low_features['total_intensity'] * 0.6 + 
                         high_features['total_intensity'] * 0.4)
        
        # 计算红色/绿色比�?
        eps = 1e-8
        red_green_ratio = red_combined / (green_combined + eps)
        
        # 归一化比�?
        ratio_norm = (red_green_ratio - red_green_ratio.min()) / \
                    (red_green_ratio.max() - red_green_ratio.min() + eps)
        
        # 使用K-means聚类或阈值分�?
        try:
            from sklearn.cluster import KMeans
            
            # 特征：红色强度、绿色强度、红�?绿色比�?
            features = np.stack([
                red_combined.flatten(),
                green_combined.flatten(),
                ratio_norm.flatten()
            ], axis=1)
            
            # 标准�?
            features_mean = features.mean(axis=0)
            features_std = features.std(axis=0) + eps
            features_norm = (features - features_mean) / features_std
            
            kmeans = KMeans(n_clusters=3, random_state=42, n_init=20, max_iter=300)
            labels_flat = kmeans.fit_predict(features_norm)
            labels = labels_flat.reshape(red_combined.shape)
            
            # 根据聚类中心的红色强度排序标�?
            centers = kmeans.cluster_centers_
            centers_denorm = centers * features_std + features_mean
            red_centers = centers_denorm[:, 0]  # 第一个特征是红色强度
            
            # 获取绿色强度
            green_centers = centers_denorm[:, 1]
            total_centers = centers_denorm[:, 2]  # 第三个特征是比�?
            
            # 根据特征值分配标�?
            label_map = {}
            
            # 找到红色最强的（Film-GC�?
            red_max_idx = np.argmax(red_centers)
            label_map[red_max_idx] = 0  # Film-GC
            
            # 找到绿色最强的（GC），但不能是已经分配�?
            remaining_indices = [i for i in range(3) if i != red_max_idx]
            if len(remaining_indices) >= 2:
                green_vals_remaining = [green_centers[i] for i in remaining_indices]
                green_max_local_idx = np.argmax(green_vals_remaining)
                green_max_idx = remaining_indices[green_max_local_idx]
                label_map[green_max_idx] = 1  # GC
                
                # 剩下的一个是BGO
                bgo_idx = [i for i in range(3) if i not in label_map][0]
                label_map[bgo_idx] = 2  # BGO
            else:
                # 如果只有两个，根据绿色强度判�?
                for idx in remaining_indices:
                    if green_centers[idx] > 0.1:
                        label_map[idx] = 1  # GC
                    else:
                        label_map[idx] = 2  # BGO
            
            print(f"聚类特征分析:")
            for idx in range(3):
                print(f"  聚类{idx}: 红色={red_centers[idx]:.4f}, 绿色={green_centers[idx]:.4f}, 映射�?{label_map.get(idx, '未分�?)}")
            
            # 重新映射标签
            labels_remapped = np.zeros_like(labels)
            for old_label, new_label in label_map.items():
                labels_remapped[labels == old_label] = new_label
            labels = labels_remapped
            
            print(f"聚类中心红色强度: {red_centers}")
            print(f"聚类中心绿色强度: {green_centers}")
            print(f"标签映射: {label_map}")
            
        except ImportError:
            # 如果sklearn不可用，使用阈值分�?
            # Film-GC: 红色强，红色/绿色比值高
            # GC: 绿色强，绿色/红色比值高
            # BGO: 总强度低
            
            labels = np.zeros_like(red_combined, dtype=np.int32)
            
            # BGO: 总强度低
            bgo_mask = total_combined < 0.2
            labels[bgo_mask] = 2
            
            # Film-GC: 红色强且红色/绿色比值高
            film_gc_mask = (red_combined > 0.4) & (red_green_ratio > 1.2) & (~bgo_mask)
            labels[film_gc_mask] = 0
            
            # GC: 绿色�?
            gc_mask = (green_combined > 0.3) & (~film_gc_mask) & (~bgo_mask)
            labels[gc_mask] = 1
        
        return labels, {
            'red_intensity': red_combined,
            'green_intensity': green_combined,
            'total_intensity': total_combined,
            'red_green_ratio': ratio_norm
        }
    
    def apply_material_colors(self, labels: np.ndarray) -> np.ndarray:
        """
        应用材料颜色
        """
        colored = np.zeros((*labels.shape, 3), dtype=np.uint8)
        
        # Film-GC - 红色
        film_gc_mask = labels == 0
        colored[film_gc_mask] = self.material_info['film_gc']['color']
        
        # GC - 绿色
        gc_mask = labels == 1
        colored[gc_mask] = self.material_info['gc']['color']
        
        # BGO - 灰色
        bgo_mask = labels == 2
        colored[bgo_mask] = self.material_info['bgo']['color']
        
        return colored
    
    def refine_segmentation(self, labels: np.ndarray) -> np.ndarray:
        """
        细化分割结果
        """
        labels_refined = labels.copy()
        
        # 对每个标签分别进行形态学操作
        for label_id in range(3):
            mask = (labels == label_id).astype(np.uint8) * 255
            
            kernel = np.ones((5, 5), np.uint8)
            mask_closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
            mask_opened = cv2.morphologyEx(mask_closed, cv2.MORPH_OPEN, kernel, iterations=1)
            
            new_pixels = (mask_opened > mask)
            labels_refined[new_pixels] = label_id
        
        # 去除小区�?
        for label_id in range(3):
            mask = labels_refined == label_id
            labeled_mask, num_features = measure.label(mask, return_num=True)
            
            for feature_id in range(1, num_features + 1):
                feature_mask = labeled_mask == feature_id
                if np.sum(feature_mask) < 500:
                    # 分配给最近的邻居
                    kernel = np.ones((3, 3), np.uint8)
                    dilated = cv2.dilate(feature_mask.astype(np.uint8), kernel, iterations=1)
                    boundary = dilated - feature_mask.astype(np.uint8)
                    boundary_labels = labels_refined[boundary > 0]
                    boundary_labels = boundary_labels[boundary_labels != label_id]
                    
                    if len(boundary_labels) > 0:
                        unique, counts = np.unique(boundary_labels, return_counts=True)
                        labels_refined[feature_mask] = unique[np.argmax(counts)]
        
        return labels_refined
    
    def process_materials(self, low_energy_path: str, high_energy_path: str) -> dict:
        """
        处理基于颜色的材料分�?
        """
        # 加载彩色图像
        low_rgb = self.load_color_image(low_energy_path)
        high_rgb = self.load_color_image(high_energy_path)
        
        if low_rgb is None or high_rgb is None:
            raise ValueError("图像加载失败")
        
        # 自动裁剪X射线成像区域
        if AUTO_CROP_AVAILABLE:
            try:
                # 使用灰度图检测区�?
                low_gray = (low_rgb.mean(axis=2) * 255).astype(np.uint8)
                bbox = detect_xray_region(low_gray, threshold_ratio=0.1)
                
                # 裁剪彩色图像
                x, y, w, h = bbox
                low_rgb = low_rgb[y:y+h, x:x+w, :]
                high_rgb = high_rgb[y:y+h, x:x+w, :]
                print(f"已自动裁剪X射线成像区域: {bbox}")
            except Exception as e:
                print(f"自动裁剪失败，使用完整图�? {e}")
        
        # 确保尺寸一�?
        if low_rgb.shape != high_rgb.shape:
            h, w = min(low_rgb.shape[0], high_rgb.shape[0]), \
                   min(low_rgb.shape[1], high_rgb.shape[1])
            low_rgb = cv2.resize(low_rgb, (w, h))
            high_rgb = cv2.resize(high_rgb, (w, h))
        
        # 执行基于颜色的分�?
        labels, features = self.segment_by_color(low_rgb, high_rgb)
        
        # 细化分割
        labels_refined = self.refine_segmentation(labels)
        
        # 应用颜色
        colored = self.apply_material_colors(labels)
        colored_refined = self.apply_material_colors(labels_refined)
        
        results = {
            'labels': labels,
            'labels_refined': labels_refined,
            'colored': colored,
            'colored_refined': colored_refined,
            'low_rgb': low_rgb,
            'high_rgb': high_rgb,
            'features': features
        }
        
        return results
    
    def create_material_legend(self, output_path: str = None):
        """创建材料图例"""
        fig, ax = plt.subplots(figsize=(12, 2))
        
        materials = ['film_gc', 'gc', 'bgo']
        colors = [self.material_info[m]['color'] for m in materials]
        names = [self.material_info[m]['name'] for m in materials]
        
        for i, (color, name) in enumerate(zip(colors, names)):
            color_norm = np.array(color) / 255.0
            ax.barh(0, 1, left=i, height=0.8, color=color_norm, 
                   edgecolor='black', linewidth=2)
            ax.text(i + 0.5, 0.4, name, ha='center', va='center',
                   fontsize=14, fontweight='bold', color='white')
        
        ax.set_xlim(0, 3)
        ax.set_ylim(-0.5, 0.5)
        ax.axis('off')
        ax.set_title('基于颜色的材料区分图�?, fontsize=16, fontweight='bold', pad=20)
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        else:
            plt.tight_layout()
        
        plt.close()


def process_color_based_segmentation(low_energy_path: str, high_energy_path: str,
                                    output_dir: str = "outputs/output_color_based"):
    """
    处理基于颜色的材料分�?
    """
    segmenter = ColorBasedMaterialSegmenter()
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("基于颜色的材料区分处�?)
    print("=" * 60)
    print(f"低能图像: {low_energy_path}")
    print(f"高能图像: {high_energy_path}")
    print("\n材料信息:")
    print("  - Film-GC (上层): 红色 - 强红色发�?(615-620nm)")
    print("  - GC (下层): 绿色 - 绿色发光 (545nm)")
    print("  - BGO (背景): 灰色 - 几乎不发�?)
    print()
    
    # 执行材料分割
    print("执行基于颜色的材料分�?..")
    results = segmenter.process_materials(
        low_energy_path,
        high_energy_path
    )
    
    # 保存结果
    print("保存结果...")
    
    # 保存原始RGB图像
    low_rgb_uint8 = (results['low_rgb'] * 255).astype(np.uint8)
    high_rgb_uint8 = (results['high_rgb'] * 255).astype(np.uint8)
    cv2.imwrite(str(output_path / "low_energy_rgb.png"), 
                cv2.cvtColor(low_rgb_uint8, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(output_path / "high_energy_rgb.png"),
                cv2.cvtColor(high_rgb_uint8, cv2.COLOR_RGB2BGR))
    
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
    
    # 保存颜色特征�?
    features = results['features']
    cv2.imwrite(str(output_path / "red_intensity.png"),
                (features['red_intensity'] * 255).astype(np.uint8))
    cv2.imwrite(str(output_path / "green_intensity.png"),
                (features['green_intensity'] * 255).astype(np.uint8))
    cv2.imwrite(str(output_path / "red_green_ratio.png"),
                (features['red_green_ratio'] * 255).astype(np.uint8))
    
    # 创建对比�?
    print("创建对比�?..")
    create_color_comparison(results, str(output_path / "material_comparison.png"))
    
    # 创建图例
    segmenter.create_material_legend(str(output_path / "material_legend.png"))
    
    # 统计
    print("\n材料统计:")
    for i, material_key in enumerate(['film_gc', 'gc', 'bgo']):
        material_name = segmenter.material_info[material_key]['name']
        mask = results['labels_refined'] == i
        area = np.sum(mask)
        percentage = area / mask.size * 100
        print(f"  {material_name}: {area} 像素 ({percentage:.2f}%)")
    
    print("\n" + "=" * 60)
    print("处理完成�?)
    print("=" * 60)
    print(f"\n输出目录: {output_path}")


def create_color_comparison(results: dict, output_path: str):
    """创建颜色分割结果对比�?""
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    
    # 第一行：原始RGB图像和颜色特�?
    axes[0, 0].imshow(results['low_rgb'])
    axes[0, 0].set_title('低能图像 (RGB)', fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(results['high_rgb'])
    axes[0, 1].set_title('高能图像 (RGB)', fontsize=12, fontweight='bold')
    axes[0, 1].axis('off')
    
    features = results['features']
    axes[0, 2].imshow(features['red_intensity'], cmap='Reds')
    axes[0, 2].set_title('红色强度', fontsize=12, fontweight='bold')
    axes[0, 2].axis('off')
    
    axes[0, 3].imshow(features['green_intensity'], cmap='Greens')
    axes[0, 3].set_title('绿色强度', fontsize=12, fontweight='bold')
    axes[0, 3].axis('off')
    
    # 第二行：分割结果
    axes[1, 0].imshow(features['red_green_ratio'], cmap='jet')
    axes[1, 0].set_title('红色/绿色比�?, fontsize=12, fontweight='bold')
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(results['labels'], cmap='tab10')
    axes[1, 1].set_title('材料标签（原始）', fontsize=12, fontweight='bold')
    axes[1, 1].axis('off')
    
    axes[1, 2].imshow(results['colored'])
    axes[1, 2].set_title('材料区分（原始）', fontsize=12, fontweight='bold')
    axes[1, 2].axis('off')
    
    axes[1, 3].imshow(results['colored_refined'])
    axes[1, 3].set_title('材料区分（细化后�?, fontsize=12, fontweight='bold')
    axes[1, 3].axis('off')
    
    plt.suptitle('基于颜色的材料区分结果对�?, fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"对比图已保存: {output_path}")


def main():
    """主函�?""
    import argparse
    
    parser = argparse.ArgumentParser(description='基于颜色的材料区分处�?)
    parser.add_argument('--low', type=str, required=True, help='低能图像路径')
    parser.add_argument('--high', type=str, required=True, help='高能图像路径')
    parser.add_argument('--output', type=str, default='outputs/output_color_based',
                       help='输出目录')
    
    args = parser.parse_args()
    
    process_color_based_segmentation(
        low_energy_path=args.low,
        high_energy_path=args.high,
        output_dir=args.output
    )


if __name__ == "__main__":
    main()
