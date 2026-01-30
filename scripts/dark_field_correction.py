# -*- coding: utf-8 -*-
"""
暗场校正模块
用于处理暗场数据并应用暗场校正
"""

import numpy as np
import cv2
from pathlib import Path
import matplotlib.pyplot as plt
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
    print("警告: 自动裁剪模块未找到，将使用完整图像")


class DarkFieldProcessor:
    """暗场处理器"""
    
    def __init__(self):
        self.dark_field_mean = None
        self.dark_field_std = None
        self.dark_field_median = None
    
    def load_image(self, image_path: str, keep_color: bool = True) -> np.ndarray:
        """
        加载图像（支持JPG和ARW格式）
        
        Args:
            image_path: 图像路径
            keep_color: 是否保持彩色（默认True，因为使用彩色相机）
            
        Returns:
            图像数组（归一化到0-1范围）
        """
        path = Path(image_path)
        
        if not path.exists():
            abs_path = Path(image_path).resolve()
            if abs_path.exists():
                path = abs_path
            else:
                possible_files = list(Path(".").rglob(path.name))
                if possible_files:
                    path = possible_files[0]
                else:
                    raise FileNotFoundError(f"图像文件不存在: {image_path}")
        
        if path.suffix.upper() == '.ARW':
            try:
                import rawpy
                with rawpy.imread(str(path)) as raw:
                    rgb = raw.postprocess(
                        use_camera_wb=True,
                        half_size=False,
                        no_auto_bright=True,
                        output_bps=16
                    )
                    if keep_color:
                        return rgb.astype(np.float32) / 65535.0
                    else:
                        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                        return (gray.astype(np.float32) / gray.max()).astype(np.float32)
            except Exception as e:
                print(f"ARW读取失败: {e}")
                # 尝试读取对应的JPG文件
                jpg_path = path.with_suffix('.JPG')
                if jpg_path.exists():
                    return self.load_image(str(jpg_path), keep_color=keep_color)
                return None
        else:
            if keep_color:
                img = cv2.imread(str(path.resolve()), cv2.IMREAD_COLOR)
                if img is None:
                    raise ValueError(f"无法读取图像: {path.resolve()}")
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                return img_rgb.astype(np.float32) / 255.0
            else:
                img = cv2.imread(str(path.resolve()), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    raise ValueError(f"无法读取图像: {path.resolve()}")
                return img.astype(np.float32) / 255.0
    
    def load_dark_field_images(self, dark_dir: str, 
                               keep_color: bool = True,
                               auto_crop: bool = True) -> list:
        """
        加载暗场图像
        
        Args:
            dark_dir: 暗场数据目录
            keep_color: 是否保持彩色
            auto_crop: 是否自动裁剪
            
        Returns:
            暗场图像列表
        """
        dark_path = Path(dark_dir)
        if not dark_path.exists():
            raise FileNotFoundError(f"暗场目录不存在: {dark_dir}")
        
        # 查找所有图像文件
        image_files = []
        image_files += list(dark_path.rglob("*.ARW"))
        image_files += list(dark_path.rglob("*.arw"))
        image_files += list(dark_path.rglob("*.JPG"))
        image_files += list(dark_path.rglob("*.jpg"))
        
        if not image_files:
            raise ValueError(f"未找到暗场图像文件: {dark_dir}")
        
        print(f"找到 {len(image_files)} 个暗场图像文件")
        
        dark_images = []
        for img_file in image_files:
            try:
                img = self.load_image(str(img_file.resolve()), keep_color=keep_color)
                if img is None:
                    continue
                
                # 自动裁剪
                if auto_crop and AUTO_CROP_AVAILABLE:
                    try:
                        if len(img.shape) == 3:
                            img_gray = (img.mean(axis=2) * 255).astype(np.uint8)
                        else:
                            img_gray = (img * 255).astype(np.uint8) if img.max() <= 1.0 else img.astype(np.uint8)
                        bbox = detect_xray_region(img_gray, threshold_ratio=0.1)
                        img, _ = crop_xray_region(img, bbox)
                    except Exception as e:
                        print(f"  警告: 裁剪失败 {img_file.name}: {e}")
                
                dark_images.append(img)
            except Exception as e:
                print(f"  警告: 加载失败 {img_file.name}: {e}")
                continue
        
        if not dark_images:
            raise ValueError("未能加载任何暗场图像")
        
        print(f"成功加载 {len(dark_images)} 个暗场图像")
        return dark_images
    
    def compute_dark_field_statistics(self, dark_images: list, method: str = 'mean'):
        """
        计算暗场统计量
        
        Args:
            dark_images: 暗场图像列表
            method: 统计方法 ('mean', 'median', 'both')
        """
        if not dark_images:
            raise ValueError("暗场图像列表为空")
        
        # 确保所有图像尺寸一致
        first_shape = dark_images[0].shape
        for img in dark_images:
            if img.shape != first_shape:
                # 调整尺寸
                if len(img.shape) == 3:
                    img_resized = cv2.resize(img, (first_shape[1], first_shape[0]))
                else:
                    img_resized = cv2.resize(img, (first_shape[1], first_shape[0]))
                dark_images[dark_images.index(img)] = img_resized
        
        # 堆叠所有图像
        dark_stack = np.stack(dark_images, axis=0)
        
        # 计算统计量
        if method == 'mean' or method == 'both':
            self.dark_field_mean = np.mean(dark_stack, axis=0)
        
        if method == 'median' or method == 'both':
            self.dark_field_median = np.median(dark_stack, axis=0)
        
        self.dark_field_std = np.std(dark_stack, axis=0)
        
        print(f"暗场统计量计算完成:")
        print(f"  - 均值范围: [{self.dark_field_mean.min():.4f}, {self.dark_field_mean.max():.4f}]")
        print(f"  - 标准差范围: [{self.dark_field_std.min():.4f}, {self.dark_field_std.max():.4f}]")
    
    def correct_image(self, img: np.ndarray, 
                     method: str = 'subtract',
                     clip_negative: bool = True) -> np.ndarray:
        """
        应用暗场校正
        
        Args:
            img: 输入图像
            method: 校正方法 ('subtract', 'divide', 'adaptive')
            clip_negative: 是否裁剪负值
            
        Returns:
            校正后的图像
        """
        if self.dark_field_mean is None:
            raise ValueError("未计算暗场统计量，请先调用 compute_dark_field_statistics")
        
        # 确保图像尺寸与暗场匹配
        if img.shape != self.dark_field_mean.shape:
            if len(img.shape) == 3:
                img = cv2.resize(img, (self.dark_field_mean.shape[1], self.dark_field_mean.shape[0]))
            else:
                img = cv2.resize(img, (self.dark_field_mean.shape[1], self.dark_field_mean.shape[0]))
        
        if method == 'subtract':
            # 减法校正
            corrected = img - self.dark_field_mean
        elif method == 'divide':
            # 除法校正（避免除零）
            corrected = img / (self.dark_field_mean + 1e-8)
        elif method == 'adaptive':
            # 自适应校正（考虑标准差）
            corrected = (img - self.dark_field_mean) / (self.dark_field_std + 1e-8)
        else:
            raise ValueError(f"未知的校正方法: {method}")
        
        # 裁剪负值
        if clip_negative:
            corrected = np.clip(corrected, 0, 1)
        else:
            # 归一化到0-1范围
            corrected = (corrected - corrected.min()) / (corrected.max() - corrected.min() + 1e-8)
        
        return np.clip(corrected, 0, 1)
    
    def visualize_dark_field_analysis(self, output_path: str = "outputs/output_dark_field/dark_field_analysis.png"):
        """
        可视化暗场分析结果
        """
        if self.dark_field_mean is None:
            raise ValueError("未计算暗场统计量")
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # 显示均值
        if len(self.dark_field_mean.shape) == 3:
            axes[0].imshow(self.dark_field_mean)
        else:
            axes[0].imshow(self.dark_field_mean, cmap='gray')
        axes[0].set_title('暗场均值', fontsize=12, fontweight='bold')
        axes[0].axis('off')
        
        # 显示标准差
        if len(self.dark_field_std.shape) == 3:
            axes[1].imshow(self.dark_field_std)
        else:
            axes[1].imshow(self.dark_field_std, cmap='gray')
        axes[1].set_title('暗场标准差', fontsize=12, fontweight='bold')
        axes[1].axis('off')
        
        plt.tight_layout()
        plt.savefig(str(output_path), dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        print(f"暗场分析图已保存: {output_path}")


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='暗场校正处理')
    parser.add_argument('--dark_dir', type=str, required=True,
                       help='暗场数据目录')
    parser.add_argument('--output', type=str, default='outputs/output_dark_field',
                       help='输出目录')
    parser.add_argument('--color', action='store_true',
                       help='保持彩色')
    
    args = parser.parse_args()
    
    processor = DarkFieldProcessor()
    
    # 加载暗场图像
    dark_images = processor.load_dark_field_images(
        args.dark_dir,
        keep_color=args.color,
        auto_crop=True
    )
    
    # 计算统计量
    processor.compute_dark_field_statistics(dark_images, method='mean')
    
    # 可视化
    processor.visualize_dark_field_analysis(
        str(Path(args.output) / "dark_field_analysis.png")
    )
    
    print("暗场处理完成！")


if __name__ == "__main__":
    main()
