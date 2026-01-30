# -*- coding: utf-8 -*-
"""
图像对比度增强模块
专门用于增强X射线图像的对比度和清晰度
让图像更清楚、更易观察
"""

import numpy as np
import cv2
from pathlib import Path
from scipy import ndimage
from skimage import exposure, filters
from skimage.filters import unsharp_mask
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


class ContrastEnhancer:
    """对比度增强器"""
    
    def __init__(self):
        pass
    
    def load_image(self, image_path: str, keep_color: bool = False) -> np.ndarray:
        """
        加载图像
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
    
    def clahe_enhancement(self, img: np.ndarray, 
                         clip_limit: float = 3.0,
                         tile_grid_size: tuple = (8, 8)) -> np.ndarray:
        """
        CLAHE增强 - 自适应对比度限制直方图均衡化
        """
        if len(img.shape) == 3:
            # 彩色图像，对每个通道分别处理
            enhanced = np.zeros_like(img)
            for i in range(3):
                channel = (img[:, :, i] * 255).astype(np.uint8)
                clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
                enhanced[:, :, i] = clahe.apply(channel).astype(np.float32) / 255.0
            return enhanced
        else:
            # 灰度图像
            img_uint8 = (img * 255).astype(np.uint8)
            clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
            enhanced = clahe.apply(img_uint8)
            return enhanced.astype(np.float32) / 255.0
    
    def histogram_equalization(self, img: np.ndarray) -> np.ndarray:
        """
        直方图均衡化
        """
        if len(img.shape) == 3:
            enhanced = np.zeros_like(img)
            for i in range(3):
                channel = (img[:, :, i] * 255).astype(np.uint8)
                enhanced[:, :, i] = cv2.equalizeHist(channel).astype(np.float32) / 255.0
            return enhanced
        else:
            img_uint8 = (img * 255).astype(np.uint8)
            enhanced = cv2.equalizeHist(img_uint8)
            return enhanced.astype(np.float32) / 255.0
    
    def adaptive_histogram_equalization(self, img: np.ndarray) -> np.ndarray:
        """
        自适应直方图均衡化
        """
        if len(img.shape) == 3:
            # 彩色图像，对每个通道分别处理以保持颜色信息
            enhanced = np.zeros_like(img)
            for i in range(3):
                channel = img[:, :, i]
                enhanced[:, :, i] = exposure.equalize_adapthist(channel, clip_limit=0.03)
            return enhanced
        else:
            enhanced = exposure.equalize_adapthist(img, clip_limit=0.03)
            return enhanced
    
    def unsharp_masking(self, img: np.ndarray,
                       radius: float = 1.5,
                       amount: float = 1.5) -> np.ndarray:
        """
        非锐化掩蔽 - 边缘增强
        """
        if len(img.shape) == 3:
            enhanced = np.zeros_like(img)
            for i in range(3):
                enhanced[:, :, i] = unsharp_mask(img[:, :, i], radius=radius, amount=amount)
            return np.clip(enhanced, 0, 1)
        else:
            enhanced = unsharp_mask(img, radius=radius, amount=amount)
            return np.clip(enhanced, 0, 1)
    
    def gamma_correction(self, img: np.ndarray, gamma: float = 1.3) -> np.ndarray:
        """
        Gamma校正
        """
        return exposure.adjust_gamma(img, gamma=gamma)
    
    def contrast_stretching(self, img: np.ndarray,
                           p_low: float = 2.0,
                           p_high: float = 98.0) -> np.ndarray:
        """
        对比度拉伸
        """
        if len(img.shape) == 3:
            p2, p98 = np.percentile(img, [p_low, p_high])
            stretched = exposure.rescale_intensity(img, in_range=(p2, p98))
        else:
            p2, p98 = np.percentile(img, [p_low, p_high])
            stretched = exposure.rescale_intensity(img, in_range=(p2, p98))
        return stretched
    
    def denoise_and_enhance(self, img: np.ndarray) -> np.ndarray:
        """
        去噪并增强
        """
        if len(img.shape) == 3:
            img_uint8 = (img * 255).astype(np.uint8)
            # 非局部均值去噪
            denoised = cv2.fastNlMeansDenoisingColored(
                img_uint8, None, 10, 10, 7, 21
            )
            return denoised.astype(np.float32) / 255.0
        else:
            img_uint8 = (img * 255).astype(np.uint8)
            denoised = cv2.fastNlMeansDenoising(img_uint8, None, 10, 7, 21)
            return denoised.astype(np.float32) / 255.0
    
    def enhance_color_saturation(self, img: np.ndarray, saturation_factor: float = 1.3) -> np.ndarray:
        """
        增强颜色饱和度，使颜色更明显
        """
        if len(img.shape) == 3:
            # 转换到HSV色彩空间
            img_uint8 = (img * 255).astype(np.uint8)
            hsv = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2HSV).astype(np.float32)
            
            # 增强饱和度通道
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * saturation_factor, 0, 255)
            
            # 转换回RGB
            hsv_uint8 = hsv.astype(np.uint8)
            rgb_enhanced = cv2.cvtColor(hsv_uint8, cv2.COLOR_HSV2RGB)
            return rgb_enhanced.astype(np.float32) / 255.0
        else:
            return img
    
    def comprehensive_enhancement(self, img: np.ndarray) -> np.ndarray:
        """
        综合增强 - 结合多种方法
        """
        # 1. 去噪
        enhanced = self.denoise_and_enhance(img)
        
        # 2. 对比度拉伸
        enhanced = self.contrast_stretching(enhanced, p_low=1.0, p_high=99.0)
        
        # 3. CLAHE增强
        enhanced = self.clahe_enhancement(enhanced, clip_limit=3.0)
        
        # 4. Gamma校正
        enhanced = self.gamma_correction(enhanced, gamma=1.2)
        
        # 5. 非锐化掩蔽
        enhanced = self.unsharp_masking(enhanced, radius=1.5, amount=1.2)
        
        # 6. 如果是彩色图像，增强颜色饱和度
        if len(enhanced.shape) == 3:
            enhanced = self.enhance_color_saturation(enhanced, saturation_factor=1.5)
        
        return np.clip(enhanced, 0, 1)
    
    def process_image(self, image_path: str = None, 
                     output_dir: str = "outputs/output_contrast_enhanced",
                     keep_color: bool = False,
                     input_image: np.ndarray = None) -> dict:
        """
        处理单张图像，生成多种增强结果
        
        Args:
            image_path: 图像路径（如果提供了input_image，可以为None）
            output_dir: 输出目录
            keep_color: 是否保持彩色
            input_image: 可选的输入图像（如果提供，将使用此图像而不是从文件加载）
        """
        # 加载图像
        if input_image is not None:
            img = input_image.copy()
        else:
            if image_path is None:
                raise ValueError("必须提供image_path或input_image")
            img = self.load_image(image_path, keep_color=keep_color)
        
        if img is None:
            raise ValueError("图像加载失败")
        
        # 自动裁剪X射线成像区域
        if AUTO_CROP_AVAILABLE:
            try:
                # 对于彩色图像，转换为灰度进行区域检测
                if len(img.shape) == 3:
                    img_gray = (img.mean(axis=2) * 255).astype(np.uint8)
                else:
                    img_gray = (img * 255).astype(np.uint8) if img.max() <= 1.0 else img.astype(np.uint8)
                
                bbox = detect_xray_region(img_gray, threshold_ratio=0.1)
                img, _ = crop_xray_region(img, bbox)
                print(f"已自动裁剪X射线成像区域: {bbox}")
            except Exception as e:
                print(f"自动裁剪失败，使用完整图像: {e}")
        
        # 应用各种增强方法
        results = {
            'original': img,
            'clahe': self.clahe_enhancement(img, clip_limit=3.0),
            'histogram_eq': self.histogram_equalization(img),
            'adaptive_hist': self.adaptive_histogram_equalization(img),
            'gamma': self.gamma_correction(img, gamma=1.3),
            'contrast_stretch': self.contrast_stretching(img),
            'unsharp': self.unsharp_masking(img),
            'comprehensive': self.comprehensive_enhancement(img),
        }
        
        # 如果是彩色图像，为CLAHE也增强饱和度，使颜色更明显
        if len(img.shape) == 3:
            results['clahe'] = self.enhance_color_saturation(results['clahe'], saturation_factor=1.3)
        
        # 保存结果
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        img_name = Path(image_path).stem if image_path else "image"
        
        print("保存增强结果...")
        try:
            from PIL import Image
            use_pil = True
        except ImportError:
            use_pil = False
        
        for method_name, enhanced_img in results.items():
            try:
                # 确保图像数据在有效范围
                if enhanced_img.max() > 1.0:
                    enhanced_img = enhanced_img / enhanced_img.max()
                enhanced_img = np.clip(enhanced_img, 0, 1)
                
                output_file = output_path / f"{img_name}_{method_name}.png"
                
                # 使用PIL保存（避免路径编码问题）
                if use_pil:
                    if len(enhanced_img.shape) == 3:
                        # 彩色图像
                        img_uint8 = (enhanced_img * 255).astype(np.uint8)
                        pil_img = Image.fromarray(img_uint8, 'RGB')
                    else:
                        # 灰度图像
                        img_uint8 = (enhanced_img * 255).astype(np.uint8)
                        pil_img = Image.fromarray(img_uint8, 'L')
                    
                    pil_img.save(str(output_file.resolve()), 'PNG')
                    print(f"  [OK] {method_name} -> {output_file.name}")
                else:
                    # 使用OpenCV保存
                    if len(enhanced_img.shape) == 3:
                        img_uint8 = (enhanced_img * 255).astype(np.uint8)
                        img_bgr = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2BGR)
                        success = cv2.imwrite(str(output_file.resolve()), img_bgr)
                    else:
                        img_uint8 = (enhanced_img * 255).astype(np.uint8)
                        success = cv2.imwrite(str(output_file.resolve()), img_uint8)
                    
                    if success:
                        print(f"  [OK] {method_name} -> {output_file.name}")
                    else:
                        print(f"  [ERROR] 保存失败: {method_name}")
            except Exception as e:
                print(f"  [ERROR] 保存 {method_name} 时出错: {e}")
                import traceback
                traceback.print_exc()
        
        # 创建对比图
        create_enhancement_comparison(results, str(output_path / f"{img_name}_comparison.png"))
        
        return results


def create_enhancement_comparison(results: dict, output_path: str):
    """创建增强效果对比图"""
    n_methods = len(results)
    cols = 4
    rows = (n_methods + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(16, 4 * rows))
    if rows == 1:
        axes = axes.reshape(1, -1)
    axes = axes.flatten()
    
    method_names = {
        'original': '原图',
        'clahe': 'CLAHE增强',
        'histogram_eq': '直方图均衡化',
        'adaptive_hist': '自适应直方图均衡化',
        'gamma': 'Gamma校正',
        'contrast_stretch': '对比度拉伸',
        'unsharp': '非锐化掩蔽',
        'comprehensive': '综合增强（推荐）',
    }
    
    for idx, (method_name, img) in enumerate(results.items()):
        if idx >= len(axes):
            break
        
        ax = axes[idx]
        
        if len(img.shape) == 3:
            ax.imshow(img)
        else:
            ax.imshow(img, cmap='gray')
        
        ax.set_title(method_names.get(method_name, method_name), 
                    fontsize=11, fontweight='bold')
        ax.axis('off')
    
    # 隐藏多余的子图
    for idx in range(len(results), len(axes)):
        axes[idx].axis('off')
    
    plt.suptitle('对比度增强效果对比', fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"对比图已保存: {output_path}")


def process_directory(input_dir: str,
                     output_dir: str = "outputs/output_contrast_enhanced",
                     keep_color: bool = False,
                     file_pattern: str = "*.JPG"):
    """
    批量处理目录下的所有图像
    """
    enhancer = ContrastEnhancer()
    
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 查找所有图像文件
    image_files = list(input_path.rglob(file_pattern))
    image_files += list(input_path.rglob("*.jpg"))
    image_files += list(input_path.rglob("*.ARW"))
    image_files += list(input_path.rglob("*.arw"))
    image_files += list(input_path.rglob("*.PNG"))
    image_files += list(input_path.rglob("*.png"))
    
    if not image_files:
        print(f"未找到图像文件: {input_dir}")
        return
    
    print("=" * 60)
    print("批量对比度增强处理")
    print("=" * 60)
    print(f"找到 {len(image_files)} 个图像文件")
    print()
    
    for img_file in image_files:
        print(f"\n处理: {img_file.name}")
        try:
            enhancer.process_image(
                str(img_file.resolve()),
                output_dir=str(output_path / img_file.stem),
                keep_color=keep_color
            )
        except Exception as e:
            print(f"  错误: {e}")
            continue
    
    print("\n" + "=" * 60)
    print("处理完成！")
    print("=" * 60)
    print(f"\n输出目录: {output_path}")


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='图像对比度增强')
    parser.add_argument('--input', type=str, required=True,
                       help='输入图像路径或目录')
    parser.add_argument('--output', type=str, default='outputs/output_contrast_enhanced',
                       help='输出目录')
    parser.add_argument('--color', action='store_true',
                       help='保持彩色（如果输入是彩色图像）')
    parser.add_argument('--pattern', type=str, default='*.JPG',
                       help='文件匹配模式（当输入是目录时）')
    
    args = parser.parse_args()
    
    input_path = Path(args.input)
    
    if input_path.is_file():
        # 处理单个文件
        enhancer = ContrastEnhancer()
        enhancer.process_image(
            str(input_path.resolve()),
            output_dir=args.output,
            keep_color=args.color
        )
    elif input_path.is_dir():
        # 处理目录
        process_directory(
            str(input_path),
            output_dir=args.output,
            keep_color=args.color,
            file_pattern=args.pattern
        )
    else:
        print(f"错误: 输入路径不存在: {args.input}")


if __name__ == "__main__":
    main()
