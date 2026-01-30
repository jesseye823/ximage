"""
应用暗场校正到其他图�?
"""

from scripts.dark_field_correction import DarkFieldProcessor
from scripts.contrast_enhancement import ContrastEnhancer
from pathlib import Path
import glob
import sys

try:
    from scripts from scripts import chinese_font_config
except ImportError:
    pass

try:
    from scripts.auto_crop_xray_region import detect_xray_region, crop_xray_region
    AUTO_CROP_AVAILABLE = True
except ImportError:
    AUTO_CROP_AVAILABLE = False

# 确保stdout编码为utf-8
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except:
        pass


def apply_dark_correction_to_images(dark_field_dir: str,
                                   image_dirs: list,
                                   outputs/outputs/output_base: str = "outputs/outputs/output_dark_corrected",
                                   dark_method: str = 'mean',
                                   correction_method: str = 'subtract',
                                   keep_color: bool = True,
                                   enhance_after: bool = True):
    """
    对图像应用暗场校�?
    
    Args:
        dark_field_dir: 暗场数据目录
        image_dirs: 待校正图像目录列�?
        outputs/outputs/output_base: 输出基础目录
        dark_method: 暗场统计方法
        correction_method: 校正方法
        keep_color: 是否保持彩色
        enhance_after: 校正后是否进行对比度增强
    """
    print("=" * 60)
    print("暗场校正处理")
    print("=" * 60)
    
    # 1. 处理暗场数据
    print("\n步骤1: 处理暗场数据...")
    dark_processor = DarkFieldProcessor()
    dark_images = dark_processor.load_dark_field_images(
        dark_field_dir,
        keep_color=keep_color,
        auto_crop=True
    )
    dark_processor.compute_dark_field_statistics(dark_images, method=dark_method)
    print("�?暗场统计量计算完�?)
    
    # 2. 创建对比度增强器（如果需要）
    if enhance_after:
        enhancer = ContrastEnhancer()
        print("�?对比度增强器已创�?)
    
    # 3. 处理每个图像目录
    outputs/output_path = Path(outputs/outputs/output_base)
    outputs/output_path.mkdir(parents=True, exist_ok=True)
    
    for img_dir in image_dirs:
        img_dir_path = Path(img_dir)
        if not img_dir_path.exists():
            print(f"\n警告: 图像目录不存在，跳过: {img_dir}")
            continue
        
        print(f"\n步骤2: 处理图像目录: {img_dir}")
        
        # 查找所有图像文�?
        image_files = list(img_dir_path.glob("*.ARW")) + list(img_dir_path.glob("*.JPG"))
        image_files = sorted(image_files)
        
        if not image_files:
            print(f"  未找到图像文件，跳过")
            continue
        
        print(f"  找到 {len(image_files)} 个图像文�?)
        
        # 为每个图像创建输出目�?
        dir_output = outputs/output_path / img_dir_path.name
        dir_output.mkdir(parents=True, exist_ok=True)
        
        for img_file in image_files:
            try:
                print(f"\n  处理: {img_file.name}")
                
                # 加载图像
                img = dark_processor.load_image(str(img_file), keep_color=keep_color)
                if img is None:
                    print(f"    �?图像加载失败")
                    continue
                
                # 自动裁剪（使用与暗场相同的区域）
                if AUTO_CROP_AVAILABLE:
                    try:
                        if len(img.shape) == 3:
                            img_gray = (img.mean(axis=2) * 255).astype(np.uint8)
                        else:
                            img_gray = (img * 255).astype(np.uint8) if img.max() <= 1.0 else img.astype(np.uint8)
                        
                        bbox = detect_xray_region(img_gray, threshold_ratio=0.1)
                        img, _ = crop_xray_region(img, bbox)
                    except Exception as e:
                        print(f"    警告: 自动裁剪失败: {e}")
                
                # 应用暗场校正
                print(f"    应用暗场校正 (方法: {correction_method})...")
                corrected = dark_processor.correct_image(
                    img,
                    method=correction_method,
                    clip_negative=True
                )
                
                # 保存校正后的原始图像
                corrected_uint8 = (corrected * 255).astype(np.uint8)
                if len(corrected_uint8.shape) == 3:
                    from PIL import Image
                    Image.fromarray(corrected_uint8).save(
                        dir_output / f"{img_file.stem}_dark_corrected.png"
                    )
                else:
                    from PIL import Image
                    Image.fromarray(corrected_uint8).save(
                        dir_output / f"{img_file.stem}_dark_corrected.png"
                    )
                print(f"    �?暗场校正图像已保�?)
                
                # 如果需要，进行对比度增�?
                if enhance_after:
                    print(f"    进行对比度增�?..")
                    enhanced_results = {
                        'dark_corrected': corrected,
                        'clahe': enhancer.clahe_enhancement(corrected),
                        'comprehensive': enhancer.comprehensive_enhancement(corrected),
                    }
                    
                    # 如果是彩色，增强饱和�?
                    if len(corrected.shape) == 3:
                        enhanced_results['clahe'] = enhancer.enhance_color_saturation(
                            enhanced_results['clahe'], saturation_factor=1.3
                        )
                    
                    # 保存增强结果
                    for method_name, enhanced_img in enhanced_results.items():
                        if method_name == 'dark_corrected':
                            continue  # 已经保存过了
                        
                        enhanced_uint8 = (enhanced_img * 255).astype(np.uint8)
                        if len(enhanced_uint8.shape) == 3:
                            Image.fromarray(enhanced_uint8).save(
                                dir_output / f"{img_file.stem}_dark_corrected_{method_name}.png"
                            )
                        else:
                            Image.fromarray(enhanced_uint8).save(
                                dir_output / f"{img_file.stem}_dark_corrected_{method_name}.png"
                            )
                    
                    print(f"    �?对比度增强图像已保存")
                
            except Exception as e:
                print(f"    �?处理失败: {e}")
                import traceback
                traceback.print_exc()
                continue
    
    print("\n" + "=" * 60)
    print("暗场校正处理完成�?)
    print("=" * 60)
    print(f"\n输出目录: {outputs/outputs/output_base}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="应用暗场校正")
    parser.add_argument('--dark_dir', type=str, default='1.22',
                       help='暗场数据目录')
    parser.add_argument('--image_dirs', type=str, nargs='+',
                       default=['data/data/叠层效果20-50kv/20kv', 'data/data/叠层效果20-50kv/50kv'],
                       help='待校正图像目录（可多个）')
    parser.add_argument('--output', type=str, default='outputs/outputs/output_dark_corrected',
                       help='输出目录')
    parser.add_argument('--dark_method', type=str, default='mean',
                       choices=['mean', 'median', 'robust_mean'],
                       help='暗场统计方法')
    parser.add_argument('--correction_method', type=str, default='subtract',
                       choices=['subtract', 'normalized_subtract', 'adaptive'],
                       help='校正方法')
    parser.add_argument('--no_enhance', action='store_true',
                       help='校正后不进行对比度增�?)
    parser.add_argument('--grayscale', action='store_true',
                       help='转换为灰度图')
    
    args = parser.parse_args()
    
    apply_dark_correction_to_images(
        dark_field_dir=args.dark_dir,
        image_dirs=args.image_dirs,
        outputs/outputs/output_base=args.output,
        dark_method=args.dark_method,
        correction_method=args.correction_method,
        keep_color=not args.grayscale,
        enhance_after=not args.no_enhance
    )
