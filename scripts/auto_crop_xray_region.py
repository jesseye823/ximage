"""
自动检测和裁剪X射线成像区域
只处理图像中的有效X射线成像区域，去除黑色边框和无效区域
"""

import numpy as np
import cv2
from pathlib import Path
from scipy import ndimage
from scripts.dual_energy_processing import DualEnergyProcessor
import matplotlib.pyplot as plt
try:
    from scripts import chinese_font_config
except ImportError:
    pass


def detect_xray_region(img: np.ndarray, threshold_ratio: float = 0.1) -> tuple:
    """
    自动检测X射线成像的有效区
    
    Args:
        img: 输入图像（灰度图-255-1
        threshold_ratio: 阈值比例，用于区分有效区域和背
    
    Returns:
        (x, y, w, h): 有效区域的边界框
    """
    # 确保是uint8格式
    if img.dtype != np.uint8:
        if img.max() <= 1.0:
            img_uint8 = (img * 255).astype(np.uint8)
        else:
            img_uint8 = img.astype(np.uint8)
    else:
        img_uint8 = img.copy()
    
    # 计算阈值（通常X射线图像的有效区域比黑色边框亮）
    if threshold_ratio < 1.0:
        # 阈值比例模
        threshold = int(img_uint8.max() * threshold_ratio)
    else:
        # 绝对阈值模
        threshold = int(threshold_ratio)
    
    # 创建二值化图像
    _, binary = cv2.threshold(img_uint8, threshold, 255, cv2.THRESH_BINARY)
    
    # 形态学操作去除噪声
    kernel = np.ones((5, 5), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    
    # 找到最大连通区域（通常是X射线成像区域
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    
    if num_labels < 2:
        # 如果没有找到区域，返回整个图
        h, w = img_uint8.shape
        return (0, 0, w, h)
    
    # 找到最大的连通区域（排除背景，索是背景）
    largest_label = 1
    largest_area = stats[1, cv2.CC_STAT_AREA]
    
    for i in range(2, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area > largest_area:
            largest_area = area
            largest_label = i
    
    # 获取边界
    x = stats[largest_label, cv2.CC_STAT_LEFT]
    y = stats[largest_label, cv2.CC_STAT_TOP]
    w = stats[largest_label, cv2.CC_STAT_WIDTH]
    h = stats[largest_label, cv2.CC_STAT_HEIGHT]
    
    # 添加一些边距（可选）
    margin = 5
    x = max(0, x - margin)
    y = max(0, y - margin)
    w = min(img_uint8.shape[1] - x, w + 2 * margin)
    h = min(img_uint8.shape[0] - y, h + 2 * margin)
    
    return (x, y, w, h)


def crop_xray_region(img: np.ndarray, bbox: tuple = None, threshold_ratio: float = 0.1) -> tuple:
    """
    裁剪X射线成像区域
    
    Args:
        img: 输入图像
        bbox: 边界(x, y, w, h)，如果为None则自动检
        threshold_ratio: 自动检测时的阈值比
    
    Returns:
        (cropped_img, bbox): 裁剪后的图像和边界框
    """
    if bbox is None:
        bbox = detect_xray_region(img, threshold_ratio)
    
    x, y, w, h = bbox
    
    # 裁剪图像
    if len(img.shape) == 2:
        cropped = img[y:y+h, x:x+w]
    else:
        cropped = img[y:y+h, x:x+w, :]
    
    return cropped, bbox


def auto_crop_dual_energy(low_energy_path: str, high_energy_path: str,
                          output_dir: str = "outputs/output_cropped",
                          threshold_ratio: float = 0.1) -> dict:
    """
    自动裁剪双能图像对的有效区域
    """
    processor = DualEnergyProcessor()
    
    # 加载图像
    low_img = processor.load_image(low_energy_path)
    high_img = processor.load_image(high_energy_path)
    
    if low_img is None or high_img is None:
        raise ValueError("图像加载失败")
    
    # 预处理（用于检测区域）
    low_processed = processor.preprocess_image(low_img)
    high_processed = processor.preprocess_image(high_img)
    
    # 检测有效区域（使用低能图像，通常对比度更好）
    bbox = detect_xray_region((low_processed * 255).astype(np.uint8), threshold_ratio)
    
    print(f"检测到的X射线成像区域: x={bbox[0]}, y={bbox[1]}, w={bbox[2]}, h={bbox[3]}")
    
    # 裁剪两个图像
    low_cropped, _ = crop_xray_region(low_processed, bbox)
    high_cropped, _ = crop_xray_region(high_processed, bbox)
    
    # 保存结果
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 保存裁剪后的图像
    low_cropped_uint8 = (low_cropped * 255).astype(np.uint8)
    high_cropped_uint8 = (high_cropped * 255).astype(np.uint8)
    
    cv2.imwrite(str(output_path / "low_energy_cropped.png"), low_cropped_uint8)
    cv2.imwrite(str(output_path / "high_energy_cropped.png"), high_cropped_uint8)
    
    # 创建对比
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    
    # 原图（低能）
    axes[0, 0].imshow(low_processed, cmap='gray')
    axes[0, 0].set_title('低能原图（完整）', fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')
    # 绘制检测到的区域框
    x, y, w, h = bbox
    rect = plt.Rectangle((x, y), w, h, linewidth=2, edgecolor='red', facecolor='none')
    axes[0, 0].add_patch(rect)
    
    # 裁剪后（低能
    axes[0, 1].imshow(low_cropped, cmap='gray')
    axes[0, 1].set_title('低能图像（裁剪后）', fontsize=12, fontweight='bold')
    axes[0, 1].axis('off')
    
    # 原图（高能）
    axes[1, 0].imshow(high_processed, cmap='gray')
    axes[1, 0].set_title('高能原图（完整）', fontsize=12, fontweight='bold')
    axes[1, 0].axis('off')
    # 绘制检测到的区域框
    rect2 = plt.Rectangle((x, y), w, h, linewidth=2, edgecolor='red', facecolor='none')
    axes[1, 0].add_patch(rect2)
    
    # 裁剪后（高能
    axes[1, 1].imshow(high_cropped, cmap='gray')
    axes[1, 1].set_title('高能图像（裁剪后）', fontsize=12, fontweight='bold')
    axes[1, 1].axis('off')
    
    plt.suptitle('X射线成像区域自动检测和裁剪', fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig(str(output_path / "crop_comparison.png"), dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"裁剪结果已保存到: {output_path}")
    
    return {
        'low_cropped': low_cropped,
        'high_cropped': high_cropped,
        'bbox': bbox,
        'low_original': low_processed,
        'high_original': high_processed
    }


def update_segmentation_with_crop():
    """
    更新材料分割脚本，添加自动裁剪功
    """
    # 这个函数将在material_segmentation.py中调
    pass


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='自动裁剪X射线成像区域')
    parser.add_argument('--low', type=str, default='20kv', help='低能电压')
    parser.add_argument('--high', type=str, default='50kv', help='高能电压')
    parser.add_argument('--threshold', type=float, default=0.1, 
                       help='检测阈值比例（0-1），越小越敏感）')
    parser.add_argument('--output', type=str, default='outputs/output_cropped',
                       help='输出目录')
    
    args = parser.parse_args()
    
    from pathlib import Path
    data_path = Path("data/叠层效果20-50kv")
    
    low_dir = data_path / args.low
    high_dir = data_path / args.high
    
    low_arw = list(low_dir.glob("*.ARW")) + list(low_dir.glob("*.arw"))
    high_arw = list(high_dir.glob("*.ARW")) + list(high_dir.glob("*.arw"))
    
    if not low_arw or not high_arw:
        print(f"未找到ARW文件: {args.low} {args.high}")
    else:
        print("=" * 60)
        print("自动检测和裁剪X射线成像区域")
        print("=" * 60)
        
        auto_crop_dual_energy(
            str(low_arw[0].resolve()),
            str(high_arw[0].resolve()),
            output_dir=args.output,
            threshold_ratio=args.threshold
        )
        
        print("\n处理完成！")
