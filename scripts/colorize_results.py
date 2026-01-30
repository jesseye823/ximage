"""
彩色化处理结�?
将灰度图像转换为彩色版本，增强视觉效果和区分�?
"""

import numpy as np
import cv2
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from skimage import exposure
import json
# 导入中文字体配置
try:
    from scripts import chinese_font_config
except ImportError:
    pass


class Colorizer:
    """图像彩色化处理器"""
    
    def __init__(self):
        # 定义多种彩色映射方案
        self.colormaps = {
            'jet': plt.cm.jet,
            'hot': plt.cm.hot,
            'cool': plt.cm.cool,
            'viridis': plt.cm.viridis,
            'plasma': plt.cm.plasma,
            'inferno': plt.cm.inferno,
            'magma': plt.cm.magma,
            'turbo': plt.cm.turbo,
            'rainbow': plt.cm.rainbow,
            'hsv': plt.cm.hsv,
        }
        
        # 自定义X射线专用彩色映射（蓝-�?�?红）
        self.xray_colormap = self._create_xray_colormap()
    
    def _create_xray_colormap(self):
        """创建X射线专用彩色映射"""
        colors = ['#000080', '#0000FF', '#00FFFF', '#00FF00', '#FFFF00', '#FF8000', '#FF0000']
        n_bins = 256
        cmap = LinearSegmentedColormap.from_list('xray', colors, N=n_bins)
        return cmap
    
    def apply_colormap(self, img: np.ndarray, colormap_name: str = 'xray') -> np.ndarray:
        """
        应用彩色映射
        
        Args:
            img: 归一化到0-1的灰度图�?
            colormap_name: 彩色映射名称
        """
        # 确保图像�?-1范围
        img_norm = np.clip(img, 0, 1)
        
        # 选择彩色映射
        if colormap_name == 'xray':
            cmap = self.xray_colormap
        elif colormap_name in self.colormaps:
            cmap = self.colormaps[colormap_name]
        else:
            cmap = self.xray_colormap
        
        # 应用彩色映射
        colored = cmap(img_norm)
        
        # 转换为BGR格式（OpenCV格式�?
        colored_bgr = (colored[:, :, :3] * 255).astype(np.uint8)
        colored_bgr = cv2.cvtColor(colored_bgr, cv2.COLOR_RGB2BGR)
        
        return colored_bgr
    
    def adaptive_colorize(self, img: np.ndarray, method: str = 'xray') -> np.ndarray:
        """
        自适应彩色�?
        根据图像特征选择最佳彩色映�?
        """
        # 计算图像统计信息
        mean_val = np.mean(img)
        std_val = np.std(img)
        
        # 根据图像特征选择彩色映射
        if method == 'auto':
            if std_val < 0.1:  # 低对比度
                colormap_name = 'viridis'
            elif mean_val < 0.3:  # 暗图�?
                colormap_name = 'hot'
            elif mean_val > 0.7:  # 亮图�?
                colormap_name = 'cool'
            else:
                colormap_name = 'xray'
        else:
            colormap_name = method
        
        return self.apply_colormap(img, colormap_name)
    
    def multi_colormap_fusion(self, img: np.ndarray, 
                             colormaps: list = ['xray', 'hot', 'viridis'],
                             weights: list = None) -> np.ndarray:
        """
        多彩色映射融�?
        结合多种彩色映射的优�?
        """
        if weights is None:
            weights = [1.0 / len(colormaps)] * len(colormaps)
        
        colored_imgs = []
        for cmap_name in colormaps:
            colored = self.apply_colormap(img, cmap_name)
            colored_imgs.append(colored.astype(np.float32))
        
        # 加权融合
        fused = np.zeros_like(colored_imgs[0], dtype=np.float32)
        for colored, weight in zip(colored_imgs, weights):
            fused += colored * weight
        
        fused = np.clip(fused, 0, 255).astype(np.uint8)
        return fused
    
    def enhance_before_colorize(self, img: np.ndarray) -> np.ndarray:
        """
        彩色化前的增强处�?
        """
        # 对比度拉�?
        p2, p98 = np.percentile(img, [2, 98])
        enhanced = exposure.rescale_intensity(img, in_range=(p2, p98))
        
        # Gamma校正
        enhanced = exposure.adjust_gamma(enhanced, gamma=1.2)
        
        return enhanced
    
    def colorize_file(self, input_path: str, output_path: str, 
                     colormap: str = 'xray', enhance: bool = True):
        """
        彩色化单个文�?
        """
        # 读取图像
        img = cv2.imread(str(input_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"无法读取图像: {input_path}")
        
        # 归一化到0-1
        img_norm = img.astype(np.float32) / 255.0
        
        # 增强（可选）
        if enhance:
            img_norm = self.enhance_before_colorize(img_norm)
        
        # 应用彩色映射
        colored = self.apply_colormap(img_norm, colormap)
        
        # 保存
        cv2.imwrite(str(output_path), colored)
        return colored


def process_all_results(outputs/output_base_dir: str = "outputs/output_all",
                       dual_energy_dir: str = "outputs/output_dual_energy",
                       color_output_dir: str = "outputs/output_colorized",
                       colormap: str = 'xray'):
    """
    处理所有结果，生成彩色版本
    """
    colorizer = Colorizer()
    
    outputs/output_base = Path(outputs/output_base_dir)
    dual_energy = Path(dual_energy_dir)
    color_output = Path(color_output_dir)
    color_output.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("开始生成彩色版�?..")
    print("=" * 60)
    
    # 1. 处理单电压结�?
    print("\n[1/2] 处理单电压增强结�?..")
    if outputs/output_base.exists():
        for voltage_dir in sorted(outputs/output_base.iterdir()):
            if not voltage_dir.is_dir():
                continue
            
            voltage = voltage_dir.name
            print(f"  处理电压: {voltage}")
            
            for img_type_dir in voltage_dir.iterdir():
                if not img_type_dir.is_dir():
                    continue
                
                img_type = img_type_dir.name
                color_voltage_dir = color_output / "single_voltage" / voltage / img_type
                color_voltage_dir.mkdir(parents=True, exist_ok=True)
                
                # 处理该目录下的所有PNG文件
                for img_file in img_type_dir.glob("*.png"):
                    try:
                        output_file = color_voltage_dir / f"{img_file.stem}_colorized.png"
                        colorizer.colorize_file(
                            str(img_file),
                            str(output_file),
                            colormap=colormap,
                            enhance=True
                        )
                        print(f"    [OK] {img_file.name} -> {output_file.name}")
                    except Exception as e:
                        print(f"    [ERROR] 处理 {img_file.name} 失败: {e}")
    
    # 2. 处理双能图像对结�?
    print("\n[2/2] 处理双能图像对结�?..")
    if dual_energy.exists():
        for pair_dir in sorted(dual_energy.iterdir()):
            if not pair_dir.is_dir():
                continue
            
            pair_name = pair_dir.name
            print(f"  处理: {pair_name}")
            
            for img_type_dir in pair_dir.iterdir():
                if not img_type_dir.is_dir():
                    continue
                
                img_type = img_type_dir.name
                color_pair_dir = color_output / "dual_energy" / pair_name / img_type
                color_pair_dir.mkdir(parents=True, exist_ok=True)
                
                # 处理该目录下的所有PNG文件
                for img_file in img_type_dir.glob("*.png"):
                    try:
                        output_file = color_pair_dir / f"{img_file.stem}_colorized.png"
                        colorizer.colorize_file(
                            str(img_file),
                            str(output_file),
                            colormap=colormap,
                            enhance=True
                        )
                        print(f"    [OK] {img_file.name} -> {output_file.name}")
                    except Exception as e:
                        print(f"    [ERROR] 处理 {img_file.name} 失败: {e}")
    
    print("\n" + "=" * 60)
    print("彩色版本生成完成�?)
    print("=" * 60)
    print(f"\n输出目录: {color_output}")
    print("  - single_voltage/: 单电压彩色结�?)
    print("  - dual_energy/: 双能图像对彩色结�?)


def create_color_comparison(output_dir: str = "outputs/output_colorized",
                           comparison_file: str = "color_comparison.png"):
    """
    创建彩色版本对比�?
    """
    color_output = Path(output_dir)
    
    if not color_output.exists():
        print("彩色输出目录不存在，请先运行处理")
        return
    
    # 收集图像
    single_voltage_dir = color_output / "single_voltage"
    dual_energy_dir = color_output / "dual_energy"
    
    fig = plt.figure(figsize=(20, 14))
    gs = plt.GridSpec(3, 4, figure=fig, hspace=0.3, wspace=0.2)
    
    # 显示单电压结果（选择几个代表性的�?
    voltages_to_show = ['20kv', '30kv', '40kv', '50kv']
    img_types = ['arw']
    
    for idx, voltage in enumerate(voltages_to_show):
        if idx >= 4:
            break
        
        voltage_dir = single_voltage_dir / voltage
        if not voltage_dir.exists():
            continue
        
        # 找到第一个可用的图像
        img_path = None
        for img_type in img_types:
            img_type_dir = voltage_dir / img_type
            if img_type_dir.exists():
                # 找comprehensive_enhanced的彩色版�?
                for f in img_type_dir.glob("*comprehensive_enhanced*colorized.png"):
                    img_path = f
                    break
                if img_path:
                    break
        
        if img_path and img_path.exists():
            img = cv2.imread(str(img_path))
            if img is not None:
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                ax = fig.add_subplot(gs[0, idx])
                ax.imshow(img_rgb)
                ax.set_title(f'{voltage} - 综合增强(彩色)', fontsize=10)
                ax.axis('off')
    
    # 显示双能处理结果
    dual_results = [
        ('dual_energy_subtraction', '双能减影'),
        ('soft_tissue', '软组�?),
        ('bone_material', '骨骼材料'),
        ('low_energy_enhanced', '低能增强'),
    ]
    
    pair_dir = dual_energy_dir / "20kv_vs_50kv" / "arw"
    if pair_dir.exists():
        for idx, (filename_part, title) in enumerate(dual_results):
            if idx >= 4:
                break
            
            # 查找匹配的文�?
            for f in pair_dir.glob(f"*{filename_part}*colorized.png"):
                img = cv2.imread(str(f))
                if img is not None:
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    ax = fig.add_subplot(gs[1, idx])
                    ax.imshow(img_rgb)
                    ax.set_title(f'{title}(彩色)', fontsize=10)
                    ax.axis('off')
                break
    
    # 显示不同彩色映射的对�?
    print("\n创建彩色映射对比...")
    # 这里可以添加不同colormap的对�?
    
    plt.suptitle('X射线双能成像 - 彩色增强效果对比', fontsize=16, y=0.98)
    plt.savefig(comparison_file, dpi=300, bbox_inches='tight')
    print(f"对比图已保存: {comparison_file}")
    plt.close()


def main():
    """主函�?""
    import argparse
    
    parser = argparse.ArgumentParser(description='生成彩色版本的X射线成像结果')
    parser.add_argument('--colormap', type=str, default='xray',
                       choices=['xray', 'jet', 'hot', 'viridis', 'plasma', 'inferno', 'magma', 'turbo'],
                       help='彩色映射方案')
    parser.add_argument('--output', type=str, default='outputs/output_colorized',
                       help='彩色输出目录')
    
    args = parser.parse_args()
    
    # 处理所有结�?
    process_all_results(
        outputs/output_base_dir="outputs/output_all",
        dual_energy_dir="outputs/output_dual_energy",
        color_output_dir=args.output,
        colormap=args.colormap
    )
    
    # 创建对比�?
    create_color_comparison(
        output_dir=args.output,
        comparison_file=f"color_comparison_{args.colormap}.png"
    )


if __name__ == "__main__":
    main()
