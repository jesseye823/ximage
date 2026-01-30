"""
批量处理X射线双能成像数据
处理所有电压下的图像并进行对比分析
"""

import numpy as np
import cv2
from pathlib import Path
from scripts.dual_energy_processing import DualEnergyProcessor
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import json
# 导入中文字体配置
try:
    from scripts import chinese_font_config
except ImportError:
    pass


class BatchProcessor:
    """批量处理�?""
    
    def __init__(self, data_dir: str = "data/叠层效果20-50kv"):
        self.data_dir = Path(data_dir)
        self.processor = DualEnergyProcessor()
        self.voltage_dirs = sorted([d for d in self.data_dir.iterdir() if d.is_dir()])
        
    def get_image_pairs(self, voltage_dir: Path) -> dict:
        """获取某个电压下的图像�?""
        # 使用绝对路径确保正确找到文件
        voltage_dir = voltage_dir.resolve()
        
        jpg_files = list(voltage_dir.glob("*.JPG")) + list(voltage_dir.glob("*.jpg"))
        arw_files = list(voltage_dir.glob("*.ARW")) + list(voltage_dir.glob("*.arw"))
        
        pairs = {}
        if jpg_files:
            pairs['jpg'] = jpg_files[0].resolve()
        if arw_files:
            pairs['arw'] = arw_files[0].resolve()
        
        return pairs
    
    def process_all_voltages(self, output_dir: str = "outputs/output_all"):
        """处理所有电压下的图�?""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        all_results = {}
        
        for voltage_dir in self.voltage_dirs:
            voltage = voltage_dir.name
            print(f"\n处理电压: {voltage}")
            
            pairs = self.get_image_pairs(voltage_dir)
            
            if not pairs:
                print(f"  警告: {voltage} 目录下没有找到图像文�?)
                continue
            
            # 处理每个图像
            voltage_results = {}
            
            for img_type, img_path in pairs.items():
                print(f"  处理 {img_type}: {img_path.name}")
                
                try:
                    # 加载图像（使用绝对路径）
                    img = self.processor.load_image(str(img_path.resolve()))
                    if img is None:
                        print(f"    警告: 图像加载失败")
                        continue
                    
                    # 预处�?
                    processed = self.processor.preprocess_image(img)
                    
                    # 综合增强
                    enhanced = self.processor.comprehensive_enhancement(processed)
                    
                    # CLAHE增强
                    clahe_enhanced = self.processor.clahe_enhancement(processed, clip_limit=3.0)
                    
                    # 多尺度增�?
                    multiscale_enhanced = self.processor.multi_scale_enhancement(processed)
                    
                    # 保存结果
                    voltage_results[img_type] = {
                        'original': processed,
                        'comprehensive': enhanced,
                        'clahe': clahe_enhanced,
                        'multiscale': multiscale_enhanced
                    }
                    
                    # 保存图像
                    save_dir = output_path / voltage / img_type
                    save_dir.mkdir(parents=True, exist_ok=True)
                    
                    self.processor.save_results(
                        {
                            'original': processed,
                            'comprehensive_enhanced': enhanced,
                            'clahe_enhanced': clahe_enhanced,
                            'multiscale_enhanced': multiscale_enhanced
                        },
                        str(save_dir),
                        prefix=img_path.stem
                    )
                    
                except Exception as e:
                    print(f"  错误处理 {img_path.name}: {e}")
                    continue
            
            all_results[voltage] = voltage_results
        
        return all_results
    
    def process_dual_energy_pairs(self, low_voltage: str, high_voltage: str,
                                  output_dir: str = "outputs/output_dual_energy"):
        """处理双能图像�?""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        low_dir = self.data_dir / low_voltage
        high_dir = self.data_dir / high_voltage
        
        if not low_dir.exists() or not high_dir.exists():
            raise ValueError(f"电压目录不存�? {low_voltage} �?{high_voltage}")
        
        low_pairs = self.get_image_pairs(low_dir)
        high_pairs = self.get_image_pairs(high_dir)
        
        results = {}
        
        # 尝试匹配JPG对或ARW�?
        for img_type in ['jpg', 'arw']:
            if img_type in low_pairs and img_type in high_pairs:
                print(f"\n处理双能图像�?({img_type}):")
                print(f"  低能: {low_voltage} - {low_pairs[img_type].name}")
                print(f"  高能: {high_voltage} - {high_pairs[img_type].name}")
                
                try:
                    dual_results = self.processor.process_dual_energy_pair(
                        str(low_pairs[img_type].resolve()),
                        str(high_pairs[img_type].resolve()),
                        str(output_path)
                    )
                    
                    # 保存结果
                    save_dir = output_path / f"{low_voltage}_vs_{high_voltage}" / img_type
                    save_dir.mkdir(parents=True, exist_ok=True)
                    
                    self.processor.save_results(
                        dual_results,
                        str(save_dir),
                        prefix=f"{low_voltage}_{high_voltage}"
                    )
                    
                    results[f"{low_voltage}_vs_{high_voltage}_{img_type}"] = dual_results
                    
                except Exception as e:
                    print(f"  错误: {e}")
                    continue
        
        return results
    
    def create_comparison_plot(self, results: dict, output_path: str = "comparison.png"):
        """创建对比�?""
        fig = plt.figure(figsize=(20, 12))
        gs = GridSpec(3, 4, figure=fig, hspace=0.3, wspace=0.3)
        
        voltages = sorted([k for k in results.keys() if results[k]])
        
        for idx, voltage in enumerate(voltages[:4]):  # 最多显�?个电�?
            voltage_data = results[voltage]
            
            # 找到第一个可用的图像类型
            img_type = None
            for t in ['jpg', 'arw']:
                if t in voltage_data:
                    img_type = t
                    break
            
            if img_type is None:
                continue
            
            data = voltage_data[img_type]
            
            # 显示原图
            ax1 = fig.add_subplot(gs[0, idx])
            ax1.imshow(data['original'], cmap='gray')
            ax1.set_title(f'{voltage} - 原图', fontsize=10)
            ax1.axis('off')
            
            # 显示综合增强
            ax2 = fig.add_subplot(gs[1, idx])
            ax2.imshow(data['comprehensive'], cmap='gray')
            ax2.set_title(f'{voltage} - 综合增强', fontsize=10)
            ax2.axis('off')
            
            # 显示CLAHE增强
            ax3 = fig.add_subplot(gs[2, idx])
            ax3.imshow(data['clahe'], cmap='gray')
            ax3.set_title(f'{voltage} - CLAHE增强', fontsize=10)
            ax3.axis('off')
        
        plt.suptitle('X射线双能成像增强效果对比', fontsize=16, y=0.98)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"对比图已保存: {output_path}")
        plt.close()


def main():
    """主函�?""
    print("=" * 60)
    print("X射线双能成像批量处理系统")
    print("=" * 60)
    
    batch_processor = BatchProcessor()
    
    # 1. 处理所有电压下的图�?
    print("\n[1/2] 处理所有电压下的图�?..")
    all_results = batch_processor.process_all_voltages(output_dir="outputs/output_all")
    
    # 2. 创建对比�?
    print("\n[2/2] 创建对比�?..")
    batch_processor.create_comparison_plot(all_results, "comparison_all_voltages.png")
    
    # 3. 处理双能图像对（20kv vs 50kv�?
    print("\n[3/3] 处理双能图像�?(20kv vs 50kv)...")
    dual_results = batch_processor.process_dual_energy_pairs(
        "20kv", "50kv", output_dir="outputs/output_dual_energy"
    )
    
    print("\n" + "=" * 60)
    print("处理完成�?)
    print("=" * 60)
    print("\n输出目录:")
    print("  - outputs/output_all/: 所有电压的增强结果")
    print("  - outputs/output_dual_energy/: 双能图像对处理结�?)
    print("  - comparison_all_voltages.png: 对比�?)


if __name__ == "__main__":
    main()
