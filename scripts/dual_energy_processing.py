"""
X射线双能成像处理系统
实现SCI论文中常用的图像增强和材料区分算
"""

import numpy as np
import cv2
from scipy import ndimage, signal
from skimage import exposure, filters, restoration, feature
from skimage.filters import unsharp_mask
import matplotlib.pyplot as plt
from pathlib import Path
import rawpy
from typing import Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

try:
    from scripts.advanced_algorithms import AdvancedDualEnergyAlgorithms
    ADVANCED_AVAILABLE = True
except ImportError:
    ADVANCED_AVAILABLE = False
    print("警告: 高级算法模块未找到部分功能可能不可用")


class DualEnergyProcessor:
    """X射线双能成像处理器"""
    
    def __init__(self):
        self.low_energy_img = None
        self.high_energy_img = None
        if ADVANCED_AVAILABLE:
            self.advanced = AdvancedDualEnergyAlgorithms()
        else:
            self.advanced = None
        
    def load_image(self, image_path: str) -> np.ndarray:
        """加载图像支持JPG和ARW格式"""
        path = Path(image_path)
        
        # 确保路径存在
        if not path.exists():
            # 尝试使用绝对路径
            abs_path = Path(image_path).resolve()
            if abs_path.exists():
                path = abs_path
            else:
                raise FileNotFoundError(f"图像文件不存在 {image_path}")
        
        if path.suffix.upper() == '.ARW':
            # 处理Sony RAW格式
            try:
                with rawpy.imread(str(path)) as raw:
                    rgb = raw.postprocess(
                        use_camera_wb=True,
                        half_size=False,
                        no_auto_bright=True,
                        rgb = raw.postprocess(
                        use_camera_wb=True,
                        half_size=False,
                        no_auto_bright=True,
                        output_bps=16
                    )
                    )
                    # 转换为灰度图
                    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                    # 归一化到0-255确保是uint8
                    if gray.dtype != np.uint8:
                        gray = (gray / gray.max() * 255).astype(np.uint8)
                    return gray
            except Exception as e:
                print(f"ARW读取失败: {e}")
                return None
        else:
            # 读取JPG/PNG等格
            img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                # 尝试使用绝对路径
                abs_path = Path(image_path).resolve()
                img = cv2.imread(str(abs_path), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    raise ValueError(f"无法读取图像: {image_path}")
            return img
    
    def preprocess_image(self, img: np.ndarray) -> np.ndarray:
        """图像预处理去噪和归一""
        # 确保是uint8格式fastNlMeansDenoising需要
        if img.dtype != np.uint8:
            if img.max() > 255:
                img = (img / img.max() * 255).astype(np.uint8)
            else:
                img = img.astype(np.uint8)
        
        # 非局部均值去噪保留细节
        try:
            img_denoised = cv2.fastNlMeansDenoising(img, None, 10, 7, 21)
        except cv2.error:
            # 如果去噪失败直接使用原
            img_denoised = img
        
        # 归一化到0-1范围
        img_norm = (img_denoised.astype(np.float32) - img_denoised.min()) / (img_denoised.max() - img_denoised.min() + 1e-8)
        
        return img_norm
    
    def dual_energy_subtraction(self, low_energy: np.ndarray, 
                                high_energy: np.ndarray,
                                weight: float = 1.0) -> np.ndarray:
        """
        双能减影算法
        用于分离不同材料的成像
        """
        # 确保图像尺寸一
        if low_energy.shape != high_energy.shape:
            h, w = min(low_energy.shape[0], high_energy.shape[0]), \
                   min(low_energy.shape[1], high_energy.shape[1])
            low_energy = cv2.resize(low_energy, (w, h))
            high_energy = cv2.resize(high_energy, (w, h))
        
        # 双能减影低- 高能
        subtracted = low_energy - weight * high_energy
        
        # 归一
        subtracted = (subtracted - subtracted.min()) / (subtracted.max() - subtracted.min() + 1e-8)
        
        return subtracted
    
    def material_decomposition(self, low_energy: np.ndarray,
                               high_energy: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        """
        材料分解算法基于双能成像
        分离软组织和骨骼/高密度材料
        """
        
        # 材料分解矩阵基于双能成像理论
        # 假设低能图= a1*软组+ a2*骨骼
        #       高能图像 = b1*软组+ b2*骨骼
        
        # 简化的材料分解可根据实际标定调整系数
        alpha = 0.7  # 软组织在低能中的权重
        beta = 0.3   # 骨骼在低能中的权
        
        # 求解材料分量
        # 使用矩阵求逆方块
        A = np.array([[alpha, beta], [1-alpha, 1-beta]])
        
        # 构建观测向量
        low_vec = low_norm.flatten()
        high_vec = high_norm.flatten()
        
        # 逐像素求解简化版本
        soft_tissue = low_norm * 0.6 + high_norm * 0.4
        bone_material = low_norm * 0.4 - high_norm * 0.3
        
        # 确保非负
        soft_tissue = np.clip(soft_tissue, 0, 1)
        bone_material = np.clip(bone_material, 0, 1)
        
        return soft_tissue, bone_material
    
    def clahe_enhancement(self, img: np.ndarray, 
                         clip_limit: float = 2.0,
                         tile_grid_size: Tuple[int, int] = (8, 8)) -> np.ndarray:
        """
        CLAHE (Contrast Limited Adaptive Histogram Equalization)
        自适应对比度限制直方图均衡
        """
        # 转换为uint8
        img_uint8 = (img * 255).astype(np.uint8)
        
        # 创建CLAHE对象
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        
        # 应用CLAHE
        enhanced = clahe.apply(img_uint8)
        
        # 归一化回0-1
        return enhanced.astype(np.float32) / 255.0
    
    def wavelet_enhancement(self, img: np.ndarray, 
                           wavelet: str = 'db4',
                           mode: str = 'soft',
                           threshold: float = 0.1) -> np.ndarray:
        """
        小波变换增强算法
        用于多尺度细节增强和去噪
        """
        try:
            import pywt
            
            # 小波分解
            coeffs = pywt.wavedec2(img, wavelet, level=3)
            
            # 增强高频系数细节
            coeffs_enhanced = list(coeffs)
            
            # 对每个高频子带进行增
            for i in range(1, len(coeffs_enhanced)):
                # 软阈值去噪和增强
                coeffs_enhanced[i] = tuple(
                    pywt.threshold(detail, threshold, mode=mode) * 1.5
                    for detail in coeffs_enhanced[i]
                )
            
            # 小波重构
            enhanced = pywt.waverec2(coeffs_enhanced, wavelet)
            
            # 归一
            enhanced = np.clip(enhanced, 0, 1)
            
            return enhanced
            
        except ImportError:
            print("警告: PyWavelets未安装使用替代方法")
            # 使用拉普拉斯算子作为替代
            laplacian = cv2.Laplacian((img * 255).astype(np.uint8), cv2.CV_64F)
            enhanced = img + laplacian.astype(np.float32) / 255.0 * 0.3
            return np.clip(enhanced, 0, 1)
    
    def unsharp_masking(self, img: np.ndarray,
                       radius: float = 1.0,
                       amount: float = 1.5) -> np.ndarray:
        """
        非锐化掩蔽算
        用于边缘增强
        """
        enhanced = unsharp_mask(img, radius=radius, amount=amount)
        return np.clip(enhanced, 0, 1)
    
    def adaptive_histogram_equalization(self, img: np.ndarray) -> np.ndarray:
        """
        自适应直方图均衡化
        """
        img_uint8 = (img * 255).astype(np.uint8)
        equalized = exposure.equalize_adapthist(img_uint8, clip_limit=0.03)
        return equalized
    
    def multi_scale_enhancement(self, img: np.ndarray) -> np.ndarray:
        """
        多尺度增强算
        结合多个尺度的信息进行增
        """
        # 创建多个尺度的图
        scales = [1, 2, 4]
        enhanced_scales = []
        
        for scale in scales:
            if scale == 1:
                scaled_img = img
            else:
                h, w = img.shape
                scaled_img = cv2.resize(img, (w//scale, h//scale))
                scaled_img = cv2.resize(scaled_img, (w, h))
            
            # 对每个尺度进行增
            enhanced = self.clahe_enhancement(scaled_img)
            enhanced_scales.append(enhanced)
        
        # 加权融合
        weights = [0.5, 0.3, 0.2]
        result = np.zeros_like(img)
        for enhanced, weight in zip(enhanced_scales, weights):
            result += enhanced * weight
        
        return np.clip(result, 0, 1)
    
    def edge_enhancement(self, img: np.ndarray, 
                        method: str = 'canny') -> np.ndarray:
        """
        边缘增强算法
        """
        img_uint8 = (img * 255).astype(np.uint8)
        
        if method == 'canny':
            edges = cv2.Canny(img_uint8, 50, 150)
            # 将边缘叠加到原图
            enhanced = img + edges.astype(np.float32) / 255.0 * 0.3
        elif method == 'sobel':
            sobelx = cv2.Sobel(img_uint8, cv2.CV_64F, 1, 0, ksize=3)
            sobely = cv2.Sobel(img_uint8, cv2.CV_64F, 0, 1, ksize=3)
            edges = np.sqrt(sobelx**2 + sobely**2)
            edges_norm = (edges - edges.min()) / (edges.max() - edges.min() + 1e-8)
            enhanced = img + edges_norm * 0.2
        else:
            enhanced = img
        
        return np.clip(enhanced, 0, 1)
    
    def gamma_correction(self, img: np.ndarray, gamma: float = 1.5) -> np.ndarray:
        """
        Gamma校正
        用于对比度调
        """
        return exposure.adjust_gamma(img, gamma=gamma)
    
    def comprehensive_enhancement(self, img: np.ndarray, use_advanced: bool = True) -> np.ndarray:
        """
        综合增强算法
        结合多种方法进行综合增强
        """
        # 1. 预处
        processed = self.preprocess_image(img)
        
        # 2. CLAHE增强
        processed = self.clahe_enhancement(processed, clip_limit=3.0)
        
        # 3. 小波增强如果可用
        try:
            processed = self.wavelet_enhancement(processed)
        except:
            pass
        
        # 4. 非锐化掩
        processed = self.unsharp_masking(processed, radius=1.5, amount=1.2)
        
        # 5. Gamma校正
        processed = self.gamma_correction(processed, gamma=1.3)
        
        # 6. 边缘增强
        processed = self.edge_enhancement(processed, method='sobel')
        
        # 7. 如果可用应用高级算
        if use_advanced and self.advanced is not None:
            try:
                # 应用高级综合增强
                processed = self.advanced.comprehensive_advanced_enhancement(processed)
            except Exception as e:
                print(f"高级算法应用失败: {e}")
        
        return processed
    
    def process_dual_energy_pair(self, low_energy_path: str,
                                high_energy_path: str,
                                output_dir: str = "output",
                                use_advanced: bool = True) -> dict:
        """
        处理双能图像对
        返回所有处理结果
        """
        # 加载图像
        low_img = self.load_image(low_energy_path)
        high_img = self.load_image(high_energy_path)
        
        if low_img is None or high_img is None:
            raise ValueError("图像加载失败")
        
        # 预处
        low_processed = self.preprocess_image(low_img)
        high_processed = self.preprocess_image(high_img)
        
        results = {}
        
        # 1. 双能减影
        results['dual_energy_subtraction'] = self.dual_energy_subtraction(
            low_processed, high_processed
        )
        
        # 2. 自适应双能减影如果高级算法可用
        if use_advanced and self.advanced is not None:
            try:
                results['adaptive_dual_energy_subtraction'] = \
                    self.advanced.adaptive_dual_energy_subtraction(
                        low_processed, high_processed
                    )
            except:
                pass
        
        # 3. 材料分解
        soft_tissue, bone = self.material_decomposition(
            low_processed, high_processed
        )
        results['soft_tissue'] = soft_tissue
        results['bone_material'] = bone
        
        # 4. 迭代材料分解如果高级算法可用
        if use_advanced and self.advanced is not None:
            try:
                soft_tissue_iter, bone_iter = \
                    self.advanced.iterative_decomposition(
                        low_processed, high_processed
                    )
                results['soft_tissue_iterative'] = soft_tissue_iter
                results['bone_material_iterative'] = bone_iter
            except:
                pass
        
        # 5. 低能图像增强
        results['low_energy_enhanced'] = self.comprehensive_enhancement(
            low_processed, use_advanced=use_advanced
        )
        
        # 6. 高能图像增强
        results['high_energy_enhanced'] = self.comprehensive_enhancement(
            high_processed, use_advanced=use_advanced
        )
        
        # 7. 多尺度增
        results['low_energy_multiscale'] = self.multi_scale_enhancement(low_processed)
        results['high_energy_multiscale'] = self.multi_scale_enhancement(high_processed)
        
        # 8. Retinex增强如果高级算法可用
        if use_advanced and self.advanced is not None:
            try:
                results['low_energy_retinex'] = \
                    self.advanced.retinex_enhancement(low_processed)
                results['high_energy_retinex'] = \
                    self.advanced.retinex_enhancement(high_processed)
            except:
                pass
        
        return results
    
    def save_results(self, results: dict, output_dir: str, prefix: str = ""):
        """保存处理结果"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        for name, img in results.items():
            # 转换为uint8
            img_uint8 = (img * 255).astype(np.uint8)
            
            # 保存
            filename = f"{prefix}_{name}.png" if prefix else f"{name}.png"
            cv2.imwrite(str(output_path / filename), img_uint8)
            print(f"已保存 {filename}")


def main():
    """主函数示例"""
    processor = DualEnergyProcessor()
    
    # 示例处理一对双能图
    low_energy_path = "data/叠层效果20-50kv/20kv/DSC00575.JPG"
    high_energy_path = "data/叠层效果20-50kv/50kv/DSC00585.JPG"
    
    print("开始处理双能图..")
    results =     processor.process_dual_energy_pair(
        low_energy_path, high_energy_path, output_dir="output"
    )
    
    print("保存处理结果...")
    processor.save_results(results, "output", prefix="dual_energy")
    
    print("处理完成！")


if __name__ == "__main__":
    main()
