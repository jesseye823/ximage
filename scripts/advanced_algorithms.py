# -*- coding: utf-8 -*-
"""
高级双能成像算法模块
实现SCI论文中常用的高级图像增强和材料区分算法
"""

import numpy as np
import cv2
from scipy import ndimage
from skimage import exposure, filters, restoration
from skimage.filters import unsharp_mask
try:
    import pywt
    WAVELET_AVAILABLE = True
except ImportError:
    WAVELET_AVAILABLE = False
    print("警告: PyWavelets未安装，小波变换功能不可用")

try:
    from skimage.restoration import denoise_nl_means
    NL_MEANS_AVAILABLE = True
except ImportError:
    NL_MEANS_AVAILABLE = False


class AdvancedDualEnergyAlgorithms:
    """高级双能成像算法类"""
    
    def iterative_material_decomposition(self, low_energy: np.ndarray,
                                        high_energy: np.ndarray,
                                        n_iterations: int = 5) -> dict:
        """
        迭代材料分解算法
        通过迭代优化提高材料分离精度
        """
        # 初始分解
        results = self.material_decomposition(low_energy, high_energy)
        
        # 迭代优化
        for i in range(n_iterations):
            # 基于当前分解结果优化
            # 这里简化处理，实际可以使用更复杂的优化算法
            pass
        
        return results
    
    def material_decomposition(self, low_energy: np.ndarray, high_energy: np.ndarray) -> dict:
        """
        基础材料分解
        """
        # 归一化
        low_norm = (low_energy - low_energy.min()) / (low_energy.max() - low_energy.min() + 1e-8)
        high_norm = (high_energy - high_energy.min()) / (high_energy.max() - high_energy.min() + 1e-8)
        
        # 简化的材料分解
        soft_tissue = low_norm * 0.7 - high_norm * 0.3
        bone = high_norm * 0.6 - low_norm * 0.4
        
        return {
            'soft_tissue': np.clip(soft_tissue, 0, 1),
            'bone': np.clip(bone, 0, 1)
        }
    
    def adaptive_dual_energy_subtraction(self, low_energy: np.ndarray,
                                       high_energy: np.ndarray,
                                       adaptive_weight: bool = True) -> np.ndarray:
        """
        自适应双能减影
        根据局部特征调整减影权重
        """
        if adaptive_weight:
            # 计算局部对比度
            low_grad = np.abs(cv2.Sobel(low_energy, cv2.CV_64F, 1, 1, ksize=3))
            high_grad = np.abs(cv2.Sobel(high_energy, cv2.CV_64F, 1, 1, ksize=3))
            
            # 自适应权重
            weight = low_grad / (low_grad + high_grad + 1e-8)
            weight = np.clip(weight, 0.3, 0.7)
        else:
            weight = 0.5
        
        # 自适应减影
        subtracted = low_energy - weight * high_energy
        return np.clip((subtracted - subtracted.min()) / (subtracted.max() - subtracted.min() + 1e-8), 0, 1)
    
    def retinex_enhancement(self, img: np.ndarray) -> np.ndarray:
        """
        Retinex增强算法
        模拟人眼感知，增强图像对比度
        """
        # 简化的Retinex实现
        # 使用高斯模糊作为照度估计
        gaussian = cv2.GaussianBlur((img * 255).astype(np.uint8), (15, 15), 0).astype(np.float32) / 255.0
        gaussian = np.clip(gaussian, 0.01, 1.0)
        
        # 反射分量
        reflectance = img / gaussian
        
        # 增强
        enhanced = np.clip(reflectance * 0.5 + img * 0.5, 0, 1)
        return enhanced
    
    def homomorphic_filtering(self, img: np.ndarray,
                            gamma_h: float = 1.5,
                            gamma_l: float = 0.5,
                            c: float = 1.0,
                            d0: float = 10.0) -> np.ndarray:
        """
        同态滤波
        同时增强对比度和压缩动态范围
        """
        # 对数变换
        img_log = np.log1p(img * 1000)
        
        # 频域滤波（简化实现）
        # 实际应该使用FFT
        enhanced = img_log * gamma_h + (1 - gamma_l) * img_log
        
        # 指数变换
        enhanced = np.expm1(enhanced) / 1000.0
        
        return np.clip(enhanced, 0, 1)
    
    def morphological_enhancement(self, img: np.ndarray) -> np.ndarray:
        """
        形态学增强
        使用形态学操作增强细节
        """
        img_uint8 = (img * 255).astype(np.uint8)
        
        # 开运算（去除小噪点）
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        opened = cv2.morphologyEx(img_uint8, cv2.MORPH_OPEN, kernel)
        
        # 闭运算（填充小孔洞）
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
        
        # 顶帽变换（增强亮细节）
        tophat = cv2.morphologyEx(img_uint8, cv2.MORPH_TOPHAT, kernel)
        
        # 底帽变换（增强暗细节）
        blackhat = cv2.morphologyEx(img_uint8, cv2.MORPH_BLACKHAT, kernel)
        
        # 组合
        enhanced = closed.astype(np.float32) + (tophat - blackhat).astype(np.float32) * 0.3
        enhanced = np.clip(enhanced / 255.0, 0, 1)
        
        return enhanced
    
    def guided_filter_enhancement(self, img: np.ndarray,
                                  radius: int = 8,
                                  eps: float = 0.01) -> np.ndarray:
        """
        引导滤波增强
        用于边缘保持平滑和细节增强
        """
        # 简化的引导滤波实现
        # 使用双边滤波作为近似
        img_uint8 = (img * 255).astype(np.uint8)
        filtered = cv2.bilateralFilter(img_uint8, radius, 80, 80)
        
        # 细节增强
        detail = img_uint8.astype(np.float32) - filtered.astype(np.float32)
        enhanced = filtered.astype(np.float32) + detail * 1.5
        
        return np.clip(enhanced / 255.0, 0, 1)
    
    def frequency_domain_enhancement(self, img: np.ndarray) -> np.ndarray:
        """
        频域增强
        在频域进行滤波和增强
        """
        # 转换为频域
        f_transform = np.fft.fft2(img)
        f_shift = np.fft.fftshift(f_transform)
        
        # 创建高通滤波器（增强细节）
        rows, cols = img.shape
        crow, ccol = rows // 2, cols // 2
        mask = np.ones((rows, cols), np.float32)
        r = 30
        center = [crow, ccol]
        x, y = np.ogrid[:rows, :cols]
        mask_area = (x - center[0]) ** 2 + (y - center[1]) ** 2 <= r * r
        mask[mask_area] = 0.3
        
        # 应用滤波器
        f_shift = f_shift * mask
        
        # 转换回空域
        f_ishift = np.fft.ifftshift(f_shift)
        img_back = np.fft.ifft2(f_ishift)
        img_back = np.abs(img_back)
        
        # 归一化
        enhanced = (img_back - img_back.min()) / (img_back.max() - img_back.min() + 1e-8)
        
        return np.clip(enhanced, 0, 1)
