# X射线双能成像处理系统

这是一个用于X射线双能成像的Python处理系统，实现了多种SCI论文中常用的图像增强和材料区分算法。

## 功能特点

### 核心算法

1. **双能减影算法 (Dual-energy Subtraction)**
   - 分离不同材料的成像
   - 提高材料对比度

2. **材料分解算法 (Material Decomposition)**
   - 分离软组织和骨骼/高密度材料
   - 基于双能成像理论

3. **CLAHE增强 (Contrast Limited Adaptive Histogram Equalization)**
   - 自适应对比度限制直方图均衡化
   - 避免过度增强

4. **小波变换增强 (Wavelet Enhancement)**
   - 多尺度细节增强
   - 去噪和细节保留

5. **非锐化掩蔽 (Unsharp Masking)**
   - 边缘增强
   - 提高图像清晰度

6. **多尺度增强 (Multi-scale Enhancement)**
   - 结合多个尺度的信息
   - 综合增强效果

7. **边缘增强 (Edge Enhancement)**
   - Canny和Sobel边缘检测
   - 突出结构信息

8. **Gamma校正**
   - 对比度调整
   - 亮度优化

## 安装

### 方法1：使用虚拟环境（推荐）

1. **创建虚拟环境**（如果还没有创建）：
```bash
python -m venv venv
```

2. **激活虚拟环境**：
   - Windows (PowerShell):
     ```powershell
     .\venv\Scripts\Activate.ps1
     ```
     或者运行：
     ```powershell
     .\activate_env.ps1
     ```
   
   - Windows (CMD):
     ```cmd
     venv\Scripts\activate.bat
     ```
     或者运行：
     ```cmd
     activate_env.bat
     ```
   
   - Linux/Mac:
     ```bash
     source venv/bin/activate
     ```

3. **安装依赖包**：
```bash
pip install -r requirements.txt
```

### 方法2：直接安装（不推荐）

```bash
pip install -r requirements.txt
```

**注意**：建议使用虚拟环境以避免与系统Python包的冲突。

## 使用方法

### 1. 处理单个双能图像对

```python
from dual_energy_processing import DualEnergyProcessor

processor = DualEnergyProcessor()

# 处理双能图像对
results = processor.process_dual_energy_pair(
    low_energy_path="叠层效果20-50kv/20kv/DSC00575.JPG",
    high_energy_path="叠层效果20-50kv/50kv/DSC00585.JPG",
    output_dir="output"
)

# 保存结果
processor.save_results(results, "output", prefix="dual_energy")
```

### 2. 批量处理所有电压下的图像

```python
python batch_process.py
```

这将：
- 处理所有电压目录下的图像（20kv, 25kv, 30kv, 35kv, 40kv, 45kv, 50kv）
- 应用多种增强算法
- 生成对比图
- 处理双能图像对

### 3. 使用单个算法

```python
from dual_energy_processing import DualEnergyProcessor
import cv2

processor = DualEnergyProcessor()

# 加载图像
img = processor.load_image("path/to/image.jpg")

# 预处理
processed = processor.preprocess_image(img)

# 应用特定算法
clahe_result = processor.clahe_enhancement(processed)
wavelet_result = processor.wavelet_enhancement(processed)
edge_result = processor.edge_enhancement(processed)
```

## 输出结果

处理后的图像将保存在以下目录：

- `output_all/`: 所有电压的增强结果
  - `20kv/jpg/`: 20kv电压下的JPG图像处理结果
  - `20kv/arw/`: 20kv电压下的ARW图像处理结果
  - ... (其他电压)

- `output_dual_energy/`: 双能图像对处理结果
  - `20kv_vs_50kv/jpg/`: 20kv和50kv的双能处理结果

- `comparison_all_voltages.png`: 所有电压的对比图

## 算法说明

### 双能减影算法

双能减影是X射线双能成像的核心技术，通过低能和高能图像的加权差来分离不同材料：

```
Subtracted = Low_Energy - weight × High_Energy
```

### 材料分解算法

基于双能成像理论，将图像分解为不同材料分量：

- 软组织分量
- 骨骼/高密度材料分量

### CLAHE算法

自适应对比度限制直方图均衡化，在增强对比度的同时避免过度增强：

- 局部直方图均衡化
- 对比度限制防止噪声放大

### 小波变换增强

使用小波变换进行多尺度分析：

- 分解为不同频率子带
- 增强高频细节
- 重构增强后的图像

## 支持的图像格式

- JPG/JPEG
- PNG
- ARW (Sony RAW格式，需要rawpy库)

## 注意事项

1. ARW格式需要rawpy库支持
2. 小波变换需要PyWavelets库（可选，如果未安装会使用替代方法）
3. 处理大量图像时可能需要较长时间
4. 建议在处理前备份原始图像

## 参考文献

本系统实现的算法基于以下SCI论文中的方法：

1. Dual-energy subtraction radiography
2. Material decomposition in dual-energy CT
3. Adaptive histogram equalization techniques
4. Wavelet-based image enhancement
5. Multi-scale image processing

## 许可证

MIT License
