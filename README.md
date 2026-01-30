# X射线双能成像处理系统

## 项目结构

```
成像优化/
├── data/                    # 数据文件夹
│   ├── 叠层效果20-50kv/    # 叠层效果数据（20-50kV）
│   ├── 旋转30-35kV/        # 旋转数据（30-35kV）
│   └── 1.22/               # 暗场数据
│
├── scripts/                 # 脚本文件夹
│   ├── dual_energy_processing.py          # 双能成像核心处理模块
│   ├── advanced_algorithms.py            # 高级算法模块
│   ├── contrast_enhancement.py           # 对比度增强模块
│   ├── dark_field_correction.py          # 暗场校正模块
│   ├── auto_crop_xray_region.py          # 自动裁剪模块
│   ├── chinese_font_config.py            # 中文字体配置
│   ├── material_segmentation.py          # 材料分割模块
│   ├── enhanced_element_segmentation.py  # 元素分割模块
│   ├── color_based_material_segmentation.py  # 基于颜色的材料分割
│   ├── batch_process.py                  # 批量处理脚本
│   ├── enhance_contrast.py               # 对比度增强脚本
│   ├── apply_dark_field_correction.py    # 暗场校正应用脚本
│   └── ... (其他脚本)
│
├── outputs/                 # 输出文件夹
│   ├── output_contrast_enhanced/    # 对比度增强结果
│   ├── output_dark_field/           # 暗场处理结果
│   ├── output_material_based/       # 材料分割结果
│   └── ... (其他输出)
│
├── docs/                    # 文档文件夹
│   ├── README.md                      # 项目说明
│   ├── 使用说明.md                    # 使用说明
│   ├── 对比度增强算法原理详解.md      # 算法原理
│   └── ... (其他文档)
│
├── venv/                    # 虚拟环境（不要移动）
├── requirements.txt         # 依赖包列表
└── activate_env.ps1         # 环境激活脚本
```

## 快速开始

### 1. 激活虚拟环境

**Windows PowerShell:**
```powershell
.\venv\Scripts\Activate.ps1
```

**Windows CMD:**
```cmd
venv\Scripts\activate.bat
```

### 2. 运行脚本

所有脚本都在 `scripts/` 目录下，运行时需要指定正确的路径：

```bash
# 对比度增强
python scripts/enhance_contrast.py

# 暗场校正
python scripts/dark_field_correction.py --dark_dir "data/1.22"

# 批量处理
python scripts/batch_process.py
```

## 主要功能模块

### 1. 对比度增强 (`scripts/contrast_enhancement.py`)
- CLAHE增强
- 直方图均衡化
- Gamma校正
- 综合增强

### 2. 暗场校正 (`scripts/dark_field_correction.py`)
- 暗场数据处理
- 暗场校正应用

### 3. 材料分割 (`scripts/material_segmentation.py`)
- 基于密度的分割
- 基于颜色的分割
- K-means聚类

### 4. 双能成像处理 (`scripts/dual_energy_processing.py`)
- 双能减影
- 材料分解
- 多尺度增强

## 数据说明

- **叠层效果20-50kv**: 不同电压下的叠层效果数据
- **旋转30-35kV**: 旋转角度数据
- **1.22**: 暗场数据（用于背景校正）

## 输出说明

所有处理结果保存在 `outputs/` 目录下，按处理类型分类：
- `output_contrast_enhanced/`: 对比度增强结果
- `output_dark_field/`: 暗场处理结果
- `output_material_based/`: 材料分割结果
- 等等...

## 注意事项

1. **路径引用**: 脚本中的路径已更新，使用相对路径引用 `data/` 目录
2. **输出目录**: 所有输出保存在 `outputs/` 目录
3. **文档**: 所有文档在 `docs/` 目录

## 更新日志

- 2024-01-XX: 项目结构整理完成
  - 数据文件夹移动到 `data/`
  - 脚本文件夹移动到 `scripts/`
  - 输出文件夹移动到 `outputs/`
  - 文档文件夹移动到 `docs/`
