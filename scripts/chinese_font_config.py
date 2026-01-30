"""
中文字体配置模块
解决matplotlib中文显示乱码问题
"""

import matplotlib.pyplot as plt
import matplotlib
import platform

def setup_chinese_font():
    """设置matplotlib中文字体"""
    system = platform.system()
    
    # 根据操作系统设置中文字体
    if system == 'Windows':
        # Windows系统常用中文字体
        font_list = ['Microsoft YaHei', 'SimHei', 'SimSun', 'KaiTi', 'FangSong']
    elif system == 'Darwin':  # macOS
        font_list = ['Arial Unicode MS', 'PingFang SC', 'Heiti SC', 'STHeiti']
    else:  # Linux
        font_list = ['WenQuanYi Micro Hei', 'WenQuanYi Zen Hei', 'Noto Sans CJK SC']
    
    # 尝试设置字体
    font_set = False
    for font_name in font_list:
        try:
            matplotlib.rcParams['font.sans-serif'] = [font_name] + matplotlib.rcParams['font.sans-serif']
            matplotlib.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
            font_set = True
            break
        except:
            continue
    
    # 如果都失败了，使用DejaVu Sans并警
    if not font_set:
        matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans']
        matplotlib.rcParams['axes.unicode_minus'] = False
        print("警告: 未找到中文字体，中文可能显示为方块")
    
    return font_set

# 自动设置
setup_chinese_font()
