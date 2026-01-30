@echo off
REM 激活虚拟环境的批处理脚本（Windows）
call venv\Scripts\activate.bat
echo 虚拟环境已激活！
echo 现在可以使用以下命令：
echo   python quick_test.py        - 快速测试
echo   python batch_process.py     - 批量处理所有图像
echo.
echo 退出虚拟环境请输入: deactivate
