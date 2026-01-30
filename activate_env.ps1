# 激活虚拟环境的PowerShell脚本
& ".\venv\Scripts\Activate.ps1"
Write-Host "虚拟环境已激活！" -ForegroundColor Green
Write-Host "现在可以使用以下命令：" -ForegroundColor Yellow
Write-Host "  python quick_test.py        - 快速测试" -ForegroundColor Cyan
Write-Host "  python batch_process.py     - 批量处理所有图像" -ForegroundColor Cyan
Write-Host ""
Write-Host "退出虚拟环境请输入: deactivate" -ForegroundColor Gray
