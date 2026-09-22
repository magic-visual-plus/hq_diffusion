@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo 此步骤将在应用使用的 Python 环境安装 CUDA 12.8 版 PyTorch。
echo 适用于 NVIDIA 显卡，包括 RTX 50 系列。下载较大，请保持网络连接。
echo 请先关闭正在运行的工作台。
pause
if defined CONDA_PREFIX (
    "%CONDA_PREFIX%\python.exe" -m pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu128
) else if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu128
) else (
    echo 请先运行“安装界面依赖.bat”，准备应用环境。
    pause
    exit /b 1
)
if errorlevel 1 (
    echo 下载或安装失败，请保留上方错误信息。
) else (
    echo 安装完成。重启工作台，右上角应显示 CUDA 就绪。
    echo 如果仍提示不可用，请检查 NVIDIA 驱动，并确认启动时使用相同的 Python 环境。
)
pause
