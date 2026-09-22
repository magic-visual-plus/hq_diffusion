@echo off
chcp 65001 >nul
cd /d "%~dp0"
if defined CONDA_PREFIX (
    "%CONDA_PREFIX%\python.exe" -m pip install -e ".[ui]"
) else if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m pip install -e ".[ui]"
) else (
    python -m venv .venv
    if errorlevel 1 goto failed
    ".venv\Scripts\python.exe" -m pip install -e ".[ui]"
)
if errorlevel 1 goto failed
echo.
echo 安装成功。现在可以运行“启动工作台.bat”。
pause
exit /b 0
:failed
echo 安装未完成，请保留上面的错误信息。请确认已安装 Python 并能联网。
pause
exit /b 1
