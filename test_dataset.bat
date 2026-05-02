@echo off
chcp 65001 >nul
echo 开始测试 Oxford Pets 数据集...
echo.

python -m src.evaluate --dataset .\datasets\oxford_pets_test --top-k 5

if %errorlevel% neq 0 (
    echo.
    echo 测试失败，错误代码: %errorlevel%
    pause
    exit /b %errorlevel%
)

echo.
echo 测试完成！
echo 结果保存在 artifacts\results\ 目录
pause
