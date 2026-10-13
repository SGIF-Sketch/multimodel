@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

echo ============================================================
echo 屏幕正上方摄像头 - 九宫格眼动数据采集
echo ============================================================
echo.
echo 采集前请确认：
echo   1. 摄像头固定在屏幕正上方，位置和角度不要再移动。
echo   2. 关闭多模态平台页面和其他占用摄像头的软件。
echo   3. 坐在正常使用距离，屏幕亮度和环境光保持稳定。
echo.
echo 程序启动后按空格开始；ESC 或 Q 会提前结束并保存已采数据。
echo.
pause

set "L2CS_JIT_ENABLED=1"
python "%~dp0code\region_gaze_test\screen_top_gaze_collector.py" --l2cs-device cuda --session-label top_camera
set "COLLECT_EXIT=%ERRORLEVEL%"

echo.
if "%COLLECT_EXIT%"=="0" (
  echo 采集完成，数据已保存到 data\eye_tracking\region_prompt\runs
) else (
  echo 采集程序退出，错误码：%COLLECT_EXIT%
  echo 如果提示摄像头被占用，请先关闭多模态平台后重试。
)
echo.
pause
exit /b %COLLECT_EXIT%
