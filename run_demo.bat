@echo off
REM ==== golfhead_tool demo: Excel -> JSON -> Toe view PNG + check report ====
cd /d "%~dp0"

echo.
echo [0] Install packages (first time only)
python -m pip install numpy scipy pillow openpyxl
if errorlevel 1 goto :err

echo.
echo [1] QUICK preview from the original Excel (about 1-2 min)
python -m golfhead.cli --excel examples\spec_original.xlsx --out out\quick --views toe --grid 0.5 --px-per-mm 8 --ss 1
if errorlevel 1 goto :err
start "" "out\quick\view_toe.png"
start "" "out\quick\check_report.md"
pause

echo.
echo [2] FULL quality, original Excel (about 5-6 min, ~4 GB RAM)
python -m golfhead.cli --excel examples\spec_original.xlsx --out out\original --views toe
if errorlevel 1 goto :err
start "" "out\original\view_toe.png"
pause

echo.
echo [3] Modified Excel (Loft 9, Lie 57, FB 114 ...)
python -m golfhead.cli --excel examples\spec_modified.xlsx --out out\modified --views toe
if errorlevel 1 goto :err
start "" "out\modified\view_toe.png"
pause

echo.
echo [4] Engineer revision: previous params.json + rev1_example.json
python -m golfhead.cli --pack out\original\params.json --override rev1_example.json --out out\rev1 --views toe
if errorlevel 1 goto :err
start "" "out\rev1\view_toe.png"
echo Done.
pause
exit /b 0

:err
echo.
echo *** ERROR - see the message above ***
pause
exit /b 1
