@echo off
setlocal EnableExtensions
cd /d "%~dp0" || goto :failed

if not "%~2"=="" goto :usage
if not "%~1"=="" if /I not "%~1"=="--with-yolo" goto :usage

set "DATA_DIR=datasets\classification_dataset"
set "PYTHON="

if exist ".venv\Scripts\python.exe" (
    set "PYTHON=.venv\Scripts\python.exe"
) else (
    where py >nul 2>nul
    if not errorlevel 1 (
        set "PYTHON=py -3"
    ) else (
        where python >nul 2>nul
        if not errorlevel 1 set "PYTHON=python"
    )
)

if not defined PYTHON (
    echo Python 3 was not found. Install Python 3.11 or newer and try again.
    goto :failed
)

echo Using Python: %PYTHON%
call %PYTHON% --version
if errorlevel 1 goto :failed

set "CLASS_DATA_READY=1"
for %%C in (bird drone) do (
    if not exist "%DATA_DIR%\train\%%C" set "CLASS_DATA_READY=0"
    if not exist "%DATA_DIR%\test\%%C" set "CLASS_DATA_READY=0"
)
set "VALID_SPLIT_FOUND=0"
for %%S in (valid val validation) do (
    if exist "%DATA_DIR%\%%S\bird" if exist "%DATA_DIR%\%%S\drone" set "VALID_SPLIT_FOUND=1"
)
if not "%VALID_SPLIT_FOUND%"=="1" set "CLASS_DATA_READY=0"

if "%CLASS_DATA_READY%"=="1" (
    echo.
    echo Classification data found. Training and evaluating all four models.
    for %%M in (custom_cnn resnet50 efficientnet_b0 mobilenet_v3_small) do (
        echo.
        echo === Train %%M ===
        call %PYTHON% -m aerial_ai.train --data-dir "%DATA_DIR%" --model %%M
        if errorlevel 1 goto :failed

        echo === Evaluate %%M on the held-out test split ===
        call %PYTHON% -m aerial_ai.evaluate --checkpoint "artifacts\%%M\best.pt" --data-dir "%DATA_DIR%" --split test
        if errorlevel 1 goto :failed
    )
) else (
    echo.
    echo Classifier training skipped: expected train, valid/val/validation, and test folders with bird and drone subfolders under %DATA_DIR%.
    echo Add the classification dataset to run the four-model Precision, Recall, and F1 comparison.
)

if /I "%~1"=="--with-yolo" (
    echo.
    echo === Prepare the optional YOLO dataset ===
    call %PYTHON% prepare_yolo.py --data-dir . --class-names Bird drone
    if errorlevel 1 goto :failed

    echo === Train the optional YOLOv8 detector ===
    call %PYTHON% train_yolo.py --data data.yaml --epochs 50
    if errorlevel 1 goto :failed
)

echo.
echo === Build the shareable detection dashboard profile ===
call %PYTHON% -m aerial_ai.dataset_profile --data-dir . --output reports\dataset_profile.json
if errorlevel 1 goto :failed

echo.
echo === Build the model comparison report ===
call %PYTHON% compare_models.py --artifacts-dir artifacts --output reports\model_comparison.md
if errorlevel 1 goto :failed

echo.
echo === Start AeroScope Streamlit ===
call %PYTHON% -m streamlit run aerial_ai/streamlit_app.py
if errorlevel 1 goto :failed
exit /b 0

:usage
echo Usage: run_all.bat [--with-yolo]
echo The optional --with-yolo flag also prepares the local detector dataset and trains YOLOv8.
exit /b 2

:failed
echo.
echo The workflow could not continue. Review the error above and confirm dependencies and data are ready.
pause
exit /b 1
