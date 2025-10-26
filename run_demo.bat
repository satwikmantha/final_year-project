@echo off
REM Demo Script for Spatial-Temporal Attack Forecasting Pipeline
REM This script runs the complete pipeline and generates sample outputs

echo ============================================================
echo SPATIAL-TEMPORAL ATTACK FORECASTING PIPELINE DEMO
echo ============================================================

REM Check if Python is available
python --version >nul 2>&1
if errorlevel 1 (
    echo Error: Python is not installed or not in PATH
    exit /b 1
)

REM Check if required packages are installed
echo Checking dependencies...
python -c "import pandas, numpy, sklearn, xgboost, lightgbm, statsmodels" >nul 2>&1
if errorlevel 1 (
    echo Installing required packages...
    pip install -r requirements.txt
)

REM Create artifacts directory
if not exist artifacts mkdir artifacts

REM Run the demo
echo Starting demo pipeline...
python demo.py

REM Check if demo completed successfully
if errorlevel 1 (
    echo Demo failed. Check the error messages above.
    exit /b 1
)

echo.
echo ============================================================
echo DEMO COMPLETED SUCCESSFULLY!
echo ============================================================
echo.
echo Generated files:
dir artifacts
echo.
echo To view results:
echo   - Predictions: type artifacts\model_predictions.csv
echo   - Evaluation: type artifacts\evaluation_report.yaml
echo   - Inference: type artifacts\inference_report.yaml
echo.
echo To run with your own data:
echo   python main_pipeline.py --input-file your_data.csv --target-date 2025-02-01
echo.
echo To run inference only:
echo   python main_pipeline.py --target-date 2025-02-01 --inference-only

