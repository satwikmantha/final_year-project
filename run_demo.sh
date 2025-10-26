#!/bin/bash

# Demo Script for Spatial-Temporal Attack Forecasting Pipeline
# This script runs the complete pipeline and generates sample outputs

echo "============================================================"
echo "SPATIAL-TEMPORAL ATTACK FORECASTING PIPELINE DEMO"
echo "============================================================"

# Check if Python is available
if ! command -v python &> /dev/null; then
    echo "Error: Python is not installed or not in PATH"
    exit 1
fi

# Check if required packages are installed
echo "Checking dependencies..."
python -c "import pandas, numpy, sklearn, xgboost, lightgbm, statsmodels" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "Installing required packages..."
    pip install -r requirements.txt
fi

# Create artifacts directory
mkdir -p artifacts

# Run the demo
echo "Starting demo pipeline..."
python demo.py

# Check if demo completed successfully
if [ $? -eq 0 ]; then
    echo ""
    echo "============================================================"
    echo "DEMO COMPLETED SUCCESSFULLY!"
    echo "============================================================"
    echo ""
    echo "Generated files:"
    ls -la artifacts/
    echo ""
    echo "To view results:"
    echo "  - Predictions: cat artifacts/model_predictions.csv"
    echo "  - Evaluation: cat artifacts/evaluation_report.yaml"
    echo "  - Inference: cat artifacts/inference_report.yaml"
    echo ""
    echo "To run with your own data:"
    echo "  python main_pipeline.py --input-file your_data.csv --target-date 2025-02-01"
    echo ""
    echo "To run inference only:"
    echo "  python main_pipeline.py --target-date 2025-02-01 --inference-only"
else
    echo "Demo failed. Check the error messages above."
    exit 1
fi

