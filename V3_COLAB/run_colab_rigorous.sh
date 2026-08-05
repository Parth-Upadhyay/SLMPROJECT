#!/bin/bash
set -e

DATASET="math500"
SAMPLES=200
CAL_SPLIT=50
OUTPUT_DIR=${1:-"/content/drive/MyDrive/slmdrift_results/math500_rigorous"}
TRACE_DIR="$OUTPUT_DIR/traces"
BEST_THRESHOLD_FILE="$OUTPUT_DIR/best_threshold.txt"

echo "=========================================================="
echo "  RIGOROUS PCSE CALIBRATION PIPELINE (COLAB / HUGGINGFACE)"
echo "=========================================================="
echo "Output Directory: $OUTPUT_DIR"

echo -e "\n[PHASE 1] Collecting traces without PCSE interference..."
python run_v3_evaluation.py \
    --datasets $DATASET \
    --samples $SAMPLES \
    --provider huggingface \
    --output-dir "$OUTPUT_DIR" \
    --stages "Council + Checkpoints + Memory + PRM + Health Monitor"

echo -e "\n[PHASE 2] Calibrating PCSE thresholds on the first $CAL_SPLIT samples..."
python calibrate_pcse.py \
    --cal-split $CAL_SPLIT \
    --traces-dir "$TRACE_DIR" \
    --save-threshold "$BEST_THRESHOLD_FILE"

if [ ! -f "$BEST_THRESHOLD_FILE" ]; then
    echo "Failed to generate threshold file."
    exit 1
fi

BEST_THRESHOLD=$(cat "$BEST_THRESHOLD_FILE")
echo "-> Extracted Optimal Threshold: $BEST_THRESHOLD"

echo -e "\n[PHASE 3] Running PCSE stages using the new threshold..."
python run_v3_evaluation.py \
    --datasets $DATASET \
    --samples $SAMPLES \
    --provider huggingface \
    --output-dir "$OUTPUT_DIR" \
    --pcse-threshold $BEST_THRESHOLD \
    --stages "Council + Checkpoints + Memory + PRM + Health Monitor + PCSE" "Council + Checkpoints + Memory + PRM + Health Monitor + PCSE + Runtime Verifier + Controller"

echo -e "\n=========================================================="
echo "  PIPELINE COMPLETE!"
echo "  Accuracy across stages (0-50 = Calibration, 50-200 = Eval)"
echo "=========================================================="
