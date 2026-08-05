#!/bin/bash
echo "Starting V3 Evaluation on Colab using HuggingFace provider..."

# By default, save to Google Drive so results persist when the runtime disconnects
OUTPUT_DIR=${1:-"/content/drive/MyDrive/slmdrift_results/math500_custom"}
echo "Results will be saved to: $OUTPUT_DIR"

# Run the evaluation with the requested parameters (Backwards order, without Single SLM)
python run_v3_evaluation.py \
    --datasets math500 \
    --samples 200 \
    --provider huggingface \
    --output-dir "$OUTPUT_DIR" \
    --stages "Council + Checkpoints + Memory + PRM + Health Monitor + PCSE + Runtime Verifier + Controller" "Council + Checkpoints + Memory + PRM + Health Monitor + PCSE" "Council + Checkpoints + Memory + PRM" "Council V3 (Council Only)"

echo "Evaluation run complete! Traces and tables are saved in $OUTPUT_DIR"
