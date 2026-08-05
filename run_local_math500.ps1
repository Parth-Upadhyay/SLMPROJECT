$ErrorActionPreference = "Stop"

Write-Host "Starting V3 Evaluation locally using Ollama provider..."

# Run the evaluation with the requested parameters (Forward order, without Single SLM)
python V3/run_v3_evaluation.py `
    --datasets math500 `
    --samples 200 `
    --provider ollama `
    --allow-synthetic `
    --output-dir results/math500_custom `
    --stages "Council V3 (Council Only)" "Council + Checkpoints + Memory + PRM" "Council + Checkpoints + Memory + PRM + Health Monitor + PCSE" "Council + Checkpoints + Memory + PRM + Health Monitor + PCSE + Runtime Verifier + Controller"

Write-Host "Evaluation run complete!"
