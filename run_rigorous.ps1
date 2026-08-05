$ErrorActionPreference = "Stop"

$Dataset = "math500"
$Samples = 200
$CalSplit = 50
$OutputDir = "results/math500_rigorous"
$TraceDir = "$OutputDir/traces"
$BestThresholdFile = "$OutputDir/best_threshold.txt"

Write-Host "=========================================================="
Write-Host "  RIGOROUS PCSE CALIBRATION PIPELINE (LOCAL / OLLAMA)"
Write-Host "=========================================================="

Write-Host "`n[PHASE 1] Collecting traces without PCSE interference..."
python V3/run_v3_evaluation.py `
    --datasets $Dataset `
    --samples $Samples `
    --provider ollama `
    --allow-synthetic `
    --output-dir $OutputDir `
    --stages "Council + Checkpoints + Memory + PRM + Health Monitor"

Write-Host "`n[PHASE 2] Calibrating PCSE thresholds on the first $CalSplit samples..."
python scripts/calibrate_pcse.py `
    --cal-split $CalSplit `
    --traces-dir $TraceDir `
    --save-threshold $BestThresholdFile

if (!(Test-Path $BestThresholdFile)) {
    Write-Error "Failed to generate threshold file."
    exit 1
}

$BestThreshold = Get-Content $BestThresholdFile
Write-Host "-> Extracted Optimal Threshold: $BestThreshold"

Write-Host "`n[PHASE 3] Running PCSE stages using the new threshold..."
python V3/run_v3_evaluation.py `
    --datasets $Dataset `
    --samples $Samples `
    --provider ollama `
    --allow-synthetic `
    --output-dir $OutputDir `
    --pcse-threshold $BestThreshold `
    --stages "Council + Checkpoints + Memory + PRM + Health Monitor + PCSE" "Council + Checkpoints + Memory + PRM + Health Monitor + PCSE + Runtime Verifier + Controller"

Write-Host "`n=========================================================="
Write-Host "  PIPELINE COMPLETE!"
Write-Host "  Accuracy across stages (0-50 = Calibration, 50-200 = Eval)"
Write-Host "=========================================================="
