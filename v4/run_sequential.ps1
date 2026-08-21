Write-Host "======================================"
Write-Host "STARTING BAYESIAN OPTIMIZATION"
Write-Host "======================================"
python -u v4_bayesian_optimize.py

Write-Host "======================================"
Write-Host "STARTING SLM BASELINE"
Write-Host "======================================"
python -u v4_slm_baseline.py

Write-Host "======================================"
Write-Host "ALL SEQUENTIAL RUNS COMPLETED"
Write-Host "======================================"
