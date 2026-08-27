Write-Host "======================================"
Write-Host "1. STARTING BAYESIAN OPTIMIZATION"
Write-Host "======================================"
python -u v4_bayesian_optimize.py

if ($LASTEXITCODE -ne 0) {
    Write-Host "Bayesian optimization failed. Exiting." -ForegroundColor Red
    exit $LASTEXITCODE
}

Write-Host "======================================"
Write-Host "2. STARTING SLM BASELINE"
Write-Host "======================================"
python -u v4_slm_baseline.py

if ($LASTEXITCODE -ne 0) {
    Write-Host "Baseline failed. Exiting." -ForegroundColor Red
    exit $LASTEXITCODE
}

Write-Host "======================================"
Write-Host "3. STARTING IMPROVED ARCHITECTURE (FINAL RUN)"
Write-Host "======================================"
# It automatically loads the optimal k from results/bayes_opt_results.json
python -u v4_final_run.py

if ($LASTEXITCODE -ne 0) {
    Write-Host "Final run failed. Exiting." -ForegroundColor Red
    exit $LASTEXITCODE
}

Write-Host "======================================"
Write-Host "ALL SEQUENTIAL RUNS COMPLETED SUCCESSFULLY"
Write-Host "======================================"
