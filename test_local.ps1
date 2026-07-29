python scripts/get_academic_datasets.py

# Start the MemoryArena API Server in the background
$EnvServerJob = Start-Job -ScriptBlock {
    Set-Location $using:PWD
    python MemoryArena/env/env_server.py
}

Write-Host "Waiting 15 seconds for MemoryArena server to initialize..."
Start-Sleep -Seconds 15

# Run the interactive test
Write-Host "Starting Interactive Evaluation..."
python scripts/run_memoryarena_interactive.py

# Clean up background server
Stop-Job $EnvServerJob
Remove-Job $EnvServerJob
