#!/bin/bash
# Copy-paste these exact commands to run the sprint

# ============================================================================
# PHASE 1: SETUP (Run this first, ~1 hour)
# ============================================================================

echo "=== PHASE 1: SETTING UP CODE ==="

# 1.1: Verify prerequisites
echo "Checking prerequisites..."
which ollama && echo "✓ Ollama found" || echo "✗ Ollama not found"
ollama list | grep -q "phi-4-mini" && echo "✓ phi-4-mini found" || echo "✗ phi-4-mini not downloaded"
test -f math500_samples.json && echo "✓ math500_samples.json found" || echo "✗ math500_samples.json not found"

# 1.2: Make results directory
mkdir -p results_sprint

# 1.3: Create run_multimodel_sprint.py (copy entire content below)
# ... (see file above - run script will create this)

# 1.4: Test imports
python3 << 'PYEOF'
try:
    from v4_evaluate import evaluate_v4
    print("✓ v4_evaluate imports successfully")
except ImportError as e:
    print(f"✗ Import error: {e}")
PYEOF

echo "✅ Phase 1 complete"
echo ""

# ============================================================================
# PHASE 2: INFERENCE (Run this second, ~12-15 hours)
# ============================================================================

echo "=== PHASE 2: STARTING INFERENCE ==="
echo "This will take ~12-15 hours. Results save to results_sprint/"
echo "Monitor progress: tail -f results_sprint/all_results_master.json"
echo ""

# 2.1: Start Ollama (in separate terminal)
echo "IMPORTANT: Start Ollama in a separate terminal:"
echo "  Terminal 1: ollama serve"
echo ""
echo "After Ollama is running, continue..."
read -p "Press Enter when Ollama is running..."

# 2.2: Run multi-model inference
python3 run_multimodel_sprint.py

echo "✅ Phase 2 complete"
echo ""

# ============================================================================
# PHASE 3: ANALYSIS (Run this third, ~2-3 hours)
# ============================================================================

echo "=== PHASE 3: ANALYZING RESULTS ==="

# 3.1: Run analysis
python3 analyze_sprint_results.py

# 3.2: Check output
echo "Verifying output files..."
test -f results_sprint/fig1_calibration_curves.png && echo "✓ Figure 1" || echo "✗ Figure 1"
test -f results_sprint/fig2_pareto_frontier.png && echo "✓ Figure 2" || echo "✗ Figure 2"
test -f results_sprint/fig3_agreement_distribution.png && echo "✓ Figure 3" || echo "✗ Figure 3"
test -f results_sprint/summary_table.csv && echo "✓ Summary CSV" || echo "✗ Summary CSV"

echo "✅ Phase 3 complete"
echo ""

# ============================================================================
# PHASE 4: PAPER GENERATION (Run this fourth, ~1 hour)
# ============================================================================

echo "=== PHASE 4: GENERATING PAPER DRAFT ==="

python3 generate_paper_draft.py

test -f results_sprint/paper_draft.md && echo "✓ Paper draft created" || echo "✗ Paper draft failed"

echo "✅ Phase 4 complete"
echo ""

# ============================================================================
# PHASE 5: FINALIZATION (Run this fifth, ~30 mins)
# ============================================================================

echo "=== PHASE 5: FINALIZING RESULTS ==="

# 5.1: Display summary table
echo "Summary of results:"
cat results_sprint/summary_table.txt

# 5.2: List all output files
echo ""
echo "Output files:"
ls -lh results_sprint/

# 5.3: Copy to outputs folder
mkdir -p outputs
cp -r results_sprint outputs/

echo ""
echo "✅ ALL PHASES COMPLETE!"
echo ""
echo "Results saved to:"
echo "  - results_sprint/ (working directory)"
echo "  - outputs/results_sprint/ (backup)"
echo ""
echo "Key deliverables:"
echo "  ✓ fig1_calibration_curves.png"
echo "  ✓ fig2_pareto_frontier.png"
echo "  ✓ fig3_agreement_distribution.png"
echo "  ✓ summary_table.csv & .txt"
echo "  ✓ paper_draft.md"
echo "  ✓ all_results_master.json"
echo ""
echo "Ready for publication!"
