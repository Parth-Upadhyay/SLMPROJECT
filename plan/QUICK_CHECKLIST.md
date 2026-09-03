# ⚡ QUICK CHECKLIST: 20-Hour Sprint

## PRE-SPRINT (30 mins)
- [ ] Verify Ollama running: `ollama list`
- [ ] Verify models downloaded: `phi-4-mini`, `phi-3-small`, `mistral:7b`
- [ ] Verify disk space: `df -h` (need 10GB)
- [ ] Verify math500_samples.json exists

## SPRINT PHASE 1: Setup Code (1 hour)
- [ ] **Step 1.1:** Update `v4_evaluate.py` - add `solver_name` parameter
  - [ ] Find: `def evaluate_v4(`
  - [ ] Add: `solver_name: str = "phi-4-mini:latest"` parameter
  - [ ] Find: `solver = V4Solver()`
  - [ ] Replace: `solver = V4Solver(solver_name=solver_name)`
  - [ ] Test: `python -c "from v4_evaluate import evaluate_v4; print('OK')"`

- [ ] **Step 1.2:** Create `run_multimodel_sprint.py` (copy from plan)
  - [ ] Test: `python -m py_compile run_multimodel_sprint.py`

- [ ] **Step 1.3:** Create `analyze_sprint_results.py` (copy from plan)
  - [ ] Test: `python -m py_compile analyze_sprint_results.py`

- [ ] **Step 1.4:** Create `generate_paper_draft.py` (copy from plan)
  - [ ] Test: `python -m py_compile generate_paper_draft.py`

## SPRINT PHASE 2: Inference (12-15 hours)
- [ ] **Step 2.1:** Start Ollama: `ollama serve` (Terminal 1)
- [ ] **Step 2.2:** Run inference: `python run_multimodel_sprint.py` (Terminal 2)
  - [ ] Monitor: Check `results_sprint/` folder growing with JSON files
  - [ ] **After 2 hours:** phi4_mini k=3 should show "✅ COMPLETE"
  - [ ] **After 4 hours:** phi4_mini k=5 should show "✅ COMPLETE"
  - [ ] **After 6 hours:** phi3_small should be in progress
  - [ ] **After 12+ hours:** All 6 experiments done

**Key checkpoint:** `results_sprint/all_results_master.json` should grow from 0 → ~6MB

## SPRINT PHASE 3: Analysis (2-3 hours)
- [ ] **Step 3.1:** Run analysis: `python analyze_sprint_results.py`
  - [ ] Verify output:
    - [ ] `results_sprint/fig1_calibration_curves.png` exists
    - [ ] `results_sprint/fig2_pareto_frontier.png` exists
    - [ ] `results_sprint/fig3_agreement_distribution.png` exists
    - [ ] `results_sprint/summary_table.csv` exists
    - [ ] `results_sprint/summary_table.txt` readable

- [ ] **Step 3.2:** Generate paper: `python generate_paper_draft.py`
  - [ ] Verify: `results_sprint/paper_draft.md` exists
  - [ ] Verify: Paper has Abstract, Introduction, Results sections

## SPRINT PHASE 4: Finalization (1 hour)
- [ ] **Step 4.1:** Verify all output files
  - [ ] `ls -lah results_sprint/` shows all 7 files
  - [ ] Total size: ~8-10 MB

- [ ] **Step 4.2:** Create README: `results_sprint/README.md`
  - [ ] Copy template from plan

- [ ] **Step 4.3:** Package results
  - [ ] `cp -r results_sprint ../outputs/`

## ✅ PUBLICATION READY
- [ ] All figures (3x PNG @ 300 DPI)
- [ ] All tables (CSV + TXT)
- [ ] Paper draft (markdown)
- [ ] Raw data (JSON)
- [ ] README with claims & evidence

---

## 🆘 If Something Breaks

| Error | Fix |
|-------|-----|
| `ModuleNotFoundError: No module named 'v4_solver'` | Make sure you're in correct directory: `cd /path/to/project` |
| `ConnectionRefusedError: [Errno 111]` | Ollama not running: `ollama serve` in Terminal 1 |
| `Model not found` | Download it: `ollama pull phi-3-small:latest` |
| `CUDA out of memory` | Reduce `NUM_QUESTIONS = 250` in script, run test |
| `KeyError: 'agreement_rate'` | Results not yet complete, wait longer or check v4_solver |

---

## 📞 CONTACT AGENT

**When to re-run code:**
1. If one model fails → re-run `python run_multimodel_sprint.py` (auto-resumes)
2. If analysis fails → re-run `python analyze_sprint_results.py` (re-generates figs)
3. If paper generation fails → re-run `python generate_paper_draft.py` (regenerates)

**Current progress:** Check folder size
```bash
du -sh results_sprint/
# Should grow: 0 → 1MB → 3MB → 6MB → 8MB
```

---

## 🎯 FINAL CHECKLIST

Before submitting:
- [ ] All 6 results in summary table
- [ ] All 3 figures render correctly
- [ ] Paper reads coherently
- [ ] No errors in `results_sprint/all_results_master.json`
- [ ] README explains findings
- [ ] Figures have captions explaining what they show

**If all checked:** ✅ READY FOR SUBMISSION

**If something missing:** Rerun relevant script (analysis, paper, etc.)
