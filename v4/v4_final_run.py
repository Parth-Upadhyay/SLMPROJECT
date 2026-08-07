import json
import sys
from pathlib import Path
from v4_evaluate import evaluate_v4

def main():
    """
    Final validation stage
    
    1. Load optimal threshold from previous Bayesian optimization
    2. Run evaluation on full 250 test samples
    3. Save detailed results
    4. Print final statistics
    """
    
    print("\n" + "="*60)
    print("V4 FINAL VALIDATION")
    print("="*60 + "\n")
    
    # Load optimal threshold
    print("[FinalRun] Loading optimal threshold...")
    
    if len(sys.argv) > 1:
        # Threshold provided as command-line argument
        optimal_threshold = float(sys.argv[1])
        print(f"[FinalRun] Using threshold from argument: {optimal_threshold:.4f}")
    else:
        # Load from bayes_opt_results.json
        try:
            opt_file = Path("results/bayes_opt_results.json")
            if not opt_file.exists():
                print(f"ERROR: results/bayes_opt_results.json not found!")
                print(f"Run Bayesian optimization first: python v4_bayesian_optimize.py")
                sys.exit(1)
            
            with open(opt_file) as f:
                opt_data = json.load(f)
            
            optimal_threshold = opt_data["optimal_threshold"]
            print(f"[FinalRun] Loaded from results/bayes_opt_results.json: {optimal_threshold:.4f}")
        except Exception as e:
            print(f"ERROR: Could not load optimal threshold: {e}")
            sys.exit(1)
    
    print(f"[FinalRun] ✓ Optimal threshold: {optimal_threshold:.4f}\n")
    
    # Run final evaluation
    print(f"[FinalRun] Starting evaluation on 250 samples...")
    print(f"[FinalRun] This will take ~3-4 hours...\n")
    
    results = evaluate_v4(
        num_samples=250,
        threshold=optimal_threshold,
        test_name="final_v4_optimal"
    )
    
    # Save results
    print(f"[FinalRun] Saving results...")
    
    results_path = Path("results/results_250_samples.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    
    # Save optimal config
    config_path = Path("results/optimal_config.json")
    with open(config_path, "w") as f:
        json.dump(results["config"], f, indent=2)
        
    print(f"\n============================================================")
    print(f"FINAL RESULTS (250 SAMPLES)")
    print(f"============================================================")
    print(f"✅ Accuracy: {results['metrics']['accuracy_percent']:.2f}%")
    print(f"⏱️  Avg Latency: {results['metrics']['avg_latency_seconds']:.2f}s")
    print(f"🔄 Escalation Rate: {results['metrics']['escalation_rate_percent']:.2f}%")
    print(f"✨ Retry Success: {results['metrics']['retry_success_rate_percent']:.2f}%")
    print(f"📊 Total Escalations: {results['metrics']['escalation_count']}")
    print(f"✔️  Retries That Helped: {results['metrics']['retry_helps_count']}")
    print(f"\n📝 Results: {results_path.name}")
    print(f"⚙️  Config: {config_path.name}")
    
if __name__ == "__main__":
    main()
