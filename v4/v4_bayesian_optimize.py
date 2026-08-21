import json
from pathlib import Path
from skopt import gp_minimize
from skopt.space import Real
import matplotlib.pyplot as plt
from v4_evaluate import evaluate_v4

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

class BayesianThresholdOptimizer:
    """
    Find optimal threshold using Bayesian Optimization
    
    Instead of testing all 20 thresholds (grid search), use Gaussian Process
    to intelligently pick which thresholds to test. Converges in 8 iterations
    instead of 20.
    
    Algorithm:
    1. Test threshold_1 (random): accuracy = 80%
    2. Test threshold_2 (random): accuracy = 82%
    3. Test threshold_3 (random): accuracy = 79%
    4. Gaussian Process learns: "accuracy peaks around 0.5"
    5. Test threshold_4 (near 0.5): accuracy = 84%
    6. Test threshold_5 (near 0.5): accuracy = 85%
    7. Test threshold_6 (near 0.5): accuracy = 83%
    8. Test threshold_7 (near 0.5): accuracy = 82%
    
    Result: Found best threshold with only 8 tests instead of 20!
    """
    
    def __init__(self, validation_samples: int = 40):
        self.validation_samples = validation_samples
        self.iterations = []
        self.escalation_checks = {}
    
    def objective(self, threshold_list):
        """
        Objective function for Bayesian optimizer
        
        Input: threshold_list (list with 1 element: [0.45])
        Output: negative accuracy (negative because gp_minimize minimizes)
        
        Process:
        1. Extract threshold from list
        2. Run evaluate_v4 with this threshold
        3. Record all metrics
        4. Check safety constraints
        5. Return negative accuracy (to maximize)
        """
        threshold = threshold_list[0]
        
        print(f"\n{'='*60}")
        print(f"[Bayes] Iteration {len(self.iterations) + 1}")
        print(f"[Bayes] Testing threshold: {threshold:.4f}")
        print(f"[Bayes] Validation samples: {self.validation_samples}")
        print(f"{'='*60}")
        
        # Run evaluation
        results = evaluate_v4(
            num_samples=self.validation_samples,
            threshold=threshold,
            test_name=f"bayes_opt_{threshold:.4f}"
        )
        
        accuracy = results["metrics"]["accuracy_percent"]
        latency = results["metrics"]["avg_latency_seconds"]
        escalation = results["metrics"]["escalation_rate_percent"]
        retry_success = results["metrics"]["retry_success_rate_percent"]
        escalation_count = results["metrics"]["escalation_count"]
        
        # Safety checks
        escalation_check = 5 < escalation < 50
        retry_check = retry_success > 30 if escalation_count > 0 else True
        
        self.escalation_checks[f"{threshold:.4f}"] = {
            "accuracy": accuracy,
            "latency": latency,
            "escalation_rate": escalation,
            "escalation_count": escalation_count,
            "retry_success": retry_success,
            "escalation_check_passed": escalation_check,
            "retry_check_passed": retry_check
        }
        
        # Store iteration
        self.iterations.append({
            "iteration": len(self.iterations) + 1,
            "threshold": threshold,
            "accuracy": accuracy,
            "latency": latency,
            "escalation_rate": escalation,
            "retry_success": retry_success
        })
        
        print(f"\n[Bayes] Results for threshold {threshold:.4f}:")
        print(f"[Bayes]   Accuracy: {accuracy:.2f}%")
        print(f"[Bayes]   Latency: {latency:.2f}s")
        print(f"[Bayes]   Escalation: {escalation:.2f}%")
        print(f"[Bayes]   Retry Success: {retry_success:.2f}%")
        print(f"[Bayes]   Safety: Escalation {'✅' if escalation_check else '⚠️'}, Retry {'✅' if retry_check else '⚠️'}\n")
        
        # Return negative accuracy (gp_minimize minimizes)
        return -accuracy
    
    def optimize(self):
        """
        Run Bayesian optimization
        
        1. Define search space: [0.2, 0.9]
        2. Run gp_minimize with 8 iterations
        3. Return best threshold and its accuracy
        """
        
        print(f"\n{'='*60}")
        print(f"BAYESIAN THRESHOLD OPTIMIZATION")
        print(f"{'='*60}")
        print(f"Search space: [0.2, 0.9]")
        print(f"Total iterations: 8")
        print(f"Samples per iteration: {self.validation_samples}")
        print(f"Strategy: Gaussian Process (intelligent search)")
        print(f"{'='*60}\n")
        
        result = gp_minimize(
            func=self.objective,
            dimensions=[Real(0.2, 0.9, name='threshold')],
            n_calls=8,  # 8 total function evaluations
            random_state=42,
            verbose=1,
            n_initial_points=3  # First 3 are random, last 5 are Bayesian
        )
        
        optimal_threshold = result.x[0]
        best_accuracy = -result.fun
        
        print(f"\n{'='*60}")
        print(f"BAYESIAN OPTIMIZATION COMPLETE")
        print(f"{'='*60}")
        print(f"🎯 Optimal threshold found: {optimal_threshold:.4f}")
        print(f"   Best accuracy: {best_accuracy:.2f}%")
        print(f"   (Found after {len(self.iterations)} iterations)")
        print(f"{'='*60}\n")
        
        return optimal_threshold, best_accuracy
    
    def plot_convergence(self, output_path: str = "results/bayesian_convergence.png"):
        """
        Plot how accuracy improves over iterations
        
        X-axis: Iteration number
        Y-axis: Accuracy %
        Shows how Bayesian optimization converges to best threshold
        """
        
        if not self.iterations:
            print("WARNING: No iterations to plot")
            return
        
        iterations_nums = [i["iteration"] for i in self.iterations]
        accuracies = [i["accuracy"] for i in self.iterations]
        thresholds = [i["threshold"] for i in self.iterations]
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
        
        # Plot 1: Accuracy vs Iteration
        ax1.plot(iterations_nums, accuracies, 'b-o', linewidth=2, markersize=8)
        ax1.set_xlabel("Iteration", fontsize=12)
        ax1.set_ylabel("Accuracy (%)", fontsize=12)
        ax1.set_title("Bayesian Optimization: Accuracy Convergence", fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim([min(accuracies) - 2, max(accuracies) + 2])
        
        # Mark best
        best_idx = max(range(len(accuracies)), key=lambda i: accuracies[i])
        ax1.plot(best_idx + 1, accuracies[best_idx], 'r*', markersize=20)
        ax1.annotate(
            f"Best: {accuracies[best_idx]:.2f}%\nThreshold={thresholds[best_idx]:.3f}",
            xy=(best_idx + 1, accuracies[best_idx]),
            xytext=(10, 10),
            textcoords='offset points',
            fontsize=10,
            bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7)
        )
        
        # Plot 2: Threshold values tested
        ax2.plot(iterations_nums, thresholds, 'g-s', linewidth=2, markersize=8)
        ax2.set_xlabel("Iteration", fontsize=12)
        ax2.set_ylabel("Threshold Tested", fontsize=12)
        ax2.set_title("Bayesian Optimization: Threshold Exploration", fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.axhline(y=thresholds[best_idx], color='r', linestyle='--', label=f'Best threshold={thresholds[best_idx]:.3f}')
        ax2.legend()
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        print(f"✓ Plot saved: {output_path}\n")
    
    def save_results(self, optimal_threshold: float):
        """
        Save all optimization results to JSON
        
        Output structure:
        {
          "method": "Bayesian Optimization (Gaussian Process)",
          "optimal_threshold": 0.5234,
          "total_iterations": 8,
          "all_iterations": [
            {
              "iteration": 1,
              "threshold": 0.3541,
              "accuracy": 81.25,
              ...
            },
            ...
          ],
          "safety_checks": { ... }
        }
        """
        
        output = {
            "method": "Bayesian Optimization (Gaussian Process)",
            "search_space": [0.2, 0.9],
            "optimal_threshold": optimal_threshold,
            "total_iterations": len(self.iterations),
            "validation_samples_per_iteration": self.validation_samples,
            "all_iterations": self.iterations,
            "safety_checks_per_threshold": self.escalation_checks
        }
        
        output_path = Path("results/bayes_opt_results.json")
        with open(output_path, "w") as f:
            json.dump(output, f, indent=2)
        
        print(f"✓ Results saved: {output_path}\n")
        return optimal_threshold

if __name__ == "__main__":
    print("\n" + "="*60)
    print("V4 BAYESIAN THRESHOLD OPTIMIZATION")
    print("="*60 + "\n")
    
    optimizer = BayesianThresholdOptimizer(validation_samples=40)
    
    # Stage 1: Run Bayesian optimization
    optimal_threshold, best_accuracy = optimizer.optimize()
    
    # Stage 2: Create visualization
    optimizer.plot_convergence()
    
    # Stage 3: Save results
    optimizer.save_results(optimal_threshold)
    
    print("\n" + "="*60)
    print("✅ BAYESIAN OPTIMIZATION COMPLETE")
    print("="*60)
    print(f"\nOptimal threshold: {optimal_threshold:.4f}")
    print(f"Best accuracy: {best_accuracy:.2f}%")
    print(f"\nNext step: Run final validation")
    print(f"Command: python v4_final_run.py {optimal_threshold:.4f}")
    print("\n" + "="*60 + "\n")
