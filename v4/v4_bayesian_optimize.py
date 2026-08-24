import json
from pathlib import Path
from skopt import gp_minimize
from skopt.space import Categorical
import matplotlib.pyplot as plt
from v4_evaluate import evaluate_v4

import sys
import io
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')
except Exception:
    pass

class BayesianKOptimizer:
    """
    Find optimal self-consistency k using Bayesian Optimization
    """
    
    def __init__(self, validation_samples: int = 40):
        self.validation_samples = validation_samples
        self.iterations = []
    
    def objective(self, params_list):
        k = params_list[0]
        
        print(f"\n{'='*60}")
        print(f"[Bayes] Iteration {len(self.iterations) + 1}")
        print(f"[Bayes] Testing k: {k}")
        print(f"[Bayes] Validation samples: {self.validation_samples}")
        print(f"{'='*60}")
        
        # Run evaluation
        results = evaluate_v4(
            num_samples=self.validation_samples,
            k=k,
            seed=42,
            test_name=f"bayes_opt_k{k}"
        )
        
        accuracy = results["metrics"]["accuracy_percent"]
        latency = results["metrics"]["avg_latency_seconds"]
        
        # Store iteration
        self.iterations.append({
            "iteration": len(self.iterations) + 1,
            "k": k,
            "accuracy": accuracy,
            "latency": latency,
        })
        
        print(f"\n[Bayes] Results for k {k}:")
        print(f"[Bayes]   Accuracy: {accuracy:.2f}%")
        print(f"[Bayes]   Latency: {latency:.2f}s\n")
        
        # Return negative accuracy (gp_minimize minimizes)
        return -accuracy
    
    def optimize(self):
        print(f"\n{'='*60}")
        print(f"BAYESIAN K OPTIMIZATION")
        print(f"{'='*60}")
        print(f"Search space: [3, 4, 6, 8]")
        print(f"Total iterations: 8")
        print(f"Samples per iteration: {self.validation_samples}")
        print(f"Strategy: Gaussian Process (intelligent search)")
        print(f"{'='*60}\n")
        
        result = gp_minimize(
            func=self.objective,
            dimensions=[Categorical([3, 4, 6, 8], name='k')],
            n_calls=8,  # 8 total function evaluations
            random_state=42,
            verbose=1,
            n_initial_points=3
        )
        
        optimal_k = result.x[0]
        best_accuracy = -result.fun
        
        print(f"\n{'='*60}")
        print(f"BAYESIAN OPTIMIZATION COMPLETE")
        print(f"{'='*60}")
        print(f"🎯 Optimal k found: {optimal_k}")
        print(f"   Best accuracy: {best_accuracy:.2f}%")
        print(f"   (Found after {len(self.iterations)} iterations)")
        print(f"{'='*60}\n")
        
        return optimal_k, best_accuracy
    
    def plot_convergence(self, output_path: str = "results/bayesian_convergence.png"):
        if not self.iterations:
            print("WARNING: No iterations to plot")
            return
        
        iterations_nums = [i["iteration"] for i in self.iterations]
        accuracies = [i["accuracy"] for i in self.iterations]
        k_values = [i["k"] for i in self.iterations]
        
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
            f"Best: {accuracies[best_idx]:.2f}%\nk={k_values[best_idx]}",
            xy=(best_idx + 1, accuracies[best_idx]),
            xytext=(10, 10),
            textcoords='offset points',
            fontsize=10,
            bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7)
        )
        
        # Plot 2: k values tested
        ax2.plot(iterations_nums, k_values, 'g-s', linewidth=2, markersize=8)
        ax2.set_xlabel("Iteration", fontsize=12)
        ax2.set_ylabel("k Tested", fontsize=12)
        ax2.set_title("Bayesian Optimization: k Exploration", fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.axhline(y=k_values[best_idx], color='r', linestyle='--', label=f'Best k={k_values[best_idx]}')
        ax2.legend()
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        print(f"✓ Plot saved: {output_path}\n")
    
    def save_results(self, optimal_k: int):
        output = {
            "method": "Bayesian Optimization (Gaussian Process)",
            "search_space": [3, 4, 6, 8],
            "optimal_k": optimal_k,
            "total_iterations": len(self.iterations),
            "validation_samples_per_iteration": self.validation_samples,
            "all_iterations": self.iterations
        }
        
        output_path = Path("results/bayes_opt_results.json")
        with open(output_path, "w") as f:
            json.dump(output, f, indent=2)
        
        print(f"✓ Results saved: {output_path}\n")
        return optimal_k

if __name__ == "__main__":
    print("\n" + "="*60)
    print("V4 BAYESIAN K OPTIMIZATION")
    print("="*60 + "\n")
    
    optimizer = BayesianKOptimizer(validation_samples=40)
    
    optimal_k, best_accuracy = optimizer.optimize()
    optimizer.plot_convergence()
    optimizer.save_results(optimal_k)
    
    print("\n" + "="*60)
    print("✅ BAYESIAN OPTIMIZATION COMPLETE")
    print("="*60)
    print(f"\nOptimal k: {optimal_k}")
    print(f"Best accuracy: {best_accuracy:.2f}%")
    print(f"\nNext step: Run final validation")
    print(f"Command: python v4_final_run.py {optimal_k}")
    print("\n" + "="*60 + "\n")
