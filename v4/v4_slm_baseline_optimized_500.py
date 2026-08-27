import sys
import io
from v4_evaluate_optimized import evaluate_v4

# Fix Windows unicode printing errors
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')
except Exception:
    pass

def main():
    print("="*60)
    print("SLM OPTIMIZED PIPELINE (Phi-4-mini Self-Consistency k=3, N=500)")
    print("="*60)
    
    evaluate_v4(
        num_samples=500,
        k=3,
        seed=42,
        test_name="phi4_mini_n500_k3_optimized"
    )

if __name__ == "__main__":
    main()
