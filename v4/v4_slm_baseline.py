import sys
import io
from v4_evaluate import evaluate_v4

# Fix Windows unicode printing errors
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

def main():
    print("="*60)
    print("SLM BASELINE RUN (No Escalation)")
    print("="*60)
    print("Running 500 samples with threshold=-1.0 to ensure SLM-only execution.")
    
    evaluate_v4(
        num_samples=500,
        threshold=-1.0,  # Negative threshold guarantees no escalation
        test_name="slm_baseline_500"
    )

if __name__ == "__main__":
    main()
