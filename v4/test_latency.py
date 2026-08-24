import time
import sys
import io
from v4_solver import V4Solver

try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')
except Exception:
    pass

def test_latency():
    solver = V4Solver()
    q = "Solve for x: 2x + 3 = 7."
    start = time.time()
    res = solver.solve_with_adaptive_verification(q, threshold=0.5, max_retries=0)
    end = time.time()
    print(f"Latency: {end - start:.2f}s")
    print(f"Answer: {res['answer']}")

if __name__ == "__main__":
    test_latency()
