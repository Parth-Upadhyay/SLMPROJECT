import json
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parent))
from v4_evaluate import check_correctness

traces = list((Path(__file__).resolve().parent / 'results' / 'traces').glob('v4_k3_prm_off_q*.json'))
c = 0
for f in traces:
    data = json.loads(f.read_text())
    ans = data['boxed_answers'][0] if data['boxed_answers'] else ''
    if check_correctness(data['ground_truth'], ans):
        c += 1

print(f"phi-4 mini 0-shot accuracy (k=1): {c}/{len(traces)} ({c/len(traces)*100:.2f}%)")
