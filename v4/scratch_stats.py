import glob
import json

files = glob.glob('results/traces/v4_k5_prm_off_q*.json')
correct = 0
latencies = []

for f in files:
    with open(f, encoding='utf-8') as file:
        try:
            data = json.loads(file.read())
            if data.get('correct'):
                correct += 1
            if 'latency_seconds' in data:
                latencies.append(data['latency_seconds'])
        except Exception:
            pass

total = len(files)
if total > 0:
    acc = correct / total * 100
    avg_lat = sum(latencies) / len(latencies) if latencies else 0
    print(f"Total Evaluated: {total}/500")
    print(f"Current Accuracy: {acc:.2f}% ({correct}/{total})")
    print(f"Average Latency: {avg_lat:.2f}s")
else:
    print("No files found.")
