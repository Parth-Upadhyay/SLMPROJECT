import json
import os
import glob
import statistics
import sys
try:
    from scipy import stats
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "scipy"])
    from scipy import stats

def analyze():
    latest = max(glob.glob('results/eval_results_50_samples_checkpointed_*.json'), key=os.path.getctime)
    with open(latest, 'r', encoding='utf-8') as f:
        data = json.load(f)

    report = []
    
    for name, samples in data.items():
        if not samples:
            continue
            
        u_acc_list = [s['unmanaged'].get('judge_score', 0) for s in samples]
        m_acc_list = [s['managed']['judge_score'] for s in samples]
        
        u_lat_list = [s['unmanaged'].get('latency', 0) for s in samples]
        m_lat_list = [s['managed']['latency'] for s in samples]
        
        u_acc = sum(u_acc_list) / len(samples) * 100
        m_acc = sum(m_acc_list) / len(samples) * 100
        
        u_lat = statistics.mean(u_lat_list)
        m_lat = statistics.mean(m_lat_list)
        
        u_asi_fin = samples[-1]['unmanaged'].get('ASI', 0)
        m_asi_fin = samples[-1]['managed']['ASI']
        
        # Calculate p-values
        # Two-sided T-test for independent samples
        t_stat_acc, p_val_acc = stats.ttest_ind(u_acc_list, m_acc_list)
        t_stat_lat, p_val_lat = stats.ttest_ind(u_lat_list, m_lat_list)
        
        report.append(f"| {name} | {u_acc:.1f}% | {m_acc:.1f}% | {p_val_acc:.4f} | {u_lat:.1f}s | {m_lat:.1f}s | {p_val_lat:.4f} | {u_asi_fin:.1f} | {m_asi_fin:.1f} |")

    print("| Dataset | Unmanaged Acc | Managed Acc | P-Value (Acc) | Unm Latency | Man Latency | P-Value (Lat) | Unm Final ASI | Man Final ASI |")
    print("|---|---|---|---|---|---|---|---|---|")
    print('\n'.join(report))

if __name__ == "__main__":
    analyze()
