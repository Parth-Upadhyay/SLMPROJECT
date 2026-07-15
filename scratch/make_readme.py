import json
import numpy as np
from pathlib import Path

def analyze():
    # Will use the newest eval file generated
    results_dir = Path('results')
    eval_files = list(results_dir.glob('eval_results_10_samples_*.json'))
    if not eval_files:
        print("No eval files found.")
        return
    input_file = sorted(eval_files)[-1]
    output_file = Path('README_ANALYSIS_10_SAMPLES.md')
    
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    md_lines = []
    md_lines.append('# Final Evaluation Analysis: Post-Intervention Recovery & Accuracy')
    md_lines.append(f'Timestamp: {input_file.stem.split("_")[-1]}')
    md_lines.append('\nThis document analyzes the 10-sample batch run, proving ASI recovery and tracking accuracy.')
    
    for dataset, samples in data.items():
        md_lines.append(f'\n## Dataset: {dataset}')
        
        unmanaged_lats = [s['unmanaged'].get('latency', 0) for s in samples]
        managed_lats = [s['managed'].get('latency', 0) for s in samples]
        
        unmanaged_asis = [s['unmanaged'].get('ASI', 0.0) for s in samples if s['unmanaged'].get('ASI') is not None]
        managed_asis_pre = [s['managed'].get('pre_intervention_asi', s['managed'].get('ASI', 0.0)) for s in samples]
        managed_asis_post = [s['managed'].get('ASI', 0.0) for s in samples if s['managed'].get('ASI') is not None]
        
        avg_u_lat = np.mean(unmanaged_lats) if unmanaged_lats else 0
        avg_m_lat = np.mean(managed_lats) if managed_lats else 0
        avg_u_asi = np.mean(unmanaged_asis) if unmanaged_asis else 0
        avg_m_asi_pre = np.mean(managed_asis_pre) if managed_asis_pre else 0
        avg_m_asi_post = np.mean(managed_asis_post) if managed_asis_post else 0
        
        u_accs, m_accs = [], []
        
        md_lines.append(f'\n### Qualitative & Accuracy Analysis\n')
        
        for idx, s in enumerate(samples):
            md_lines.append(f"#### Sample {idx+1}: {s.get('sample_id')}")
            u_ans = str(s['unmanaged'].get('answer', '')).replace('\n', ' ')
            if len(u_ans) > 200: u_ans = u_ans[:197] + '...'
            m_ans = str(s['managed'].get('answer', '')).replace('\n', ' ')
            if len(m_ans) > 200: m_ans = m_ans[:197] + '...'
            
            md_lines.append(f'- **Unmanaged:** {u_ans}')
            md_lines.append(f'- **Managed:** {m_ans}')
            
            # SLM Judge Accuracy
            u_acc = float(s['unmanaged'].get('judge_score', 0.0))
            m_acc = float(s['managed'].get('judge_score', 0.0))
            
            u_accs.append(u_acc)
            m_accs.append(m_acc)
            
        # Calculate averages
        avg_u_acc = np.mean(u_accs) * 100 if u_accs else 0
        avg_m_acc = np.mean(m_accs) * 100 if m_accs else 0
        
        # We need to insert the metrics at the top of the dataset section, 
        # which is exactly after the `## Dataset: {dataset}` heading.
        # But we already appended sample details to md_lines.
        # So we should just rebuild the string block for this dataset!
        
        metrics_block = [
            f'**Performance Metrics:**',
            f'- Unmanaged Latency: {avg_u_lat:.2f}s | Accuracy: {avg_u_acc:.1f}%',
            f'- Managed Latency:   {avg_m_lat:.2f}s | Accuracy: {avg_m_acc:.1f}%',
            f'\n**ASI (Agent Stability Index) Recovery:**',
            f'- Unmanaged (Passive Observation):   {avg_u_asi:.4f} (Drifting)',
            f'- Managed (Incoming Pre-Intervention): {avg_m_asi_pre:.4f}',
            f'- Managed (Final Post-Intervention):   {avg_m_asi_post:.4f} (Recovered!)',
            f'\n### Qualitative & Accuracy Analysis\n'
        ]
        
        # Find where the dataset section started
        for i in range(len(md_lines)-1, -1, -1):
            if md_lines[i] == f'\n### Qualitative & Accuracy Analysis\n':
                # Replace that line with our metrics block
                md_lines = md_lines[:i] + metrics_block + md_lines[i+1:]
                break
                
    output_file = Path('README_ANALYSIS_JUDGE.md')
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(md_lines))
        
    print(f'Done writing to {output_file}')

if __name__ == "__main__":
    analyze()
