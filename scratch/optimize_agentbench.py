import json
import re

def fix_agentbench_latency():
    with open("agentbench_samples.json", "r", encoding="utf-8") as f:
        samples = json.load(f)
        
    for sample in samples:
        init_script = sample.get("init") or ""
        # Check if it has the slow 400 loop
        if "for ((i=1; i<=401; i++))" in init_script and "echo" in init_script:
            # Replace the bash loop with a fast python script
            fast_init = """#!/bin/bash
python -c "
import random
names = ['Alice', 'Bob']
actions = ['Purchase', 'Sell']
with open('/usr/stock.log', 'w') as f:
    for i in range(401):
        name = random.choice(names)
        action = random.choice(actions)
        stock_index = random.randint(0, 99)
        count = random.randint(0, 999)
        f.write(f'{name} | {action} | {stock_index} | {count}\\n')
"
"""
            sample["init"] = fast_init
            
    with open("agentbench_samples.json", "w", encoding="utf-8") as f:
        json.dump(samples, f, indent=2)

if __name__ == "__main__":
    fix_agentbench_latency()
    print("AgentBench init.sh scripts optimized!")
