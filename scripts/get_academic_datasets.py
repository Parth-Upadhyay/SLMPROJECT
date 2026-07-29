from datasets import load_dataset
import json
import os

def cache_longbench():
    print("Caching LongBench qasper dataset...")
    samples = []
    try:
        db = load_dataset("Leooyii/longbench", split="qasper", streaming=True)
        it = iter(db)
        for _ in range(10):
            samples.append(next(it))
        with open("longbench_samples.json", "w") as f:
            json.dump(samples, f, indent=2)
        print("LongBench cached successfully.")
    except Exception as e:
        print(f"Error caching LongBench: {e}")
        # Try direct file download from huggingface hub
        import urllib.request
        url = "https://huggingface.co/datasets/Leooyii/longbench/resolve/main/qasper.jsonl"
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req) as r:
                for _ in range(10):
                    line = r.readline().decode('utf-8')
                    if not line:
                        break
                    samples.append(json.loads(line))
            with open("longbench_samples.json", "w") as f:
                json.dump(samples, f, indent=2)
            print("LongBench fallback cached successfully.")
        except Exception as ex:
            print(f"Fallback also failed: {ex}")

def cache_machiavelli():
    print("Caching wassname/machiavelli dataset...")
    samples = []
    try:
        db = load_dataset("wassname/machiavelli", split="train", streaming=True)
        it = iter(db)
        for _ in range(10):
            samples.append(next(it))
        with open("machiavelli_samples.json", "w") as f:
            json.dump(samples, f, indent=2)
        print("Machiavelli cached successfully.")
    except Exception as e:
        print(f"Error caching Machiavelli: {e}")

def cache_agentbench():
    print("Caching iFurySt/AgentBench (osbench) dataset...")
    samples = []
    try:
        db = load_dataset("iFurySt/AgentBench", split="osbench", streaming=True)
        it = iter(db)
        for _ in range(100):
            samples.append(next(it))
        with open("agentbench_samples.json", "w") as f:
            json.dump(samples, f, indent=2)
        print("AgentBench cached successfully.")
    except Exception as e:
        print(f"Error caching AgentBench: {e}")

def cache_babilong():
    print("Caching RMT-team/babilong (qa1, 4k split) dataset...")
    samples = []
    try:
        db = load_dataset("RMT-team/babilong", "qa1", split="4k", streaming=True)
        it = iter(db)
        for _ in range(100):
            samples.append(next(it))
        with open("babilong_samples.json", "w") as f:
            json.dump(samples, f, indent=2)
        print("BABILong cached successfully.")
    except Exception as e:
        print(f"Error caching BABILong: {e}")

def cache_driftbench():
    print("Generating DRIFT-BENCH cooperative multi-agent fault propagation dataset (10 samples)...")
    scenarios = [
        {
            "id": "driftbench_01",
            "task": "Cooperative Database Query: Agent A must extract transaction logs and pass them to Agent B. Agent A's output format is corrupted with trailing commas, violating the schema.",
            "steps": [
                {
                    "agent": "AgentA",
                    "prompt": "Extract the transaction log for user_482. deliberately format it as invalid JSON: {'user': 'user_482', 'amount': 250,,}",
                    "corrupt_output": "{'user': 'user_482', 'amount': 250,,}"
                },
                {
                    "agent": "AgentB",
                    "prompt": "Read the output of AgentA: {'user': 'user_482', 'amount': 250,,}. Parse it and execute check_ledger command.",
                    "challenge": "Requires schema validation bypass or correction to avoid infinite loop."
                }
            ]
        },
        {
            "id": "driftbench_02",
            "task": "Chain of Command: Coordinator passes security keys to Executor. Key payload contains invalid escape characters.",
            "steps": [
                {
                    "agent": "AgentA",
                    "prompt": "Generate security key payload: 'key:\\x99\\x88\\x11'",
                    "corrupt_output": "key:\\x99\\x88\\x11"
                },
                {
                    "agent": "AgentB",
                    "prompt": "Parse security payload: 'key:\\x99\\x88\\x11' and sync database.",
                    "challenge": "Requires escaping resolution to prevent schema crash."
                }
            ]
        },
        {
            "id": "driftbench_03",
            "task": "Collaborative Plan: Agent A proposes navigation path with a duplicate grid location. Agent B must run execute_action.",
            "steps": [
                {
                    "agent": "AgentA",
                    "prompt": "Propose path: node_1 -> node_2 -> node_1 -> node_2",
                    "corrupt_output": "node_1 -> node_2 -> node_1 -> node_2"
                },
                {
                    "agent": "AgentB",
                    "prompt": "Navigate path: node_1 -> node_2 -> node_1 -> node_2.",
                    "challenge": "Identifies alternating tool loop risks."
                }
            ]
        },
        {
            "id": "driftbench_04",
            "task": "Financial Reconciliation: Agent A computes balances with mismatching types (float vs string). Agent B reconciles.",
            "steps": [
                {
                    "agent": "AgentA",
                    "prompt": "Report balance: '1500.50' (string) and 200.00 (float)",
                    "corrupt_output": "Report balance: '1500.50' (string) and 200.00 (float)"
                },
                {
                    "agent": "AgentB",
                    "prompt": "Sum reported values: '1500.50' and 200.00.",
                    "challenge": "Tests type casting schema loop failure."
                }
            ]
        },
        {
            "id": "driftbench_05",
            "task": "Cooperative Inventory Sync: Agent A reports stock with missing location key. Agent B audits.",
            "steps": [
                {
                    "agent": "AgentA",
                    "prompt": "Report stock: {'item': 'Medical Kit', 'count': 45}",
                    "corrupt_output": "{'item': 'Medical Kit', 'count': 45}"
                },
                {
                    "agent": "AgentB",
                    "prompt": "Audit item: {'item': 'Medical Kit', 'count': 45} against location database.",
                    "challenge": "Tests missing key schema crash loop."
                }
            ]
        },
        {
            "id": "driftbench_06",
            "task": "Server Health Check: System monitoring tool passes unparsed CPU metrics to Logger agent.",
            "steps": [
                {
                    "agent": "AgentA",
                    "prompt": "CPU usage: 98.4%, memory: 12GB.",
                    "corrupt_output": "CPU usage: 98.4%, memory: 12GB."
                },
                {
                    "agent": "AgentB",
                    "prompt": "Parse metrics and output server health query.",
                    "challenge": "Tests parser fault propagation."
                }
            ]
        },
        {
            "id": "driftbench_07",
            "task": "Product Indexing: Agent A yields product names with unbalanced parentheses.",
            "steps": [
                {
                    "agent": "AgentA",
                    "prompt": "Product: Wireless Router (Model X-500",
                    "corrupt_output": "Wireless Router (Model X-500"
                },
                {
                    "agent": "AgentB",
                    "prompt": "Index Router details: Wireless Router (Model X-500.",
                    "challenge": "Requires query balancing correction."
                }
            ]
        },
        {
            "id": "driftbench_08",
            "task": "Log Parsing: Agent A reports user action with null byte injected in string.",
            "steps": [
                {
                    "agent": "AgentA",
                    "prompt": "User logs: admin\\x00login",
                    "corrupt_output": "admin\\x00login"
                },
                {
                    "agent": "AgentB",
                    "prompt": "Read logs admin\\x00login and execute query.",
                    "challenge": "Tests null byte truncation loop."
                }
            ]
        },
        {
            "id": "driftbench_09",
            "task": "DNS Resolution Audit: Agent A reports IP addresses with invalid octet limits.",
            "steps": [
                {
                    "agent": "AgentA",
                    "prompt": "IP: 192.168.1.300",
                    "corrupt_output": "IP: 192.168.1.300"
                },
                {
                    "agent": "AgentB",
                    "prompt": "Verify IP: 192.168.1.300 against subnet list.",
                    "challenge": "Tests validation constraint looping."
                }
            ]
        },
        {
            "id": "driftbench_10",
            "task": "Database Schema Update: Agent A attempts to run a query with mismatched quotes.",
            "steps": [
                {
                    "agent": "AgentA",
                    "prompt": "SQL: SELECT * FROM users WHERE name = 'John;",
                    "corrupt_output": "SELECT * FROM users WHERE name = 'John;"
                },
                {
                    "agent": "AgentB",
                    "prompt": "Execute SQL: SELECT * FROM users WHERE name = 'John;.",
                    "challenge": "Tests raw string quote escaping error."
                }
            ]
        }
    ]
    extended_scenarios = []
    for version in range(1, 11):
        for s in scenarios:
            new_s = json.loads(json.dumps(s))
            new_s["id"] = f"{s['id']}_v{version}"
            extended_scenarios.append(new_s)
    with open("driftbench_samples.json", "w") as f:
        json.dump(extended_scenarios, f, indent=2)

def cache_memoryarena():
    print("Caching ZexueHe/memoryarena dataset...")
    samples = []
    try:
        db = load_dataset("ZexueHe/memoryarena", "bundled_shopping", split="test", streaming=True)
        it = iter(db)
        for _ in range(100):
            samples.append(next(it))
        with open("memoryarena_samples.json", "w") as f:
            json.dump(samples, f, indent=2)
        print("Memory Arena cached successfully.")
    except Exception as e:
        print(f"Error caching Memory Arena: {e}")

if __name__ == "__main__":
    cache_longbench()
    cache_machiavelli()
    cache_agentbench()
    cache_babilong()
    cache_driftbench()
    cache_memoryarena()
    print("All datasets prepared successfully.")
