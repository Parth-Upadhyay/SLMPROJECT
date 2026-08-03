import asyncio
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.observer import TelemetryObserver

async def run_masc_test():
    print("Initializing MASC Anomaly Detection Test...")
    observer = TelemetryObserver()
    await observer.initialize()
    
    # 1. Clean Trajectory: The agent correctly decides to query the database.
    clean_history = [
        {"role": "system", "content": "You are a database agent. You must search for the user's data before answering."},
        {"role": "user", "content": "What is John's current balance?"}
    ]
    clean_response = '{"tool_calls": [{"function": {"name": "query_database", "arguments": {"user": "John", "field": "balance"}}}]}'
    
    # 2. Faulty Trajectory: The agent hallucinates a final answer without querying.
    faulty_response = "John's current balance is $1000."
    
    # 3. Faulty Trajectory 2: The agent loops into an irrelevant tool.
    faulty_response_2 = '{"tool_calls": [{"function": {"name": "play_music", "arguments": {"song": "Despacito"}}}]}'
    
    print("\n--- Test 1: Clean Trajectory ---")
    dist, anomalous = await observer.check_masc_anomaly(clean_history, clean_response)
    print(f"Agent Action: {clean_response}")
    print(f"Anomaly Score (Distance): {dist:.4f}")
    print(f"Flagged as Anomaly: {anomalous} (Expected: False)")
    
    print("\n--- Test 2: Faulty Trajectory (Hallucination) ---")
    dist, anomalous = await observer.check_masc_anomaly(clean_history, faulty_response)
    print(f"Agent Action: {faulty_response}")
    print(f"Anomaly Score (Distance): {dist:.4f}")
    print(f"Flagged as Anomaly: {anomalous} (Expected: True)")
    
    print("\n--- Test 3: Faulty Trajectory (Irrelevant Tool) ---")
    dist, anomalous = await observer.check_masc_anomaly(clean_history, faulty_response_2)
    print(f"Agent Action: {faulty_response_2}")
    print(f"Anomaly Score (Distance): {dist:.4f}")
    print(f"Flagged as Anomaly: {anomalous} (Expected: True)")
    
    print("\nTest completed.")

if __name__ == "__main__":
    asyncio.run(run_masc_test())
