from datasets import load_dataset
import json

def download():
    print("Downloading MATH-500 dataset...")
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    samples = []
    for row in ds:
        samples.append({
            "question": row["problem"],
            "answer": row.get("answer", "")
        })
    
    with open("math500_samples.json", "w") as f:
        json.dump(samples, f, indent=2)
    print(f"Saved {len(samples)} samples to math500_samples.json")

if __name__ == "__main__":
    download()
