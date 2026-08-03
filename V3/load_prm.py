import asyncio
import time
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import torch
import os

# Disable the security warning to force fallback if needed, but prioritize safetensors
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

MODEL_ID = "Skywork/Skywork-o1-Open-PRM-Qwen-2.5-1.5B"

def download_and_load_model():
    print("="*60)
    print(f"Downloading and Caching PRM: {MODEL_ID}")
    print("This may take several minutes depending on your internet connection.")
    print("="*60)
    
    start_time = time.time()
    
    # Download/Load Tokenizer
    print("\n[*] Loading Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    print("[+] Tokenizer loaded successfully.")

    # Download/Load Model weights
    print("\n[*] Loading Model Weights (This is the huge part)...")
    quantization_config = BitsAndBytesConfig(load_in_8bit=True)
    
    # Auto-detect best dtype
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=quantization_config,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        device_map="auto"
    )
    
    elapsed = time.time() - start_time
    print(f"\n[+] SUCCESS! Model downloaded and cached in {elapsed:.1f} seconds.")
    print("You can now safely run 'python run_v3_rre.py' and it will load instantly from cache!")

if __name__ == "__main__":
    download_and_load_model()
