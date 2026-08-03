"""
Interactive CLI for V3 Council Orchestration Layer.

Supports real Ollama execution across heterogeneous models (Qwen, Phi, DeepSeek)
with automatic model resolution for pre-existing local models on your PC.

Usage:
  Default (Auto-detect installed Ollama models):
    python V3/run_council_demo.py

  Custom Model Names:
    python V3/run_council_demo.py --synthesizer-model qwen2.5:3b

  Dry-Run Mock Mode:
    python V3/run_council_demo.py --provider mock
"""

import argparse
import asyncio
import json
import os
import sys
import urllib.request
from typing import List, Optional

# Ensure repository root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from V3_COLAB.council import (
    CouncilConfig,
    CouncilPipeline,
    LLMProvider,
    MockLLMProvider,
    OllamaProvider,
    OpenAIProvider,
)


def get_installed_ollama_models(host: Optional[str] = None) -> List[str]:
    """Queries local Ollama REST API to retrieve list of installed models."""
    base_host = host or os.getenv("OLLAMA_HOST", "http://localhost:11434")
    try:
        url = f"{base_host.rstrip('/')}/api/tags"
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=2) as resp:
            data = json.loads(resp.read().decode())
            return [m["name"] for m in data.get("models", [])]
    except Exception:
        return []


def auto_resolve_model(requested: str, installed: List[str]) -> str:
    """Finds exact match or closest pre-existing model installed on the PC."""
    if not installed:
        return requested
    if requested in installed:
        return requested

    req_base = requested.split(":")[0].lower()

    # Search for model with matching prefix (e.g. qwen, phi, deepseek)
    for model in installed:
        if req_base in model.lower() or model.lower().split(":")[0] in req_base:
            return model

    # Fallback to first available installed model
    return installed[0]


async def process_query(pipeline: CouncilPipeline, query: str):
    """Executes pipeline and outputs full per-agent breakdown."""
    print(f"\n[EXEC] Running query through Council Pipeline ({type(pipeline.provider).__name__})...")
    try:
        answer = await pipeline.run(query)
        print(answer.format_breakdown())
    except Exception as e:
        print(f"\n[ERROR] Council execution failed: {e}")
        print("Tip: Ensure `ollama serve` is running and required models are pulled.")


async def interactive_loop(pipeline: CouncilPipeline):
    """Runs interactive command-line REPL for custom user queries."""
    provider_name = type(pipeline.provider).__name__
    print("\n" + "=" * 80)
    print(" V3 HETEROGENEOUS SLM COUNCIL ORCHESTRATOR - INTERACTIVE REPL")
    print("=" * 80)
    print(f" Active LLM Provider : {provider_name}")
    print(f" Triage Model       : {pipeline.config.triage_model}")
    print(f" Executor Model     : {pipeline.config.executor_model}")
    print(f" Skeptic Model      : {pipeline.config.skeptic_model}")
    print(f" Strategist Model   : {pipeline.config.strategist_model}")
    print(f" Synthesizer Model  : {pipeline.config.synthesizer_model}")
    print("-" * 80)
    print(" Type your prompt and press Enter to see the per-agent breakdown.")
    print(" Type 'exit' or 'quit' to exit.\n")

    while True:
        try:
            user_input = input("\nQuery > ").strip()
            if not user_input:
                continue
            if user_input.lower() in ("exit", "quit", "q"):
                print("Exiting Council CLI. Goodbye!")
                break

            await process_query(pipeline, user_input)

        except (KeyboardInterrupt, EOFError):
            print("\nExiting Council CLI. Goodbye!")
            break


async def main():
    parser = argparse.ArgumentParser(description="Interactive CLI for V3 Council Orchestration Layer")
    parser.add_argument("--query", "-q", type=str, help="Specific query to run directly")
    parser.add_argument(
        "--provider",
        "-p",
        choices=["ollama", "mock", "openai"],
        default="ollama",
        help="LLM Provider backend (default: ollama)",
    )
    parser.add_argument("--triage-model", type=str, default="phi4-mini:latest")
    parser.add_argument("--executor-model", type=str, default="qwen2.5:3b")
    parser.add_argument("--skeptic-model", type=str, default="phi4-mini:latest")
    parser.add_argument("--strategist-model", type=str, default="deepseek-r1:1.5b")
    parser.add_argument("--synthesizer-model", type=str, default="qwen2.5:3b")
    parser.add_argument("--ollama-host", type=str, default=os.getenv("OLLAMA_HOST", None))
    parser.add_argument("--openai-api-key", type=str, default=os.getenv("OPENAI_API_KEY", None))
    parser.add_argument("--openai-base-url", type=str, default=os.getenv("OPENAI_BASE_URL", None))

    args = parser.parse_args()

    # Provider Selection with Fallback Safeguard
    provider: LLMProvider
    if args.provider == "ollama":
        try:
            provider = OllamaProvider(host=args.ollama_host)
        except Exception as e:
            print(f"[WARNING] Could not initialize OllamaProvider ({e}). Falling back to MockLLMProvider.")
            provider = MockLLMProvider()
    elif args.provider == "openai":
        try:
            provider = OpenAIProvider(api_key=args.openai_api_key, base_url=args.openai_base_url)
        except Exception as e:
            print(f"[WARNING] Could not initialize OpenAIProvider ({e}). Falling back to MockLLMProvider.")
            provider = MockLLMProvider()
    else:
        provider = MockLLMProvider()

    # Auto-detect pre-existing models on PC if using Ollama
    installed_models = []
    if isinstance(provider, OllamaProvider):
        installed_models = get_installed_ollama_models(args.ollama_host)
        if installed_models:
            print(f"[AUTO-DETECTED LOCAL OLLAMA MODELS]: {', '.join(installed_models)}")

    triage_m = auto_resolve_model(args.triage_model, installed_models)
    executor_m = auto_resolve_model(args.executor_model, installed_models)
    skeptic_m = auto_resolve_model(args.skeptic_model, installed_models)
    strategist_m = auto_resolve_model(args.strategist_model, installed_models)
    synthesizer_m = auto_resolve_model(args.synthesizer_model, installed_models)

    # Model Heterogeneity Configuration
    config = CouncilConfig(
        triage_model=triage_m,
        executor_model=executor_m,
        skeptic_model=skeptic_m,
        strategist_model=strategist_m,
        synthesizer_model=synthesizer_m,
    )

    pipeline = CouncilPipeline(config=config, provider=provider)

    if args.query:
        await process_query(pipeline, args.query)
    else:
        await interactive_loop(pipeline)


if __name__ == "__main__":
    asyncio.run(main())
