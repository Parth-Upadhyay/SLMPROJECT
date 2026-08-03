"""
Unit and integration tests for V3 Council Orchestration Layer (V3/council.py).
"""

import pytest
import asyncio
import os
import sys

# Ensure repository root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from V3.council import (
    TaskComplexity,
    AgentResponse,
    CouncilResult,
    FinalAnswer,
    CouncilConfig,
    MockLLMProvider,
    TriageAgent,
    ExecutorAgent,
    SkepticAgent,
    StrategistAgent,
    Synthesizer,
    CouncilSwarm,
    CouncilPipeline,
)


@pytest.mark.asyncio
async def test_triage_heuristics():
    """Test fast-path heuristics in TriageAgent."""
    provider = MockLLMProvider()
    triage = TriageAgent(provider=provider, model_name="phi4-mini:latest")

    for greeting in ["hello", "hi", "thanks", "ping", "good morning", "bye"]:
        res = await triage.classify(greeting)
        assert res == TaskComplexity.SIMPLE, f"Expected SIMPLE for '{greeting}'"

    # Verify no LLM calls were made for heuristics
    assert len(provider.call_history) == 0


@pytest.mark.asyncio
async def test_triage_llm_fallback():
    """Test LLM classification fallback for non-heuristic queries."""
    provider = MockLLMProvider()
    triage = TriageAgent(provider=provider, model_name="phi4-mini:latest")

    res = await triage.classify("Write a Python script for distributed consensus.")
    assert res == TaskComplexity.COMPLEX
    assert len(provider.call_history) == 1
    assert provider.call_history[0]["model_name"] == "phi4-mini:latest"


@pytest.mark.asyncio
async def test_model_heterogeneity():
    """Verify that each agent uses its configured heterogeneous model name."""
    provider = MockLLMProvider()
    config = CouncilConfig(
        triage_model="triage-model-v1",
        executor_model="executor-model-v1",
        skeptic_model="skeptic-model-v1",
        strategist_model="strategist-model-v1",
        synthesizer_model="synthesizer-model-v1",
    )

    pipeline = CouncilPipeline(config=config, provider=provider)
    assert pipeline.triage_agent.model_name == "triage-model-v1"
    assert pipeline.executor_agent.model_name == "executor-model-v1"
    assert pipeline.skeptic_agent.model_name == "skeptic-model-v1"
    assert pipeline.strategist_agent.model_name == "strategist-model-v1"
    assert pipeline.synthesizer.model_name == "synthesizer-model-v1"

    # Execute complex query to ensure all models are invoked
    result = await pipeline.run("Analyze the performance of transformer architectures.")
    assert result.complexity == TaskComplexity.COMPLEX

    models_called = [call["model_name"] for call in provider.call_history]
    assert "triage-model-v1" in models_called
    assert "executor-model-v1" in models_called
    assert "skeptic-model-v1" in models_called
    assert "strategist-model-v1" in models_called
    assert "synthesizer-model-v1" in models_called


@pytest.mark.asyncio
async def test_swarm_concurrency_and_degradation():
    """Test CouncilSwarm parallel execution and non-critical failure degradation."""
    class FailingProvider(MockLLMProvider):
        async def generate(self, model_name: str, system_prompt: str, user_prompt: str, **kwargs):
            if "skeptic" in system_prompt.lower():
                raise RuntimeError("Skeptic network timeout")
            return await super().generate(model_name, system_prompt, user_prompt, **kwargs)

    provider = FailingProvider()
    config = CouncilConfig()
    pipeline = CouncilPipeline(config=config, provider=provider)

    # Skeptic will fail, but pipeline must degrade gracefully and produce FinalAnswer
    answer = await pipeline.run("Design an asynchronous task queue in Python.")
    assert answer.complexity == TaskComplexity.COMPLEX
    assert answer.council_result is not None
    assert answer.council_result.executor is not None
    assert answer.council_result.skeptic is None  # Degraded
    assert answer.council_result.strategist is not None
    assert "Harmonized" in answer.response


@pytest.mark.asyncio
async def test_executor_failure_aborts_swarm():
    """Test that critical Executor failure aborts the swarm."""
    class ExecutorFailingProvider(MockLLMProvider):
        async def generate(self, model_name: str, system_prompt: str, user_prompt: str, **kwargs):
            if "executor" in system_prompt.lower():
                raise RuntimeError("Executor CUDA out of memory")
            return await super().generate(model_name, system_prompt, user_prompt, **kwargs)

    provider = ExecutorFailingProvider()
    pipeline = CouncilPipeline(provider=provider)

    with pytest.raises(RuntimeError) as exc_info:
        await pipeline.run("Complex quantum computing query")

    assert "Executor agent execution aborted" in str(exc_info.value)


@pytest.mark.asyncio
async def test_simple_fast_path_pipeline():
    """Test simple query pipeline fast path."""
    provider = MockLLMProvider()
    pipeline = CouncilPipeline(provider=provider)

    answer = await pipeline.run("hello")
    assert answer.complexity == TaskComplexity.SIMPLE
    assert answer.metadata["route"] == "SIMPLE_FAST_PATH"
    assert answer.council_result is not None
    assert answer.council_result.executor is not None
    assert answer.council_result.skeptic is None
    assert answer.council_result.strategist is None


@pytest.mark.asyncio
async def test_format_breakdown():
    """Test format_breakdown helper method on FinalAnswer."""
    provider = MockLLMProvider()
    pipeline = CouncilPipeline(provider=provider)

    answer = await pipeline.run("Analyze multi-agent consensus algorithms.")
    formatted_text = answer.format_breakdown()
    assert "QUERY: Analyze multi-agent consensus algorithms." in formatted_text
    assert "EXECUTOR AGENT" in formatted_text
    assert "SKEPTIC AGENT" in formatted_text
    assert "STRATEGIST AGENT" in formatted_text
    assert "FINAL SYNTHESIZED ANSWER" in formatted_text

