import asyncio
from typing import List, Sequence

from V3.prm_adapter import (
    PRMAdapter,
    PRMConfig,
    PRMProvider,
    PRMRegistry,
    PRMResult,
    ReasoningSample,
    PRMPromptBuilder,
)


class MockHealthyProvider(PRMProvider):
    async def evaluate(self, sample: ReasoningSample, config: PRMConfig) -> PRMResult:
        return PRMResult(
            sample_id=sample.sample_id,
            timestamp=123456789.0,
            provider="mock-healthy",
            model="mock-model",
            overall_reward=0.8,
            step_reward=0.9,
            confidence=0.95,
            reasoning_consistency=0.8,
            logical_progress=0.9,
            completeness=0.7,
            factual_support=0.8,
            uncertainty=0.1,
            evaluation_text="Looks good",
            latency_ms=10.0,
            metadata={}
        )

    async def batch_evaluate(self, samples: Sequence[ReasoningSample], config: PRMConfig) -> List[PRMResult]:
        return [await self.evaluate(s, config) for s in samples]

    async def health(self) -> bool:
        return True


class MockFailingProvider(PRMProvider):
    def __init__(self, fail_count=1):
        self.fail_count = fail_count
        self.attempts = 0

    async def evaluate(self, sample: ReasoningSample, config: PRMConfig) -> PRMResult:
        self.attempts += 1
        if self.attempts <= self.fail_count:
            raise Exception("Provider failed")
        return PRMResult.empty(sample.sample_id, "mock-failing", "mock", "Recovered")

    async def batch_evaluate(self, samples: Sequence[ReasoningSample], config: PRMConfig) -> List[PRMResult]:
        self.attempts += 1
        if self.attempts <= self.fail_count:
            raise Exception("Provider failed")
        return [PRMResult.empty(s.sample_id, "mock-failing", "mock", "Recovered") for s in samples]

    async def health(self) -> bool:
        return False


class MockTimeoutProvider(PRMProvider):
    async def evaluate(self, sample: ReasoningSample, config: PRMConfig) -> PRMResult:
        await asyncio.sleep(config.timeout + 0.1)
        return PRMResult.empty(sample.sample_id)

    async def batch_evaluate(self, samples: Sequence[ReasoningSample], config: PRMConfig) -> List[PRMResult]:
        await asyncio.sleep(config.timeout + 0.1)
        return [PRMResult.empty(s.sample_id) for s in samples]

    async def health(self) -> bool:
        return False


def get_sample_reasoning():
    return ReasoningSample(
        sample_id="test_001",
        execution_id="exec_001",
        checkpoint_id="ckpt_001",
        query="What is 2+2?",
        reasoning_trace=["1. I need to add 2 and 2", "2. The sum is 4"],
        current_step="2. The sum is 4",
        previous_steps=["1. I need to add 2 and 2"],
        agent_name="MathAgent",
        agent_role="Solver",
    )


async def test_prm_adapter_basic_evaluation():
    sample_reasoning = get_sample_reasoning()
    registry = PRMRegistry()
    await registry.register_provider("default", MockHealthyProvider())
    
    adapter = PRMAdapter(registry=registry)
    result = await adapter.evaluate(sample_reasoning)
    
    assert result.overall_reward == 0.8
    assert result.provider == "mock-healthy"


async def test_prm_adapter_fallback_on_failure():
    sample_reasoning = get_sample_reasoning()
    registry = PRMRegistry()
    await registry.register_provider("failing", MockFailingProvider(fail_count=5))
    await registry.register_provider("healthy", MockHealthyProvider())
    
    config = PRMConfig(provider_name="failing", retry_count=1)
    adapter = PRMAdapter(config=config, registry=registry)
    
    # Should fall back to 'healthy' after 'failing' fails
    result = await adapter.evaluate(sample_reasoning)
    
    assert result.provider == "mock-healthy"
    assert result.overall_reward == 0.8


async def test_prm_adapter_retry_on_failure():
    sample_reasoning = get_sample_reasoning()
    registry = PRMRegistry()
    failing_provider = MockFailingProvider(fail_count=2)
    await registry.register_provider("failing", failing_provider)
    
    config = PRMConfig(provider_name="failing", retry_count=3)
    adapter = PRMAdapter(config=config, registry=registry)
    
    result = await adapter.evaluate(sample_reasoning)
    
    # Provider failed twice, then recovered on 3rd attempt
    assert failing_provider.attempts == 3
    assert result.provider == "mock-failing"
    assert result.metadata.get("error") == "Recovered"


async def test_prm_adapter_timeout_handling():
    sample_reasoning = get_sample_reasoning()
    registry = PRMRegistry()
    await registry.register_provider("timeout", MockTimeoutProvider())
    
    # Set a very short timeout
    config = PRMConfig(provider_name="timeout", retry_count=1, timeout=0.01)
    adapter = PRMAdapter(config=config, registry=registry)
    
    result = await adapter.evaluate(sample_reasoning)
    
    # Since all retries timeout and there are no fallbacks, it returns empty
    assert result.overall_reward is None
    assert "error" in result.metadata


async def test_prm_adapter_caching():
    sample_reasoning = get_sample_reasoning()
    registry = PRMRegistry()
    provider = MockHealthyProvider()
    await registry.register_provider("default", provider)
    
    adapter = PRMAdapter(registry=registry)
    
    # First call - should go to provider
    result1 = await adapter.evaluate(sample_reasoning)
    
    # Second call - should hit cache
    result2 = await adapter.evaluate(sample_reasoning)
    
    assert result1 is result2  # Identical object from cache


async def test_prm_prompt_builder():
    sample_reasoning = get_sample_reasoning()
    prompt = PRMPromptBuilder.build_user_prompt(sample_reasoning)
    assert sample_reasoning.query in prompt
    assert sample_reasoning.current_step in prompt
    assert sample_reasoning.previous_steps[0] in prompt
    
    system_prompt = PRMPromptBuilder.build_system_prompt()
    assert "EVALUATE intermediate reasoning steps" in system_prompt
    assert "Do NOT solve" in system_prompt
