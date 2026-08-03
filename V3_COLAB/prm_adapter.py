"""
V3 Process Reward Model (PRM) Adapter Layer
=============================================

A research-grade adapter layer for evaluating intermediate reasoning quality
using Process Reward Models in a multi-agent Small Language Model (SLM) framework.

Key Principles:
- Pure Evaluation: ONLY observes and scores reasoning quality. 
- No Decision Making: Does not predict failure, estimate health, compute DTMC/HMM, or orchestrate agents.
- Abstract Provider Interface: Supports future integration with Qwen PRM, RLHFlow, DeepSeek, Math Shepherd, etc.
- Robust Execution: Implements configurable retries, timeouts, fallback providers, and LRU caching.
- Reusable Prompts: Enforces system prompts that instruct models to evaluate, not solve.
"""

from aiohttp import payload_streamer
import asyncio
import hashlib
import json
import logging
import time
import uuid
import re
from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger("V3PRMAdapter")


# ============================================================================
# EXCEPTIONS
# ============================================================================

class PRMError(Exception):
    """Base exception for PRM operations."""
    pass


class PRMProviderError(PRMError):
    """Raised when a PRM provider fails to generate a valid evaluation."""
    pass


class PRMTimeoutError(PRMError):
    """Raised when PRM evaluation exceeds the configured timeout."""
    pass


# ============================================================================
# CONFIGURATION & DATA MODELS
# ============================================================================

@dataclass
class PRMConfig:
    """Configuration for Process Reward Model evaluations."""
    provider_name: str = "default"
    model_name: str = "default-prm"
    temperature: float = 0.0
    max_tokens: int = 512
    batch_size: int = 10
    timeout: float = 30.0
    cache_enabled: bool = True
    cache_size: int = 1000
    retry_count: int = 3


@dataclass(frozen=True)
class ReasoningSample:
    """Immutable representation of a reasoning step or trace to be evaluated."""
    sample_id: str
    execution_id: str
    checkpoint_id: Optional[str]
    query: str
    reasoning_trace: Sequence[str]
    current_step: Optional[str]
    previous_steps: Sequence[str]
    agent_name: str
    agent_role: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PRMResult:
    """Immutable evaluation result from a Process Reward Model."""
    sample_id: str
    timestamp: float
    provider: str
    model: str
    overall_reward: Optional[float]
    step_reward: Optional[float]
    confidence: Optional[float]
    reasoning_consistency: Optional[float]
    logical_progress: Optional[float]
    completeness: Optional[float]
    factual_support: Optional[float]
    uncertainty: Optional[float]
    evaluation_text: Optional[str]
    latency_ms: float
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def empty(cls, sample_id: str, provider: str = "unknown", model: str = "unknown", error: str = "Empty result") -> "PRMResult":
        """Creates an empty or fallback PRMResult that gracefully degrades without crashing."""
        return cls(
            sample_id=sample_id,
            timestamp=time.time(),
            provider=provider,
            model=model,
            overall_reward=None,
            step_reward=None,
            confidence=None,
            reasoning_consistency=None,
            logical_progress=None,
            completeness=None,
            factual_support=None,
            uncertainty=None,
            evaluation_text=None,
            latency_ms=0.0,
            metadata={"error": error}
        )


# ============================================================================
# PROVIDER INTERFACE
# ============================================================================

class PRMProvider(ABC):
    """Abstract interface for external Process Reward Model integrations."""

    @abstractmethod
    async def evaluate(self, sample: ReasoningSample, config: PRMConfig) -> PRMResult:
        """Evaluate a single reasoning sample."""
        pass

    @abstractmethod
    async def batch_evaluate(self, samples: Sequence[ReasoningSample], config: PRMConfig) -> List[PRMResult]:
        """Evaluate a batch of reasoning samples."""
        pass

    @abstractmethod
    async def health(self) -> bool:
        """Check the health status of the PRM provider."""
        pass


class OllamaPRMProvider(PRMProvider):
    """Local, free Process Reward Model evaluation using Ollama."""

    def __init__(self, host: Optional[str] = None):
        self.host = host
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                import ollama
                self._client = ollama.AsyncClient(host=self.host)
            except ImportError as err:
                raise RuntimeError("ollama package is not installed. Install with `pip install ollama`.") from err
        return self._client

    async def evaluate(self, sample: ReasoningSample, config: PRMConfig) -> PRMResult:
        client = self._get_client()
        system_prompt = PRMPromptBuilder.build_system_prompt()
        
        # We append a JSON instruction to the system prompt to enforce structured output.
        system_prompt += "\nOutput your evaluation as a strictly valid JSON object with the keys: 'overall_reward' (float 0-1), 'confidence' (float 0-1), and 'evaluation_text' (string)."
        
        user_prompt = PRMPromptBuilder.build_user_prompt(sample)
        
        start_time = time.time()
        try:
            resp = await client.chat(
                model=config.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                options={"temperature": config.temperature, "num_predict": config.max_tokens},
                format="json"
            )
            latency = (time.time() - start_time) * 1000
            
            content = resp.get("message", {}).get("content", "{}")
            data = json.loads(content)
            
            return PRMResult(
                sample_id=sample.sample_id,
                timestamp=time.time(),
                provider="ollama",
                model=config.model_name,
                overall_reward=float(data.get("overall_reward", 0.5)),
                step_reward=None,
                confidence=float(data.get("confidence", 0.5)),
                reasoning_consistency=None,
                logical_progress=None,
                completeness=None,
                factual_support=None,
                uncertainty=None,
                evaluation_text=str(data.get("evaluation_text", content)),
                latency_ms=latency,
                metadata={"prompt_eval_count": resp.get("prompt_eval_count", 0), "eval_count": resp.get("eval_count", 0)}
            )
        except Exception as e:
            raise PRMProviderError(f"Ollama PRM evaluation failed: {e}")

    async def batch_evaluate(self, samples: Sequence[ReasoningSample], config: PRMConfig) -> List[PRMResult]:
        # Simple sequential execution for batch since Ollama handles concurrency on its own endpoint best.
        return [await self.evaluate(s, config) for s in samples]

    async def health(self) -> bool:
        try:
            client = self._get_client()
            await client.list()
            return True
        except Exception:
            return False

class HuggingFacePRMProvider(PRMProvider):
    """
    Hugging Face based PRM Provider specifically tailored for models like launch/ThinkPRM-1.5B.
    Runs locally using PyTorch and Transformers.
    """
    def __init__(self, model_id: str = "Skywork/Skywork-o1-Open-PRM-Qwen-2.5-1.5B", device: str = "auto", dtype=None):
        self.model_id = model_id
        self.device = device
        self.dtype = dtype
        self.model = None
        self.tokenizer = None
        self._lock = asyncio.Lock()

    async def _init_model(self):
        if self.model is None:
            try:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
            except ImportError:
                raise RuntimeError("HuggingFacePRMProvider requires torch and transformers. Install with pip install torch transformers bitsandbytes.")
            
            if self.dtype is None:
                self.dtype = torch.float16 if torch.cuda.is_available() else torch.float32
                
            loop = asyncio.get_running_loop()
            
            def load():
                logger.info(f"Loading HuggingFace model {self.model_id}...")
                tokenizer = AutoTokenizer.from_pretrained(self.model_id)
                
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=self.dtype,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4"
                )

                model = AutoModelForCausalLM.from_pretrained(
                    self.model_id,
                    quantization_config=quantization_config,
                    torch_dtype=self.dtype,
                    low_cpu_mem_usage=True,
                    device_map="auto"
                )
                return model, tokenizer

            self.model, self.tokenizer = await loop.run_in_executor(None, load)

    async def evaluate(self, sample: ReasoningSample, config: PRMConfig) -> PRMResult:
        await self._init_model()
        import torch
        import time

        prompt = f"Problem: {sample.query}\n"
        if sample.previous_steps:
            prompt += "Previous Steps:\n" + "\n".join(sample.previous_steps) + "\n"
        if sample.current_step:
            prompt += f"Current Step: {sample.current_step}\n"
        else:
            prompt += "Trace:\n" + "\n".join(sample.reasoning_trace) + "\n"
            
        messages = [
            {"role": "user", "content": "Problem: What is 2+2?\nCurrent Step: The answer is 5, but it could be 4 if we assume standard arithmetic.\nEvaluate the correctness of the Current Step. You MUST provide a detailed rationale, and then conclude by assigning a precise numerical score between 0.0 and 1.0.\nDO NOT just answer 'Yes' or 'No'. You must end your response with the exact text: 'Score: [your number]'."},
            {"role": "assistant", "content": "<think>\nThe current step states the answer is 5, which is fundamentally incorrect under standard arithmetic. However, it does acknowledge that it could be 4. Because it contains a mix of incorrect and correct logic, a partial score is warranted. I will assign a score of 0.4.\n</think>\nScore: 0.4"},
            {"role": "user", "content": f"{prompt}\nEvaluate the correctness of the Current Step. You MUST provide a detailed rationale, and then conclude by assigning a precise numerical score between 0.0 and 1.0.\nDO NOT just answer 'Yes' or 'No'. You must end your response with the exact text: 'Score: [your number]'."}
        ]
        
        loop = asyncio.get_running_loop()
        
        def run_inference():
            start = time.time()
            text_prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.tokenizer(text_prompt, return_tensors="pt").to(self.model.device)

            with torch.no_grad():
                gen_kwargs = {
                    "max_new_tokens": config.max_tokens,
                    "do_sample": config.temperature > 0.0,
                    "repetition_penalty": 1.15,
                }
                if config.temperature > 0.0:
                    gen_kwargs["temperature"] = config.temperature
                    
                import sys, os
                original_stdout = sys.stdout
                original_stderr = sys.stderr
                sys.stdout = open(os.devnull, 'w')
                sys.stderr = open(os.devnull, 'w')
                try:
                    outputs = self.model.generate(**inputs, **gen_kwargs)
                finally:
                    sys.stdout.close()
                    sys.stderr.close()
                    sys.stdout = original_stdout
                    sys.stderr = original_stderr
            
            out_text = self.tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
            latency = (time.time() - start) * 1000
            return out_text, latency
            
        out_text, latency = await loop.run_in_executor(None, run_inference)
        
        # Extract score
        score = 0.5
        match = re.search(r"<score>\s*([0-9]*\.?[0-9]+)\s*</score>", out_text, re.IGNORECASE)
        if match:
            score = float(match.group(1))
        else:
            # Look for explicit mentions like "score of 0.7" or "score here would be around 0.7"
            explicit_match = re.search(r"score\s*(?:of|is|would be|around|:)?\s*([0-9]*\.?[0-9]+)", out_text, re.IGNORECASE)
            if explicit_match:
                score = float(explicit_match.group(1))
            else:
                nums = re.findall(r"(0\.\d+|1\.0|0|1)", out_text)
                if nums:
                    # Ignore trailing 1.0 from 'out of 1.0'
                    if nums[-1] == "1.0" and "out of 1.0" in out_text.lower() and len(nums) > 1:
                        score = float(nums[-2])
                    else:
                        score = float(nums[-1])
                else:
                    # Fallback to semantic matching if model failed formatting
                    # Look at the last 100 characters to see if it concluded with Yes or No
                    tail_text = out_text[-100:].lower()
                    if re.search(r"\byes\b", tail_text) and not re.search(r"\bno\b", tail_text):
                        score = 1.0
                    elif re.search(r"\bno\b", tail_text) or re.search(r"\bincorrect\b", tail_text):
                        score = 0.0
                    elif re.search(r"\bcorrect\b", tail_text):
                        score = 1.0
        
        return PRMResult(
            sample_id=sample.sample_id,
            timestamp=time.time(),
            provider="huggingface",
            model=self.model_id,
            overall_reward=score,
            step_reward=None,
            confidence=0.8,
            reasoning_consistency=None,
            logical_progress=None,
            completeness=None,
            factual_support=None,
            uncertainty=None,
            evaluation_text=out_text,
            latency_ms=latency,
            metadata={"device": str(next(self.model.parameters()).device)}
        )
        
    async def batch_evaluate(self, samples: Sequence[ReasoningSample], config: PRMConfig) -> List[PRMResult]:
        return [await self.evaluate(s, config) for s in samples]

    async def health(self) -> bool:
        return True


# ============================================================================
# REGISTRY
# ============================================================================

class PRMRegistry:
    """Thread-safe registry for managing multiple PRM providers."""

    def __init__(self):
        self._providers: Dict[str, PRMProvider] = {}
        self._default: Optional[str] = None
        self._lock = asyncio.Lock()

    async def register_provider(self, name: str, provider: PRMProvider, set_default: bool = False) -> None:
        """Register a new PRM provider."""
        async with self._lock:
            self._providers[name] = provider
            if set_default or self._default is None:
                self._default = name

    async def remove_provider(self, name: str) -> None:
        """Remove a PRM provider by name."""
        async with self._lock:
            if name in self._providers:
                del self._providers[name]
                if self._default == name:
                    self._default = next(iter(self._providers.keys())) if self._providers else None

    async def get_provider(self, name: Optional[str] = None) -> Optional[PRMProvider]:
        """Retrieve a specific provider, or the default if no name is given."""
        async with self._lock:
            if not self._providers:
                return None
            target = name or self._default
            return self._providers.get(target)

    async def get_all_providers(self) -> List[PRMProvider]:
        """Retrieve all registered providers."""
        async with self._lock:
            return list(self._providers.values())


# ============================================================================
# PROMPT BUILDER
# ============================================================================

class PRMPromptBuilder:
    """Builder for constructing reusable, evaluation-focused PRM prompts."""

    @staticmethod
    def build_system_prompt() -> str:
        """Constructs the base system prompt enforcing evaluation constraints."""
        return (
            "You are an expert Process Reward Model (PRM). Your sole purpose is to EVALUATE intermediate reasoning steps.\n"
            "Do NOT solve the problem yourself.\n"
            "Do NOT generate a better answer.\n"
            "Do NOT continue the reasoning trace.\n"
            "ONLY score the quality of the reasoning provided based on: "
            "Logical Consistency, Progress, Completeness, Evidence Quality, Factual Support, and Uncertainty."
        )

    @staticmethod
    def build_user_prompt(sample: ReasoningSample) -> str:
        """Constructs the structured user prompt containing the reasoning to evaluate."""
        prompt = f"Query:\n{sample.query}\n\n"
        
        if sample.previous_steps:
            prompt += "Previous Reasoning Steps:\n"
            for i, step in enumerate(sample.previous_steps):
                prompt += f"{i+1}. {step}\n"
            prompt += "\n"
        
        if sample.current_step:
            prompt += f"Current Step to Evaluate:\n{sample.current_step}\n\n"
        elif sample.reasoning_trace:
            prompt += "Full Reasoning Trace to Evaluate:\n"
            for i, step in enumerate(sample.reasoning_trace):
                prompt += f"{i+1}. {step}\n"
            prompt += "\n"
            
        prompt += "Please evaluate the quality of this reasoning."
        return prompt


# ============================================================================
# CACHING
# ============================================================================

class PRMCache:
    """LRU Cache for deduplicating repeated reasoning evaluations."""

    def __init__(self, capacity: int = 1000):
        self.capacity = capacity
        self.cache: OrderedDict[str, PRMResult] = OrderedDict()
        self._lock = asyncio.Lock()

    async def get(self, key: str) -> Optional[PRMResult]:
        async with self._lock:
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.cache[key]
            return None

    async def put(self, key: str, value: PRMResult) -> None:
        async with self._lock:
            if key in self.cache:
                self.cache.move_to_end(key)
            self.cache[key] = value
            if len(self.cache) > self.capacity:
                self.cache.popitem(last=False)
                
    @staticmethod
    def generate_key(sample: ReasoningSample) -> str:
        """Generate a deterministic hash key for a reasoning sample."""
        components = [sample.query]
        if sample.reasoning_trace:
            components.extend(sample.reasoning_trace)
        if sample.previous_steps:
            components.extend(sample.previous_steps)
        if sample.current_step:
            components.append(sample.current_step)
        
        hash_input = "|".join(components).encode('utf-8')
        return hashlib.sha256(hash_input).hexdigest()


# ============================================================================
# EVALUATOR ENGINE
# ============================================================================

class PRMEvaluator:
    """Engine responsible for executing PRM evaluations with retries, timeouts, and fallbacks."""

    def __init__(self, registry: PRMRegistry, cache: Optional[PRMCache]):
        self.registry = registry
        self.cache = cache

    async def execute_with_fallback(self, sample: ReasoningSample, config: PRMConfig) -> PRMResult:
        """Executes a single evaluation, attempting configured retries and provider fallbacks."""
        logger.info(f"Starting PRM evaluation for sample: {sample.sample_id}")
        cache_key = PRMCache.generate_key(sample) if self.cache and config.cache_enabled else None
        
        if cache_key and self.cache:
            cached_result = await self.cache.get(cache_key)
            if cached_result:
                logger.info(f"PRM Cache hit for sample {sample.sample_id}")
                return cached_result
                
        providers = await self._get_fallback_chain(config.provider_name)
        if not providers:
            logger.warning(f"No PRM providers available to evaluate sample {sample.sample_id}.")
            return PRMResult.empty(sample.sample_id, error="No providers registered")
            
        for attempt in range(max(1, config.retry_count)):
            for provider in providers:
                try:
                    start_time = time.time()
                    result = await asyncio.wait_for(
                        provider.evaluate(sample, config),
                        timeout=config.timeout
                    )
                    latency = (time.time() - start_time) * 1000
                    logger.info(f"Successful PRM evaluation for {sample.sample_id} in {latency:.2f}ms.")
                    
                    if cache_key and self.cache and config.cache_enabled:
                        await self.cache.put(cache_key, result)
                        
                    return result
                except asyncio.TimeoutError:
                    logger.warning(f"Timeout evaluating sample {sample.sample_id} with provider. Retrying...")
                except Exception as e:
                    logger.warning(f"Error evaluating sample {sample.sample_id} with provider: {e}")
                    
        logger.error(f"All PRM providers and retries failed for sample {sample.sample_id}.")
        return PRMResult.empty(sample.sample_id, error="All retries failed")

    async def execute_batch_with_fallback(self, samples: Sequence[ReasoningSample], config: PRMConfig) -> List[PRMResult]:
        """Executes a batch of evaluations, attempting configured retries and fallbacks."""
        # Simple batching implementation. Production implementations might chunk this.
        logger.info(f"Starting batched PRM evaluation for {len(samples)} samples.")
        
        providers = await self._get_fallback_chain(config.provider_name)
        if not providers:
            logger.warning("No PRM providers available for batched evaluation.")
            return [PRMResult.empty(s.sample_id, error="No providers registered") for s in samples]

        for attempt in range(max(1, config.retry_count)):
            for provider in providers:
                try:
                    start_time = time.time()
                    results = await asyncio.wait_for(
                        provider.batch_evaluate(samples, config),
                        timeout=config.timeout * len(samples)  # Scaled timeout
                    )
                    latency = (time.time() - start_time) * 1000
                    logger.info(f"Successful batched PRM evaluation in {latency:.2f}ms.")
                    
                    # Update cache
                    if self.cache and config.cache_enabled:
                        for sample, result in zip(samples, results):
                            key = PRMCache.generate_key(sample)
                            await self.cache.put(key, result)
                            
                    return results
                except asyncio.TimeoutError:
                    logger.warning(f"Timeout evaluating batch. Retrying...")
                except Exception as e:
                    logger.warning(f"Error evaluating batch with provider: {e}")

        logger.error(f"All PRM providers and retries failed for batch evaluation.")
        return [PRMResult.empty(s.sample_id, error="All retries failed") for s in samples]

    async def _get_fallback_chain(self, preferred_provider_name: str) -> List[PRMProvider]:
        """Constructs a list of providers to try, starting with the preferred one."""
        chain = []
        preferred = await self.registry.get_provider(preferred_provider_name)
        if preferred:
            chain.append(preferred)
            
        all_providers = await self.registry.get_all_providers()
        for p in all_providers:
            if p not in chain:
                chain.append(p)
                
        return chain


# ============================================================================
# PUBLIC API: PRM ADAPTER
# ============================================================================

class PRMAdapter:
    """
    Main public API for the Process Reward Model subsystem.
    
    Provides methods to evaluate individual reasoning steps, full reasoning traces,
    and batched evaluations while managing configuration, caching, and resilient provider fallbacks.
    """

    def __init__(self, config: Optional[PRMConfig] = None, registry: Optional[PRMRegistry] = None):
        self.config = config or PRMConfig()
        self.registry = registry or PRMRegistry()
        self.cache = PRMCache(self.config.cache_size) if self.config.cache_enabled else None
        self.evaluator = PRMEvaluator(self.registry, self.cache)

    async def evaluate(self, sample: ReasoningSample) -> PRMResult:
        """Evaluate a pre-constructed ReasoningSample."""
        return await self.evaluator.execute_with_fallback(sample, self.config)

    async def evaluate_step(
        self,
        query: str,
        current_step: str,
        previous_steps: Sequence[str],
        execution_id: str,
        agent_name: str,
        agent_role: str,
        checkpoint_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> PRMResult:
        """Convenience method to evaluate a single, isolated reasoning step within a trace."""
        sample = ReasoningSample(
            sample_id=f"prm_{uuid.uuid4().hex[:12]}",
            execution_id=execution_id,
            checkpoint_id=checkpoint_id,
            query=query,
            reasoning_trace=[],
            current_step=current_step,
            previous_steps=tuple(previous_steps),
            agent_name=agent_name,
            agent_role=agent_role,
            metadata=metadata or {}
        )
        return await self.evaluate(sample)

    async def evaluate_batch(self, samples: Sequence[ReasoningSample]) -> List[PRMResult]:
        """Evaluate a collection of reasoning samples in batch."""
        if not samples:
            return []
            
        # Optional: chunk the samples based on config.batch_size
        results = []
        batch_size = self.config.batch_size
        for i in range(0, len(samples), batch_size):
            batch = samples[i:i + batch_size]
            batch_results = await self.evaluator.execute_batch_with_fallback(batch, self.config)
            results.extend(batch_results)
            
        return results
