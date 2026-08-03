"""
Research Runtime Engine (RRE)

A unified runtime engine capable of executing Single-Agent, Council V2, and Council V3
pipelines using identical interfaces.

This engine acts as an Inversion of Control (IoC) container, execution orchestrator,
and lifecycle manager. It does NOT implement council logic, telemetry, health
monitoring, or any other domain-specific components.
"""

import abc
import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Protocol, Type, TypeVar, Coroutine


# =========================================================
# LOGGING
# =========================================================

logger = logging.getLogger("RuntimeEngine")


# =========================================================
# EXCEPTIONS
# =========================================================

class RuntimeEngineError(Exception):
    """Base exception for all Runtime Engine errors."""
    pass


class PipelineError(RuntimeEngineError):
    """Raised when a pipeline fails to execute or is not found."""
    pass


class ModuleInitializationError(RuntimeEngineError):
    """Raised when a registered module fails to initialize."""
    pass


class ExecutionTimeoutError(RuntimeEngineError):
    """Raised when an execution session exceeds its configured timeout."""
    pass


class ConfigurationError(RuntimeEngineError):
    """Raised when invalid configuration is provided."""
    pass


# =========================================================
# ENUMS & CONFIGURATION
# =========================================================

class ExecutionMode(str, Enum):
    """Supported execution modes for the Runtime Engine."""
    INTERACTIVE = "interactive"
    BATCH = "batch"
    BENCHMARK = "benchmark"
    STREAMING = "streaming"


@dataclass
class RuntimeConfig:
    """Configuration for the Runtime Engine."""
    pipeline: str
    models: Dict[str, str] = field(default_factory=dict)
    providers: Dict[str, Any] = field(default_factory=dict)
    checkpoint_policy: str = "none"
    memory_policy: str = "ephemeral"
    telemetry_enabled: bool = True
    health_enabled: bool = True
    controller_enabled: bool = True
    evaluation_enabled: bool = False
    parallelism: int = 1
    timeout: float = 300.0  # seconds


# =========================================================
# EXECUTION CONTEXT & SESSION
# =========================================================

@dataclass
class ExecutionContext:
    """Contextual information for a specific execution run."""
    execution_id: str
    experiment_id: str
    session_id: str
    config: RuntimeConfig
    dataset: Optional[str] = None
    random_seed: int = 42
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExecutionSession:
    """Represents an active execution session."""
    context: ExecutionContext
    start_time: float = field(default_factory=time.perf_counter)
    is_active: bool = True


@dataclass
class ExecutionResult:
    """Final output and comprehensive summary of an execution session."""
    execution_metadata: Dict[str, Any]
    final_answer: Any
    telemetry_summary: Dict[str, Any] = field(default_factory=dict)
    health_summary: Dict[str, Any] = field(default_factory=dict)
    state_history: List[Any] = field(default_factory=list)
    intervention_history: List[Any] = field(default_factory=list)
    checkpoint_summary: Dict[str, Any] = field(default_factory=dict)
    timing_information: Dict[str, float] = field(default_factory=dict)
    memory_summary: Dict[str, Any] = field(default_factory=dict)
    evaluation_summary: Dict[str, Any] = field(default_factory=dict)


# =========================================================
# SERIALIZATION LAYER
# =========================================================

class ResultSerializer(abc.ABC):
    """Abstract interface for serializing execution results."""
    
    @abc.abstractmethod
    def serialize(self, result: ExecutionResult) -> str:
        """Serialize ExecutionResult to a string representation."""
        pass


class JSONSerializer(ResultSerializer):
    """JSON implementation for result serialization."""
    
    def serialize(self, result: ExecutionResult) -> str:
        # Convert dataclass to dict handling non-serializable objects as best effort
        def custom_encoder(obj: Any) -> Any:
            if hasattr(obj, "to_dict"):
                return obj.to_dict()
            if hasattr(obj, "__dict__"):
                return obj.__dict__
            return str(obj)

        data = {
            "execution_metadata": result.execution_metadata,
            "final_answer": result.final_answer,
            "telemetry_summary": result.telemetry_summary,
            "health_summary": result.health_summary,
            "state_history": result.state_history,
            "intervention_history": result.intervention_history,
            "checkpoint_summary": result.checkpoint_summary,
            "timing_information": result.timing_information,
            "memory_summary": result.memory_summary,
            "evaluation_summary": result.evaluation_summary,
        }
        return json.dumps(data, indent=2, default=custom_encoder)


# =========================================================
# HOOK SYSTEM & LIFECYCLE
# =========================================================

HookCallback = Callable[[ExecutionContext, Any], Coroutine[Any, Any, None]]

class RuntimeHooks:
    """Registry for all runtime lifecycle hooks."""
    def __init__(self) -> None:
        self._hooks: Dict[str, List[HookCallback]] = {
            "BeforeInitialize": [],
            "AfterInitialize": [],
            "ExecutionStart": [],
            "ExecutionFinish": [],
            "BeforeAgent": [],
            "AfterAgent": [],
            "BeforeCheckpoint": [],
            "AfterCheckpoint": [],
            "BeforeController": [],
            "AfterController": [],
            "BeforeFinish": [],
            "AfterFinish": [],
            "Shutdown": [],
            "Intervention": [],
            "Failure": [],
            "Recovery": [],
        }

    def register(self, event_name: str, callback: HookCallback) -> None:
        """Register an async callback for a specific lifecycle event."""
        if event_name not in self._hooks:
            raise ConfigurationError(f"Unknown hook event: {event_name}")
        self._hooks[event_name].append(callback)

    async def trigger(self, event_name: str, context: ExecutionContext, data: Any = None) -> None:
        """Trigger all registered callbacks for an event concurrently."""
        if event_name not in self._hooks:
            return
        
        callbacks = self._hooks[event_name]
        if not callbacks:
            return

        logger.debug(f"Triggering hook: {event_name} ({len(callbacks)} listeners)")
        tasks = [cb(context, data) for cb in callbacks]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for res in results:
            if isinstance(res, Exception):
                logger.error(f"Hook {event_name} failed: {res}", exc_info=res)


class LifecycleManager:
    """Manages the execution lifecycle and triggers hooks."""
    def __init__(self, hooks: RuntimeHooks) -> None:
        self.hooks = hooks

    async def run_with_lifecycle(
        self, 
        event_prefix: str, 
        context: ExecutionContext, 
        coro: Coroutine[Any, Any, Any], 
        event_data: Any = None
    ) -> Any:
        """Wraps a coroutine with Before and After lifecycle hooks."""
        await self.hooks.trigger(f"Before{event_prefix}", context, event_data)
        try:
            result = await coro
            await self.hooks.trigger(f"After{event_prefix}", context, result)
            return result
        except Exception as e:
            await self.hooks.trigger("Failure", context, {"event": event_prefix, "error": e})
            raise


# =========================================================
# MODULE & PIPELINE REGISTRIES
# =========================================================

class ModuleRegistry:
    """Dependency injection container for all framework modules."""
    def __init__(self) -> None:
        self._modules: Dict[str, Any] = {}

    def register(self, name: str, module_instance: Any) -> None:
        """Register a module instance."""
        if name in self._modules:
            logger.warning(f"Overwriting existing module registration for '{name}'")
        self._modules[name] = module_instance
        logger.info(f"Registered module: {name}")

    def get(self, name: str) -> Any:
        """Retrieve a module instance."""
        if name not in self._modules:
            raise ConfigurationError(f"Module '{name}' not found in registry.")
        return self._modules[name]


class PipelineExecutor(Protocol):
    """Protocol defining the interface all pipelines must implement."""
    async def execute(self, query: str, context: ExecutionContext, modules: ModuleRegistry) -> Any:
        """Execute the pipeline logic for a given query."""
        ...


class PipelineRegistry:
    """Registry for available pipeline strategies."""
    def __init__(self) -> None:
        self._pipelines: Dict[str, PipelineExecutor] = {}

    def register(self, name: str, executor: PipelineExecutor) -> None:
        """Register a pipeline executor."""
        self._pipelines[name] = executor
        logger.info(f"Registered pipeline: {name}")

    def get(self, name: str) -> PipelineExecutor:
        """Retrieve a pipeline executor."""
        if name not in self._pipelines:
            raise PipelineError(f"Pipeline '{name}' not found in registry.")
        return self._pipelines[name]


# =========================================================
# CORE RUNTIME ENGINE
# =========================================================

class RuntimeEngine:
    """
    The primary entry point and orchestrator for all experiments.
    Manages module lifecycle, pipeline execution, and result aggregation.
    """
    
    def __init__(self, config: RuntimeConfig) -> None:
        self.config = config
        self.hooks = RuntimeHooks()
        self.lifecycle = LifecycleManager(self.hooks)
        self.modules = ModuleRegistry()
        self.pipelines = PipelineRegistry()
        self.serializer: ResultSerializer = JSONSerializer()
        self._is_initialized = False

    async def initialize(self) -> None:
        """Initialize the Runtime Engine and prepare for execution."""
        logger.info("Initializing Research Runtime Engine...")
        
        # A dummy context for initialization hooks
        init_context = ExecutionContext(
            execution_id="init",
            experiment_id="init",
            session_id="init",
            config=self.config
        )
        
        await self.hooks.trigger("BeforeInitialize", init_context)
        
        # In a real scenario, this is where dependencies would be resolved
        # and injected into the ModuleRegistry based on self.config
        
        self._is_initialized = True
        await self.hooks.trigger("AfterInitialize", init_context)
        logger.info("Runtime Engine initialized successfully.")

    async def register_module(self, name: str, instance: Any) -> None:
        """Register a module instance directly into the ModuleRegistry."""
        self.modules.register(name, instance)

    async def register_pipeline(self, name: str, executor: PipelineExecutor) -> None:
        """Register a pipeline directly into the PipelineRegistry."""
        self.pipelines.register(name, executor)

    async def set_serializer(self, serializer: ResultSerializer) -> None:
        """Set a custom result serializer (e.g., YAMLSerializer)."""
        self.serializer = serializer

    async def _execute_with_timeout(self, coro: Coroutine[Any, Any, Any], timeout: float) -> Any:
        """Execute a coroutine with a timeout, raising ExecutionTimeoutError on failure."""
        try:
            return await asyncio.wait_for(coro, timeout=timeout)
        except asyncio.TimeoutError as e:
            raise ExecutionTimeoutError(f"Execution timed out after {timeout} seconds.") from e

    async def run(
        self, 
        query: str, 
        experiment_id: Optional[str] = None, 
        session_id: Optional[str] = None
    ) -> ExecutionResult:
        """
        Execute a query through the configured pipeline.
        
        Args:
            query: The user query or task prompt.
            experiment_id: Optional ID grouping multiple runs.
            session_id: Optional ID for a specific session.
            
        Returns:
            ExecutionResult containing the final answer and telemetry.
        """
        if not self._is_initialized:
            raise ModuleInitializationError("RuntimeEngine.initialize() must be called before run().")

        execution_id = str(uuid.uuid4())
        context = ExecutionContext(
            execution_id=execution_id,
            experiment_id=experiment_id or "default_experiment",
            session_id=session_id or str(uuid.uuid4()),
            config=self.config
        )
        
        session = ExecutionSession(context=context)
        logger.info(f"Starting execution session {execution_id} for query: {query[:50]}...")
        
        await self.hooks.trigger("ExecutionStart", context, query)
        
        try:
            pipeline = self.pipelines.get(self.config.pipeline)
            
            # Wrap pipeline execution in lifecycle hooks and timeout
            execute_coro = self.lifecycle.run_with_lifecycle(
                event_prefix="Finish",  # Triggers BeforeFinish / AfterFinish for the whole pipeline
                context=context,
                coro=pipeline.execute(query, context, self.modules)
            )
            
            final_answer = await self._execute_with_timeout(execute_coro, self.config.timeout)
            
            # Aggregate final results (modules should ideally provide these via an interface)
            result = ExecutionResult(
                execution_metadata={
                    "execution_id": context.execution_id,
                    "experiment_id": context.experiment_id,
                    "pipeline": self.config.pipeline,
                },
                final_answer=final_answer,
                timing_information={
                    "total_duration": time.perf_counter() - session.start_time
                }
            )
            
            await self.hooks.trigger("ExecutionFinish", context, result)
            return result
            
        except Exception as e:
            await self.hooks.trigger("Failure", context, e)
            logger.error(f"Execution {execution_id} failed: {str(e)}")
            raise
        finally:
            session.is_active = False

    async def shutdown(self) -> None:
        """Shutdown the engine and trigger shutdown hooks."""
        logger.info("Shutting down Runtime Engine...")
        shutdown_context = ExecutionContext(
            execution_id="shutdown",
            experiment_id="shutdown",
            session_id="shutdown",
            config=self.config
        )
        await self.hooks.trigger("Shutdown", shutdown_context)
        self._is_initialized = False
        logger.info("Runtime Engine shutdown complete.")
