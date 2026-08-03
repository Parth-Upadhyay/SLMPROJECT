"""
Framework Adapters
===================

Framework-agnostic adapters for extracting ``ExecutionTrace`` objects from
completed execution results produced by: Single SLM, Council V2, Council V3,
AutoGen, CrewAI, and LangGraph.

Each adapter implements the ``FrameworkAdapter`` protocol.  The evaluation
framework remains completely decoupled from any inference engine.
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any, Dict, List, Optional, Sequence

from V3_COLAB.evaluation.exceptions import AdapterError
from V3_COLAB.evaluation.types import (
    ControllerSnapshot,
    CouncilAgentTrace,
    ExecutionTrace,
    FailurePredictionSnapshot,
    HealthSnapshot,
    StateSnapshot,
    TelemetrySnapshot,
    VerificationSnapshot,
)

logger = logging.getLogger("EvalAdapters")


# ============================================================================
# BASE ADAPTER
# ============================================================================

class BaseAdapter:
    """Shared extraction logic for all framework adapters.

    Subclasses override ``_extract_single`` for framework-specific mapping.
    """

    @property
    def framework_name(self) -> str:
        raise NotImplementedError

    def extract_traces(
        self,
        raw_results: List[Dict[str, Any]],
        dataset_name: str,
        model_name: str,
        experiment_id: str,
    ) -> List[ExecutionTrace]:
        """Extract execution traces from raw framework output dicts."""
        traces: List[ExecutionTrace] = []
        for idx, raw in enumerate(raw_results):
            try:
                trace = self._extract_single(raw, dataset_name, model_name, experiment_id, idx)
                traces.append(trace)
            except Exception as exc:
                logger.warning(
                    "Adapter '%s' failed to extract trace %d: %s",
                    self.framework_name, idx, exc,
                )
        logger.info(
            "Adapter '%s': extracted %d/%d traces.",
            self.framework_name, len(traces), len(raw_results),
        )
        return traces

    def _extract_single(
        self,
        raw: Dict[str, Any],
        dataset_name: str,
        model_name: str,
        experiment_id: str,
        index: int,
    ) -> ExecutionTrace:
        """Extract a single ExecutionTrace from a raw result dict.

        Subclasses should override this for framework-specific parsing.
        The default implementation handles the generic dict format.
        """
        trace_id = raw.get("trace_id", f"{self.framework_name}_{index}_{uuid.uuid4().hex[:8]}")

        return ExecutionTrace(
            trace_id=trace_id,
            experiment_id=experiment_id,
            dataset_name=dataset_name,
            model_name=model_name,
            framework_name=self.framework_name,
            query=raw.get("query", raw.get("question", raw.get("input", ""))),
            ground_truth=raw.get("ground_truth", raw.get("target", raw.get("answer", ""))),
            prediction=raw.get("prediction", raw.get("output", raw.get("response", ""))),
            total_latency_ms=float(raw.get("total_latency_ms", raw.get("latency_ms", 0.0))),
            start_timestamp=float(raw.get("start_timestamp", 0.0)),
            end_timestamp=float(raw.get("end_timestamp", 0.0)),
            prompt_tokens=int(raw.get("prompt_tokens", 0)),
            completion_tokens=int(raw.get("completion_tokens", 0)),
            total_tokens=int(raw.get("total_tokens", 0)),
            memory_usage_bytes=int(raw.get("memory_usage_bytes", 0)),
            peak_memory_bytes=int(raw.get("peak_memory_bytes", 0)),
            is_correct=bool(raw.get("is_correct", False)),
            final_outcome=raw.get("final_outcome", "unknown"),
            ablation_label=raw.get("ablation_label", ""),
            metadata=raw.get("metadata", {}),
        )


# ============================================================================
# SINGLE SLM ADAPTER
# ============================================================================

class SingleSLMAdapter(BaseAdapter):
    """Adapter for single-agent SLM execution results."""

    @property
    def framework_name(self) -> str:
        return "single_slm"


# ============================================================================
# COUNCIL V2 ADAPTER
# ============================================================================

class CouncilV2Adapter(BaseAdapter):
    """Adapter for Council V2 execution results.

    Expects raw results with ``executor``, ``skeptic``, ``strategist``,
    and ``synthesizer`` fields from the V2 council pipeline.
    """

    @property
    def framework_name(self) -> str:
        return "council_v2"

    def _extract_single(
        self,
        raw: Dict[str, Any],
        dataset_name: str,
        model_name: str,
        experiment_id: str,
        index: int,
    ) -> ExecutionTrace:
        trace = super()._extract_single(raw, dataset_name, model_name, experiment_id, index)

        council_agents: List[CouncilAgentTrace] = []
        for role in ["executor", "skeptic", "strategist", "synthesizer"]:
            agent_data = raw.get(role)
            if agent_data and isinstance(agent_data, dict):
                council_agents.append(CouncilAgentTrace(
                    agent_name=agent_data.get("agent_name", role),
                    role=role,
                    response=agent_data.get("response", ""),
                    latency_ms=float(agent_data.get("latency_ms", 0.0)),
                    token_usage=agent_data.get("token_usage", {}),
                    metadata=agent_data.get("metadata", {}),
                ))

        trace.council_agents = council_agents
        return trace


# ============================================================================
# COUNCIL V3 ADAPTER
# ============================================================================

class CouncilV3Adapter(BaseAdapter):
    """Adapter for Council V3 execution results.

    Extracts the full V3 trace including checkpoint, telemetry, health,
    state, verification, controller, and failure prediction histories.
    """

    @property
    def framework_name(self) -> str:
        return "council_v3"

    def _extract_single(
        self,
        raw: Dict[str, Any],
        dataset_name: str,
        model_name: str,
        experiment_id: str,
        index: int,
    ) -> ExecutionTrace:
        trace = super()._extract_single(raw, dataset_name, model_name, experiment_id, index)

        # Council agents
        council_agents: List[CouncilAgentTrace] = []
        for agent_data in raw.get("council_agents", []):
            if isinstance(agent_data, dict):
                council_agents.append(CouncilAgentTrace(
                    agent_name=agent_data.get("agent_name", ""),
                    role=agent_data.get("role", ""),
                    response=agent_data.get("response", ""),
                    latency_ms=float(agent_data.get("latency_ms", 0.0)),
                    token_usage=agent_data.get("token_usage", {}),
                    metadata=agent_data.get("metadata", {}),
                ))
        trace.council_agents = council_agents

        # Telemetry history
        trace.telemetry_history = [
            TelemetrySnapshot(
                checkpoint_index=s.get("checkpoint_index", i),
                reasoning_length=int(s.get("reasoning_length", 0)),
                latency_ms=float(s.get("latency_ms", 0.0)),
                token_count=int(s.get("token_count", 0)),
                retrieval_count=int(s.get("retrieval_count", 0)),
                tool_calls=int(s.get("tool_calls", 0)),
                entropy=float(s.get("entropy", 0.0)),
                semantic_similarity=float(s.get("semantic_similarity", 0.0)),
                loop_score=float(s.get("loop_score", 0.0)),
                reasoning_depth=int(s.get("reasoning_depth", 0)),
                checkpoint_frequency=float(s.get("checkpoint_frequency", 0.0)),
            )
            for i, s in enumerate(raw.get("telemetry_history", []))
        ]

        # Health history
        trace.health_history = [
            HealthSnapshot(
                checkpoint_index=s.get("checkpoint_index", i),
                health_score=float(s.get("health_score", 0.0)),
                dimensions=s.get("dimensions", {}),
                timestamp=float(s.get("timestamp", 0.0)),
            )
            for i, s in enumerate(raw.get("health_history", []))
        ]

        # State history
        trace.state_history = [
            StateSnapshot(
                checkpoint_index=s.get("checkpoint_index", i),
                predicted_state=s.get("predicted_state", ""),
                ground_truth_state=s.get("ground_truth_state", ""),
                state_probabilities=s.get("state_probabilities", {}),
                failure_probability=float(s.get("failure_probability", 0.0)),
                confidence=float(s.get("confidence", 0.0)),
                timestamp=float(s.get("timestamp", 0.0)),
            )
            for i, s in enumerate(raw.get("state_history", []))
        ]

        # Verification history
        trace.verification_history = [
            VerificationSnapshot(
                checkpoint_index=s.get("checkpoint_index", i),
                verified=bool(s.get("verified", True)),
                violation_names=s.get("violation_names", []),
                violation_severities=s.get("violation_severities", []),
                ground_truth_violations=s.get("ground_truth_violations", []),
                confidence=float(s.get("confidence", 0.0)),
                timestamp=float(s.get("timestamp", 0.0)),
            )
            for i, s in enumerate(raw.get("verification_history", []))
        ]

        # Controller decisions
        trace.controller_decisions = [
            ControllerSnapshot(
                checkpoint_index=s.get("checkpoint_index", i),
                action=s.get("action", ""),
                success=bool(s.get("success", True)),
                recovery_time_ms=float(s.get("recovery_time_ms", 0.0)),
                cost=float(s.get("cost", 0.0)),
                timestamp=float(s.get("timestamp", 0.0)),
            )
            for i, s in enumerate(raw.get("controller_decisions", []))
        ]

        # Failure predictions
        trace.failure_predictions = [
            FailurePredictionSnapshot(
                checkpoint_index=s.get("checkpoint_index", i),
                predicted_failure=bool(s.get("predicted_failure", False)),
                actual_failure=bool(s.get("actual_failure", False)),
                prediction_confidence=float(s.get("prediction_confidence", 0.0)),
                lead_time_steps=int(s.get("lead_time_steps", 0)),
                timestamp=float(s.get("timestamp", 0.0)),
            )
            for i, s in enumerate(raw.get("failure_predictions", []))
        ]

        # Events
        trace.interventions = raw.get("interventions", [])
        trace.recovery_events = raw.get("recovery_events", [])

        return trace


# ============================================================================
# AUTOGEN ADAPTER
# ============================================================================

class AutoGenAdapter(BaseAdapter):
    """Adapter for Microsoft AutoGen framework execution results.

    Expects the standard AutoGen conversation history format with
    ``sender``, ``content``, and ``metadata`` fields.
    """

    @property
    def framework_name(self) -> str:
        return "autogen"

    def _extract_single(
        self,
        raw: Dict[str, Any],
        dataset_name: str,
        model_name: str,
        experiment_id: str,
        index: int,
    ) -> ExecutionTrace:
        trace = super()._extract_single(raw, dataset_name, model_name, experiment_id, index)

        # Extract agent conversations as council agents
        messages = raw.get("messages", raw.get("conversation", []))
        council_agents: List[CouncilAgentTrace] = []
        for msg in messages:
            if isinstance(msg, dict) and msg.get("role") != "system":
                council_agents.append(CouncilAgentTrace(
                    agent_name=msg.get("sender", msg.get("name", "agent")),
                    role=msg.get("role", "assistant"),
                    response=msg.get("content", ""),
                    metadata=msg.get("metadata", {}),
                ))
        trace.council_agents = council_agents
        return trace


# ============================================================================
# CREWAI ADAPTER
# ============================================================================

class CrewAIAdapter(BaseAdapter):
    """Adapter for CrewAI framework execution results.

    Expects CrewAI task output format with ``agent``, ``task``, and
    ``output`` fields.
    """

    @property
    def framework_name(self) -> str:
        return "crewai"

    def _extract_single(
        self,
        raw: Dict[str, Any],
        dataset_name: str,
        model_name: str,
        experiment_id: str,
        index: int,
    ) -> ExecutionTrace:
        trace = super()._extract_single(raw, dataset_name, model_name, experiment_id, index)

        # Extract crew task outputs as council agents
        tasks = raw.get("tasks", raw.get("task_outputs", []))
        council_agents: List[CouncilAgentTrace] = []
        for task in tasks:
            if isinstance(task, dict):
                council_agents.append(CouncilAgentTrace(
                    agent_name=task.get("agent", "crew_agent"),
                    role=task.get("role", task.get("task_name", "crew_member")),
                    response=task.get("output", task.get("result", "")),
                    metadata=task.get("metadata", {}),
                ))
        trace.council_agents = council_agents
        return trace


# ============================================================================
# LANGGRAPH ADAPTER
# ============================================================================

class LangGraphAdapter(BaseAdapter):
    """Adapter for LangGraph framework execution results.

    Expects LangGraph state graph output with ``nodes``, ``edges``,
    and ``state`` fields.
    """

    @property
    def framework_name(self) -> str:
        return "langgraph"

    def _extract_single(
        self,
        raw: Dict[str, Any],
        dataset_name: str,
        model_name: str,
        experiment_id: str,
        index: int,
    ) -> ExecutionTrace:
        trace = super()._extract_single(raw, dataset_name, model_name, experiment_id, index)

        # Extract node executions as council agents
        nodes = raw.get("nodes", raw.get("node_outputs", []))
        council_agents: List[CouncilAgentTrace] = []
        for node in nodes:
            if isinstance(node, dict):
                council_agents.append(CouncilAgentTrace(
                    agent_name=node.get("node_name", node.get("name", "graph_node")),
                    role=node.get("node_type", "graph_node"),
                    response=node.get("output", node.get("result", "")),
                    metadata=node.get("metadata", {}),
                ))
        trace.council_agents = council_agents
        return trace


# ============================================================================
# ADAPTER REGISTRY
# ============================================================================

ADAPTER_REGISTRY: Dict[str, type[BaseAdapter]] = {
    "single_slm": SingleSLMAdapter,
    "council_v2": CouncilV2Adapter,
    "council_v3": CouncilV3Adapter,
    "autogen": AutoGenAdapter,
    "crewai": CrewAIAdapter,
    "langgraph": LangGraphAdapter,
}


def get_adapter(framework_name: str) -> BaseAdapter:
    """Instantiate a framework adapter by name.

    Raises ``AdapterError`` if the framework is not registered.
    """
    cls = ADAPTER_REGISTRY.get(framework_name.lower())
    if cls is None:
        raise AdapterError(
            f"Unknown framework '{framework_name}'. Available: {list(ADAPTER_REGISTRY.keys())}",
            details={"requested": framework_name, "available": list(ADAPTER_REGISTRY.keys())},
        )
    return cls()
