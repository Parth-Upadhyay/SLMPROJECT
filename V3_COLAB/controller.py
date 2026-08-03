"""
Adaptive Cognitive Orchestrator (ACO)
=====================================

The Adaptive Cognitive Orchestrator acts as the runtime decision layer.
It monitors probabilistic cognitive state estimates (from PCSE) and selects
interventions to maximize successful task completion while minimizing computational cost.

The ACO NEVER evaluates reasoning quality, computes telemetry, or estimates hidden states.
It ONLY selects the runtime intervention and publishes the decision.
The actual execution of the intervention is handled by the Council Pipeline.
"""

import asyncio
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Awaitable, Callable, Dict, List, Optional, Protocol, Union

from V3_COLAB.state_estimator import StateDistribution, HiddenState

logger = logging.getLogger("ACO")


# ============================================================================
# EXCEPTIONS
# ============================================================================

class ControllerError(Exception):
    """Base exception for all ACO operations."""
    pass

class PolicyError(ControllerError):
    """Raised when policy evaluation fails."""
    pass

class ActionValidationError(ControllerError):
    """Raised when an intervention is invalid for the current context."""
    pass

class CooldownViolationError(ActionValidationError):
    """Raised when attempting an action that is currently on cooldown."""
    pass

class RollbackUnavailableError(ActionValidationError):
    """Raised when a rollback is requested but none are available or limits exceeded."""
    pass


# ============================================================================
# ENUMS & DATA MODELS
# ============================================================================

class InterventionAction(str, Enum):
    """All supported runtime interventions."""
    CONTINUE = "CONTINUE"
    SPAWN_SKEPTIC = "SPAWN_SKEPTIC"
    REQUEST_REPLAN = "REQUEST_REPLAN"
    REQUEST_RETRIEVAL = "REQUEST_RETRIEVAL"
    ROLLBACK_CHECKPOINT = "ROLLBACK_CHECKPOINT"
    INCREASE_REASONING_BUDGET = "INCREASE_REASONING_BUDGET"
    REDUCE_REASONING_BUDGET = "REDUCE_REASONING_BUDGET"
    RETRY_TOOL = "RETRY_TOOL"
    TERMINATE_EXECUTION = "TERMINATE_EXECUTION"
    ESCALATE_TO_SYNTHESIZER = "ESCALATE_TO_SYNTHESIZER"
    NO_ACTION = "NO_ACTION"


@dataclass(frozen=True)
class ActionCostModel:
    """Configurable static heuristic costs for interventions."""
    additional_tokens: float
    expected_runtime_overhead: float
    expected_tool_calls: float
    expected_retrieval_ops: float
    memory_impact: float


@dataclass(frozen=True)
class InterventionDecision:
    """Ranked intervention output."""
    action: InterventionAction
    priority: float  # Higher is better
    estimated_benefit: float
    estimated_cost: float
    confidence: float
    explanation: str


@dataclass
class ControllerConfig:
    """Configuration for ACO policies, limits, and cost heuristics."""
    failure_threshold: float = 0.80
    planning_threshold: float = 0.60
    hallucination_threshold: float = 0.70
    
    rollback_enabled: bool = True
    retrieval_enabled: bool = True
    replanning_enabled: bool = True
    
    max_rollbacks: int = 3
    max_retries: int = 5
    cooldown_seconds: float = 10.0
    
    enable_cost_model: bool = True
    
    # Default static heuristic cost registry per action
    costs: Dict[InterventionAction, ActionCostModel] = field(default_factory=lambda: {
        InterventionAction.CONTINUE: ActionCostModel(0, 0, 0, 0, 0),
        InterventionAction.NO_ACTION: ActionCostModel(0, 0, 0, 0, 0),
        InterventionAction.ROLLBACK_CHECKPOINT: ActionCostModel(500, 2.0, 0, 0, 100),
        InterventionAction.REQUEST_REPLAN: ActionCostModel(1000, 5.0, 0, 0, 200),
        InterventionAction.SPAWN_SKEPTIC: ActionCostModel(2000, 10.0, 1, 1, 500),
        InterventionAction.REQUEST_RETRIEVAL: ActionCostModel(500, 3.0, 1, 1, 300),
        InterventionAction.TERMINATE_EXECUTION: ActionCostModel(0, 0, 0, 0, 0),
    })
    
    def get_cost(self, action: InterventionAction) -> float:
        """Calculates a normalized single scalar cost from the heuristic model."""
        if not self.enable_cost_model or action not in self.costs:
            return 0.0
        c = self.costs[action]
        # Extremely simplified scalar conversion for ranking (can be tuned)
        return (c.additional_tokens * 0.001) + (c.expected_runtime_overhead * 0.1)


# ============================================================================
# POLICY ENGINE
# ============================================================================

class Policy(Protocol):
    """Protocol for generating candidate actions from state distributions."""
    async def evaluate(self, dist: StateDistribution) -> List[InterventionDecision]:
        ...


class ThresholdPolicy:
    """Default policy mapping state thresholds directly to interventions."""
    def __init__(self, config: ControllerConfig):
        self.config = config

    async def evaluate(self, dist: StateDistribution) -> List[InterventionDecision]:
        candidates = []
        
        # 1. Failure check
        if dist.failure_probability >= self.config.failure_threshold and self.config.rollback_enabled:
            candidates.append(InterventionDecision(
                action=InterventionAction.ROLLBACK_CHECKPOINT,
                priority=100.0,
                estimated_benefit=0.9,
                estimated_cost=0.0,  # Will be populated by planner
                confidence=dist.transition_confidence,
                explanation=f"Failure probability {dist.failure_probability:.2f} exceeds threshold."
            ))
            
        # 2. Planning Drift check
        prob_drift = dist.state_probabilities.get(HiddenState.PLANNING_DRIFT, 0.0)
        if prob_drift >= self.config.planning_threshold and self.config.replanning_enabled:
            candidates.append(InterventionDecision(
                action=InterventionAction.REQUEST_REPLAN,
                priority=80.0,
                estimated_benefit=0.7,
                estimated_cost=0.0,
                confidence=dist.transition_confidence,
                explanation=f"Planning drift probability {prob_drift:.2f} exceeds threshold."
            ))

        # 3. Hallucination Risk check
        prob_hallucination = dist.state_probabilities.get(HiddenState.HALLUCINATION_RISK, 0.0)
        if prob_hallucination >= self.config.hallucination_threshold and self.config.retrieval_enabled:
            candidates.append(InterventionDecision(
                action=InterventionAction.REQUEST_RETRIEVAL,
                priority=70.0,
                estimated_benefit=0.8,
                estimated_cost=0.0,
                confidence=dist.transition_confidence,
                explanation=f"Hallucination probability {prob_hallucination:.2f} exceeds threshold."
            ))

        # 4. Healthy / Default
        prob_healthy = dist.state_probabilities.get(HiddenState.HEALTHY, 0.0)
        if prob_healthy >= 0.80:
            candidates.append(InterventionDecision(
                action=InterventionAction.CONTINUE,
                priority=50.0,
                estimated_benefit=1.0,
                estimated_cost=0.0,
                confidence=dist.transition_confidence,
                explanation=f"System is healthy ({prob_healthy:.2f})."
            ))

        if not candidates:
            candidates.append(InterventionDecision(
                action=InterventionAction.NO_ACTION,
                priority=10.0,
                estimated_benefit=0.0,
                estimated_cost=0.0,
                confidence=dist.transition_confidence,
                explanation="No thresholds met. Defaulting to NO_ACTION."
            ))
            
        return candidates


class PolicyRegistry:
    """Dependency Injection registry for dynamically loading policies."""
    
    def __init__(self, config: ControllerConfig):
        self.config = config
        self._registry: Dict[str, Policy] = {}
        # Register default
        self.register("threshold", ThresholdPolicy(self.config))
        self._default = "threshold"

    def register(self, name: str, policy: Policy) -> None:
        self._registry[name] = policy

    def remove(self, name: str) -> None:
        if name in self._registry:
            del self._registry[name]

    def default_policy(self) -> Policy:
        return self._registry[self._default]

    def get_policy(self, name: str) -> Policy:
        if name not in self._registry:
            raise PolicyError(f"Policy '{name}' not found.")
        return self._registry[name]


# ============================================================================
# INTERVENTION PLANNER
# ============================================================================

class InterventionPlanner:
    """Applies ActionCostModel heuristics and sorts interventions by ROI."""
    
    def __init__(self, config: ControllerConfig):
        self.config = config

    def rank(self, candidates: List[InterventionDecision]) -> List[InterventionDecision]:
        """Rank candidates adjusting priority based on cost model."""
        ranked = []
        for c in candidates:
            cost = self.config.get_cost(c.action)
            # Simple ROI ranking: Priority + (Benefit * 10) - Cost
            # Weighted by confidence
            roi = (c.priority + (c.estimated_benefit * 20.0) - (cost * 10.0)) * c.confidence
            
            ranked.append(InterventionDecision(
                action=c.action,
                priority=roi,
                estimated_benefit=c.estimated_benefit,
                estimated_cost=cost,
                confidence=c.confidence,
                explanation=c.explanation
            ))
            
        # Sort descending by priority
        ranked.sort(key=lambda x: x.priority, reverse=True)
        return ranked


# ============================================================================
# VALIDATORS AND COOLDOWNS
# ============================================================================

class ActionValidator:
    """Enforces cooldown rules and limits per agent."""
    
    def __init__(self, config: ControllerConfig):
        self.config = config
        self._last_action_time: Dict[str, float] = {}
        self._rollback_counts: Dict[str, int] = {}
        self._lock = asyncio.Lock()

    async def validate(self, execution_id: str, action: InterventionAction) -> None:
        """Raises ActionValidationError if the action violates constraints."""
        async with self._lock:
            now = time.time()
            
            # Check cooldown
            if action not in (InterventionAction.CONTINUE, InterventionAction.NO_ACTION):
                last_time = self._last_action_time.get(execution_id, 0)
                if now - last_time < self.config.cooldown_seconds:
                    raise CooldownViolationError(f"Action {action.value} on cooldown for {execution_id}.")
            
            # Check limits
            if action == InterventionAction.ROLLBACK_CHECKPOINT:
                count = self._rollback_counts.get(execution_id, 0)
                if count >= self.config.max_rollbacks:
                    raise RollbackUnavailableError(f"Max rollbacks ({self.config.max_rollbacks}) reached for {execution_id}.")

    async def record_execution(self, execution_id: str, action: InterventionAction) -> None:
        """Mark action as executed for rate limiting."""
        async with self._lock:
            if action not in (InterventionAction.CONTINUE, InterventionAction.NO_ACTION):
                self._last_action_time[execution_id] = time.time()
            if action == InterventionAction.ROLLBACK_CHECKPOINT:
                self._rollback_counts[execution_id] = self._rollback_counts.get(execution_id, 0) + 1


# ============================================================================
# HISTORIES
# ============================================================================

class ActionHistory:
    """Thread-safe ledger of executed actions."""
    def __init__(self):
        self._history: Dict[str, List[Dict[str, Any]]] = {}
        self._lock = asyncio.Lock()

    async def record(self, execution_id: str, action: InterventionAction, success: bool) -> None:
        async with self._lock:
            if execution_id not in self._history:
                self._history[execution_id] = []
            self._history[execution_id].append({
                "timestamp": time.time(),
                "action": action.value,
                "success": success
            })

    async def get(self, execution_id: str) -> List[Dict[str, Any]]:
        async with self._lock:
            return list(self._history.get(execution_id, []))


class DecisionHistory:
    """Thread-safe ledger of ACO decisions and alternative options."""
    def __init__(self):
        self._history: Dict[str, List[Dict[str, Any]]] = {}
        self._lock = asyncio.Lock()

    async def record(self, execution_id: str, state: HiddenState, selected: InterventionDecision, alternatives: List[InterventionDecision]) -> None:
        async with self._lock:
            if execution_id not in self._history:
                self._history[execution_id] = []
            self._history[execution_id].append({
                "timestamp": time.time(),
                "observed_state": state.value,
                "selected_action": selected.action.value,
                "reason": selected.explanation,
                "alternatives": [a.action.value for a in alternatives]
            })

    async def get(self, execution_id: str) -> List[Dict[str, Any]]:
        async with self._lock:
            return list(self._history.get(execution_id, []))


# ============================================================================
# OBSERVER PATTERN (EVENT BUS)
# ============================================================================

ControllerObserverCallback = Callable[[str, InterventionDecision], Union[None, Awaitable[None]]]


class ControllerEventBus:
    """Event bus for publishing ACO decisions to the Council."""
    def __init__(self):
        self._subscribers: List[ControllerObserverCallback] = []
        self._lock = asyncio.Lock()

    async def subscribe(self, callback: ControllerObserverCallback) -> None:
        async with self._lock:
            if callback not in self._subscribers:
                self._subscribers.append(callback)

    async def publish(self, execution_id: str, decision: InterventionDecision) -> None:
        async with self._lock:
            subs = list(self._subscribers)
        for sub in subs:
            try:
                res = sub(execution_id, decision)
                if asyncio.iscoroutine(res):
                    await res
            except Exception as e:
                logger.error(f"ControllerEventBus subscriber failed: {e}")


# ============================================================================
# MAIN API
# ============================================================================

class AdaptiveCognitiveOrchestrator:
    """
    Main API for the Adaptive Cognitive Orchestrator.
    Evaluates probabilistic states, ranks interventions, enforces cooldowns, 
    and publishes decisions to the execution layer.
    """
    
    def __init__(self, config: Optional[ControllerConfig] = None):
        self.config = config or ControllerConfig()
        self.registry = PolicyRegistry(self.config)
        self.planner = InterventionPlanner(self.config)
        self.validator = ActionValidator(self.config)
        self.action_history = ActionHistory()
        self.decision_history = DecisionHistory()
        self.events = ControllerEventBus()

    async def rank_actions(self, dist: StateDistribution, policy_name: Optional[str] = None) -> List[InterventionDecision]:
        """Evaluate distribution against policy and rank candidates by cost/benefit."""
        policy = self.registry.get_policy(policy_name) if policy_name else self.registry.default_policy()
        
        try:
            candidates = await policy.evaluate(dist)
            ranked = self.planner.rank(candidates)
            return ranked
        except Exception as e:
            raise PolicyError(f"Policy evaluation failed: {e}")

    async def decide(self, execution_id: str, dist: StateDistribution, policy_name: Optional[str] = None) -> InterventionDecision:
        """Find the highest-ranked valid intervention without executing or publishing it."""
        ranked = await self.rank_actions(dist, policy_name)
        
        valid_decision = None
        alternatives = []
        
        for decision in ranked:
            try:
                await self.validator.validate(execution_id, decision.action)
                if not valid_decision:
                    valid_decision = decision
                else:
                    alternatives.append(decision)
            except ActionValidationError as e:
                logger.debug(f"Action {decision.action} rejected during validation: {e}")
                
        if not valid_decision:
            valid_decision = InterventionDecision(
                action=InterventionAction.NO_ACTION,
                priority=0.0,
                estimated_benefit=0.0,
                estimated_cost=0.0,
                confidence=1.0,
                explanation="All candidate actions failed validation (e.g. cooldown/limits)."
            )

        # Record decision logic
        await self.decision_history.record(execution_id, dist.current_state, valid_decision, alternatives)
        return valid_decision

    async def execute_policy(self, execution_id: str, dist: StateDistribution, policy_name: Optional[str] = None) -> InterventionDecision:
        """
        Decide on the best intervention, record it as 'executed' (from the ACO perspective), 
        and publish the 'DecisionMade' event to the Council pipeline.
        ACO does NOT invoke the LLMs itself.
        """
        decision = await self.decide(execution_id, dist, policy_name)
        
        # Mark action as issued for cooldown tracking
        await self.validator.record_execution(execution_id, decision.action)
        
        # Also log it in the action history assuming immediate dispatch
        await self.action_history.record(execution_id, decision.action, success=True)
        
        # Publish event for the Council to consume
        await self.events.publish(execution_id, decision)
        
        logger.info(f"ACO dispatched decision for '{execution_id}': {decision.action.value} | Reason: {decision.explanation}")
        return decision

    async def history(self, execution_id: str) -> Dict[str, Any]:
        """Retrieve both action and decision histories."""
        return {
            "actions": await self.action_history.get(execution_id),
            "decisions": await self.decision_history.get(execution_id)
        }
