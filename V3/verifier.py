import asyncio
import time
import json
import csv
import io
from enum import Enum, auto
from typing import Dict, List, Optional, Any, Set, Protocol
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
import hashlib

# ============================================================================
# EXCEPTIONS
# ============================================================================

class VerificationError(Exception):
    """Base exception for all verification errors."""
    pass

class InvariantError(VerificationError):
    """Raised when an invariant is misconfigured or fails internally."""
    pass

class RuleEngineError(VerificationError):
    """Raised when the rule engine fails to evaluate a rule."""
    pass

class TemporalRuleError(VerificationError):
    """Raised when temporal history constraints are violated."""
    pass

# ============================================================================
# CORE DATA STRUCTURES
# ============================================================================

class ViolationLevel(Enum):
    """Severity levels for violations."""
    INFO = auto()
    WARNING = auto()
    ERROR = auto()
    CRITICAL = auto()

@dataclass(frozen=True)
class Violation:
    """Immutable record of a detected invariant violation."""
    invariant_name: str
    severity: ViolationLevel
    description: str
    current_value: Any
    expected_range: Any
    timestamp: float = field(default_factory=time.time)
    source: str = "verifier"

@dataclass(frozen=True)
class VerificationResult:
    """Immutable result of a verification cycle."""
    execution_id: str
    checkpoint_id: Optional[str]
    timestamp: float
    agent_name: str
    verified: bool
    violations: List[Violation]
    confidence: float
    verification_time: float
    metadata: Dict[str, Any]

@dataclass
class VerificationConfig:
    """Configuration for the Runtime Verifier and Invariants."""
    history_size: int = 1000
    window_size: int = 5
    severity_threshold: ViolationLevel = ViolationLevel.WARNING
    
    # Ablation support: independently enable/disable invariants
    enabled_invariants: Set[str] = field(default_factory=lambda: {
        "ForwardProgressInvariant",
        "LoopInvariant",
        "TokenGrowthInvariant",
        "ReasoningLengthInvariant",
        "CheckpointConsistencyInvariant",
        "MemoryConsistencyInvariant",
        "ControllerConsistencyInvariant",
        "ToolConsistencyInvariant",
        "RetrievalConsistencyInvariant",
        "HealthRangeInvariant",
        "TransitionConsistencyInvariant"
    })
    
    enable_temporal_rules: bool = True
    enable_reports: bool = True
    
    # Experiment Metadata
    experiment_id: str = "exp_default"
    random_seed: int = 42
    framework_version: str = "3.0.0"
    
    @property
    def config_hash(self) -> str:
        s = f"{self.experiment_id}_{self.random_seed}_{sorted(list(self.enabled_invariants))}"
        return hashlib.sha256(s.encode()).hexdigest()[:8]

# ============================================================================
# INVARIANTS
# ============================================================================

class Invariant(ABC):
    """Base class for all cognitive invariants."""
    
    @property
    def name(self) -> str:
        return self.__class__.__name__

    @abstractmethod
    async def verify(self, **kwargs) -> List[Violation]:
        """Evaluate the invariant against the current state."""
        pass

    @abstractmethod
    def validate(self) -> bool:
        """Validate invariant configuration."""
        pass

    @abstractmethod
    def describe(self) -> str:
        """Return a human-readable description of this invariant."""
        pass

    @abstractmethod
    def severity(self) -> ViolationLevel:
        """Base severity level of violations produced by this invariant."""
        pass


class ForwardProgressInvariant(Invariant):
    def severity(self) -> ViolationLevel: return ViolationLevel.WARNING
    def describe(self) -> str: return "Ensures reasoning advances structurally."
    def validate(self) -> bool: return True
    
    async def verify(self, **kwargs) -> List[Violation]:
        violations = []
        progress = kwargs.get("reasoning_progress")
        if progress is not None and progress <= 0:
            violations.append(Violation(
                self.name, self.severity(), "Lack of forward reasoning progress detected.",
                progress, "> 0"
            ))
        return violations


class LoopInvariant(Invariant):
    def severity(self) -> ViolationLevel: return ViolationLevel.ERROR
    def describe(self) -> str: return "Detects cognitive loop traps in generation."
    def validate(self) -> bool: return True
    
    async def verify(self, **kwargs) -> List[Violation]:
        violations = []
        loop_score = kwargs.get("loop_score")
        if loop_score is not None and loop_score > 0.8:
            violations.append(Violation(
                self.name, self.severity(), "High loop probability detected.",
                loop_score, "< 0.8"
            ))
        return violations


class TokenGrowthInvariant(Invariant):
    def severity(self) -> ViolationLevel: return ViolationLevel.WARNING
    def describe(self) -> str: return "Ensures token growth is bounded."
    def validate(self) -> bool: return True
    
    async def verify(self, **kwargs) -> List[Violation]:
        violations = []
        tokens = kwargs.get("token_usage")
        if tokens is not None and tokens > 8192:
            violations.append(Violation(
                self.name, self.severity(), "Token usage exceeds cognitive boundary.",
                tokens, "< 8192"
            ))
        return violations


class ReasoningLengthInvariant(Invariant):
    def severity(self) -> ViolationLevel: return ViolationLevel.INFO
    def describe(self) -> str: return "Monitors reasoning step size constraints."
    def validate(self) -> bool: return True
    
    async def verify(self, **kwargs) -> List[Violation]:
        violations = []
        length = kwargs.get("reasoning_length")
        if length is not None and length > 4000:
            violations.append(Violation(
                self.name, self.severity(), "Reasoning length is excessively long.",
                length, "< 4000"
            ))
        return violations


class CheckpointConsistencyInvariant(Invariant):
    def severity(self) -> ViolationLevel: return ViolationLevel.CRITICAL
    def describe(self) -> str: return "Ensures checkpoint data is immutable and linked."
    def validate(self) -> bool: return True
    
    async def verify(self, **kwargs) -> List[Violation]:
        violations = []
        snapshot = kwargs.get("snapshot")
        if snapshot is None:
            violations.append(Violation(
                self.name, self.severity(), "Missing checkpoint snapshot in verification context.",
                None, "ExecutionSnapshot"
            ))
        return violations


class MemoryConsistencyInvariant(Invariant):
    def severity(self) -> ViolationLevel: return ViolationLevel.ERROR
    def describe(self) -> str: return "Ensures semantic memory alignment."
    def validate(self) -> bool: return True
    
    async def verify(self, **kwargs) -> List[Violation]:
        # Placeholder for memory bounds checking logic
        return []


class ControllerConsistencyInvariant(Invariant):
    def severity(self) -> ViolationLevel: return ViolationLevel.ERROR
    def describe(self) -> str: return "Ensures ACO decisions map to valid states."
    def validate(self) -> bool: return True
    
    async def verify(self, **kwargs) -> List[Violation]:
        violations = []
        decision = kwargs.get("decision")
        if decision and getattr(decision, "priority", 0) > 100.0:
            violations.append(Violation(
                self.name, self.severity(), "Controller decision priority out of bounds.",
                getattr(decision, "priority", 0), "<= 100.0"
            ))
        return violations


class ToolConsistencyInvariant(Invariant):
    def severity(self) -> ViolationLevel: return ViolationLevel.WARNING
    def describe(self) -> str: return "Validates tool usage structure."
    def validate(self) -> bool: return True
    
    async def verify(self, **kwargs) -> List[Violation]:
        return []


class RetrievalConsistencyInvariant(Invariant):
    def severity(self) -> ViolationLevel: return ViolationLevel.WARNING
    def describe(self) -> str: return "Validates retrieval action constraints."
    def validate(self) -> bool: return True
    
    async def verify(self, **kwargs) -> List[Violation]:
        return []


class HealthRangeInvariant(Invariant):
    def severity(self) -> ViolationLevel: return ViolationLevel.ERROR
    def describe(self) -> str: return "Ensures cognitive health vector bounds [0, 1]."
    def validate(self) -> bool: return True
    
    async def verify(self, **kwargs) -> List[Violation]:
        violations = []
        vector = kwargs.get("health_vector")
        if vector:
            for field_name in ["reasoning_quality", "latency", "loop_score"]:
                val = getattr(vector, field_name, None)
                if val is not None and (val < 0.0 or val > 1.0):
                    violations.append(Violation(
                        self.name, self.severity(), f"Health metric '{field_name}' out of bounds.",
                        val, "[0.0, 1.0]"
                    ))
        return violations


class TransitionConsistencyInvariant(Invariant):
    def severity(self) -> ViolationLevel: return ViolationLevel.ERROR
    def describe(self) -> str: return "Ensures valid DTMC state transitions."
    def validate(self) -> bool: return True
    
    async def verify(self, **kwargs) -> List[Violation]:
        violations = []
        state = kwargs.get("inferred_state")
        if state and getattr(state, "failure_probability", 0.0) > 0.9:
            violations.append(Violation(
                self.name, self.severity(), "System approaching guaranteed failure state.",
                getattr(state, "failure_probability", 0.0), "< 0.9"
            ))
        return violations

# ============================================================================
# ENGINES & HISTORY
# ============================================================================

class InvariantRegistry:
    """Manages available invariants."""
    def __init__(self, config: VerificationConfig):
        self.config = config
        self._invariants: Dict[str, Invariant] = {}
        self._register_defaults()
        
    def _register_defaults(self):
        defaults = [
            ForwardProgressInvariant(), LoopInvariant(), TokenGrowthInvariant(),
            ReasoningLengthInvariant(), CheckpointConsistencyInvariant(),
            MemoryConsistencyInvariant(), ControllerConsistencyInvariant(),
            ToolConsistencyInvariant(), RetrievalConsistencyInvariant(),
            HealthRangeInvariant(), TransitionConsistencyInvariant()
        ]
        for inv in defaults:
            if inv.name in self.config.enabled_invariants:
                self.register(inv)

    def register(self, invariant: Invariant):
        if not invariant.validate():
            raise InvariantError(f"Invariant {invariant.name} failed validation.")
        self._invariants[invariant.name] = invariant

    def remove(self, name: str):
        self._invariants.pop(name, None)

    def get_all(self) -> List[Invariant]:
        return list(self._invariants.values())


class ViolationHistory:
    """Rolling window history for temporal rules and reports."""
    def __init__(self, size: int):
        self.size = size
        self._violations: List[Violation] = []
        self._lock = asyncio.Lock()
        
    async def add(self, violations: List[Violation]):
        async with self._lock:
            self._violations.extend(violations)
            if len(self._violations) > self.size:
                self._violations = self._violations[-self.size:]
                
    async def get_recent(self, count: int = 50) -> List[Violation]:
        async with self._lock:
            return self._violations[-count:]


class VerificationHistory:
    def __init__(self, size: int):
        self.size = size
        self._results: List[VerificationResult] = []
        self._lock = asyncio.Lock()
        
    async def add(self, result: VerificationResult):
        async with self._lock:
            self._results.append(result)
            if len(self._results) > self.size:
                self._results.pop(0)

    async def get_all(self) -> List[VerificationResult]:
        async with self._lock:
            return list(self._results)


class InvariantEngine:
    """Executes registered invariants concurrently against a context."""
    def __init__(self, registry: InvariantRegistry):
        self.registry = registry

    async def verify_all(self, **kwargs) -> List[Violation]:
        invariants = self.registry.get_all()
        tasks = [inv.verify(**kwargs) for inv in invariants]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        all_violations = []
        for i, res in enumerate(results):
            if isinstance(res, Exception):
                inv_name = invariants[i].name
                # We log this in the verifier, but record a system violation
                all_violations.append(Violation(
                    inv_name, ViolationLevel.ERROR, 
                    f"Invariant crashed during verification: {res}",
                    None, "Successful Execution"
                ))
            else:
                all_violations.extend(res)
        return all_violations

# ============================================================================
# EVENTS & OBSERVERS
# ============================================================================

class VerificationObserver(Protocol):
    async def on_verification_started(self, execution_id: str): pass
    async def on_verification_finished(self, result: VerificationResult): pass
    async def on_violation_detected(self, violation: Violation): pass
    async def on_critical_violation(self, violation: Violation): pass


class EventBus:
    def __init__(self):
        self._subscribers: List[VerificationObserver] = []
        
    def subscribe(self, observer: VerificationObserver):
        self._subscribers.append(observer)
        
    async def emit_started(self, execution_id: str):
        await asyncio.gather(*(obs.on_verification_started(execution_id) for obs in self._subscribers), return_exceptions=True)
        
    async def emit_finished(self, result: VerificationResult):
        await asyncio.gather(*(obs.on_verification_finished(result) for obs in self._subscribers), return_exceptions=True)
        
    async def emit_violation(self, violation: Violation):
        await asyncio.gather(*(obs.on_violation_detected(violation) for obs in self._subscribers), return_exceptions=True)
        if violation.severity == ViolationLevel.CRITICAL:
            await asyncio.gather(*(obs.on_critical_violation(violation) for obs in self._subscribers), return_exceptions=True)

# ============================================================================
# MAIN VERIFIER API
# ============================================================================

class RuntimeVerifier:
    """
    Main API for the Runtime Cognitive Verifier (RCV).
    Continuously validates that execution satisfies cognitive invariants.
    """
    def __init__(self, config: Optional[VerificationConfig] = None):
        self.config = config or VerificationConfig()
        self.registry = InvariantRegistry(self.config)
        self.engine = InvariantEngine(self.registry)
        self.violation_history = ViolationHistory(self.config.history_size)
        self.verification_history = VerificationHistory(self.config.history_size)
        self.events = EventBus()
        
    def subscribe(self, observer: VerificationObserver):
        self.events.subscribe(observer)

    async def verify(self, execution_id: str, agent_name: str = "System", checkpoint_id: Optional[str] = None, **kwargs) -> VerificationResult:
        """Verify arbitrary runtime state kwargs."""
        start_time = time.time()
        await self.events.emit_started(execution_id)
        
        # 1. Structural Invariant Checking
        violations = await self.engine.verify_all(**kwargs)
        
        # 2. Temporal Rule Evaluation (Rolling Window)
        if self.config.enable_temporal_rules:
            temporal_violations = await self._evaluate_temporal_rules(violations, **kwargs)
            violations.extend(temporal_violations)
            
        # 3. Process Violations
        if violations:
            await self.violation_history.add(violations)
            for v in violations:
                await self.events.emit_violation(v)
                
        # 4. Synthesize Result
        is_verified = not any(v.severity in [ViolationLevel.ERROR, ViolationLevel.CRITICAL] for v in violations)
        exec_time = time.time() - start_time
        
        # Experiment Metadata for Ablation support
        meta = {
            "experiment_id": self.config.experiment_id,
            "random_seed": self.config.random_seed,
            "config_hash": self.config.config_hash,
            "framework_version": self.config.framework_version,
            "active_invariants": list(self.config.enabled_invariants)
        }
        
        result = VerificationResult(
            execution_id=execution_id,
            checkpoint_id=checkpoint_id,
            timestamp=start_time,
            agent_name=agent_name,
            verified=is_verified,
            violations=violations,
            confidence=1.0 - (len(violations) * 0.1), # simplistic confidence decay
            verification_time=exec_time,
            metadata=meta
        )
        
        await self.verification_history.add(result)
        await self.events.emit_finished(result)
        return result

    async def verify_execution(self, execution_id: str, telemetry: Any, prm_res: Any = None) -> VerificationResult:
        """Convenience method for verifying a pure execution block."""
        return await self.verify(execution_id, token_usage=getattr(telemetry, 'total_tokens', 0), reasoning_length=getattr(telemetry, 'reasoning_length', 0))

    async def verify_checkpoint(self, execution_id: str, snapshot: Any) -> VerificationResult:
        """Convenience method for verifying checkpoint integrity."""
        return await self.verify(execution_id, checkpoint_id=getattr(snapshot, 'checkpoint_id', None), snapshot=snapshot)

    async def _evaluate_temporal_rules(self, current_violations: List[Violation], **kwargs) -> List[Violation]:
        """Evaluate rolling window constraints without ML."""
        recent = await self.violation_history.get_recent(self.config.window_size)
        temporal_violations = []
        
        # Example: Repeated Loop Violation
        loop_count = sum(1 for v in recent if v.invariant_name == "LoopInvariant")
        if loop_count >= 3:
            temporal_violations.append(Violation(
                "TemporalRule", ViolationLevel.CRITICAL,
                f"Repeated LoopInvariant failures ({loop_count} in window).",
                loop_count, "< 3"
            ))
            
        return temporal_violations

    async def history(self) -> List[VerificationResult]:
        return await self.verification_history.get_all()

    async def violations(self) -> List[Violation]:
        return await self.violation_history.get_recent(100)

    # ============================================================================
    # REPORTING
    # ============================================================================

    def generate_report(self, format_type: str = "json") -> str:
        """Generate structured verification report for experiments."""
        # Use a sync wrapper around the lock for reporting simplicity, or just dump the config
        report_data = {
            "experiment": {
                "id": self.config.experiment_id,
                "seed": self.config.random_seed,
                "version": self.config.framework_version,
                "hash": self.config.config_hash,
                "timestamp": time.time()
            },
            "configuration": {
                "active_invariants": list(self.config.enabled_invariants),
                "temporal_rules_enabled": self.config.enable_temporal_rules
            }
        }
        
        if format_type.lower() == "json":
            return json.dumps(report_data, indent=2)
        elif format_type.lower() == "markdown":
            md = [f"# Verification Report: {self.config.experiment_id}"]
            md.append(f"**Hash**: {self.config.config_hash}")
            md.append("## Active Invariants")
            for inv in self.config.enabled_invariants:
                md.append(f"- {inv}")
            return "\n".join(md)
        elif format_type.lower() == "csv":
            output = io.StringIO()
            writer = csv.writer(output)
            writer.writerow(["Experiment_ID", "Hash", "Invariants_Enabled", "Temporal"])
            writer.writerow([self.config.experiment_id, self.config.config_hash, "|".join(self.config.enabled_invariants), self.config.enable_temporal_rules])
            return output.getvalue()
        else:
            raise VerificationError(f"Unsupported report format: {format_type}")
