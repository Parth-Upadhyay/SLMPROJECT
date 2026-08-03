"""
V2 Council Mode Consensus Framework
Heterogeneous multi-agent consensus pipeline with intelligent triage, parallel expert generation, and structured synthesis.
"""

from .council import (
    TriageAgent,
    CouncilSwarm,
    Synthesizer,
    CouncilPipeline
)

__all__ = [
    "TriageAgent",
    "CouncilSwarm",
    "Synthesizer",
    "CouncilPipeline"
]
