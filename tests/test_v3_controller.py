import asyncio
import os
import time

from V3.state_estimator import StateDistribution, HiddenState
from V3.controller import (
    AdaptiveCognitiveOrchestrator,
    ControllerConfig,
    InterventionAction,
    InterventionDecision
)

def mock_dist(
    failure: float, 
    drift: float = 0.0, 
    hallucination: float = 0.0, 
    healthy: float = 0.0,
    current_state: HiddenState = HiddenState.HEALTHY
) -> StateDistribution:
    return StateDistribution(
        current_state=current_state,
        state_probabilities={
            HiddenState.HEALTHY: healthy,
            HiddenState.PLANNING_DRIFT: drift,
            HiddenState.HALLUCINATION_RISK: hallucination,
            HiddenState.MINOR_DEVIATION: 0.0,
            HiddenState.RECOVERY: 0.0,
            HiddenState.FAILURE: failure,
        },
        failure_probability=failure,
        transition_confidence=0.9,
        timestamp=time.time()
    )


async def test_threshold_policy_eval():
    config = ControllerConfig(
        failure_threshold=0.8,
        planning_threshold=0.6,
        hallucination_threshold=0.7
    )
    aco = AdaptiveCognitiveOrchestrator(config)

    # High failure prob -> ROLLBACK
    dist = mock_dist(failure=0.85)
    decision = await aco.decide("exec_1", dist)
    assert decision.action == InterventionAction.ROLLBACK_CHECKPOINT
    assert decision.priority > 50.0

    # High drift prob -> REPLAN
    dist2 = mock_dist(failure=0.1, drift=0.65)
    decision2 = await aco.decide("exec_2", dist2)
    assert decision2.action == InterventionAction.REQUEST_REPLAN

    # Healthy -> CONTINUE
    dist3 = mock_dist(failure=0.1, healthy=0.9)
    decision3 = await aco.decide("exec_3", dist3)
    assert decision3.action == InterventionAction.CONTINUE


async def test_action_cost_model_ranking():
    config = ControllerConfig()
    aco = AdaptiveCognitiveOrchestrator(config)
    
    # We create a distribution that triggers multiple thresholds by making them all high
    # Actually ThresholdPolicy appends all thresholds met to the candidates list!
    dist = mock_dist(failure=0.85, drift=0.85, hallucination=0.85)
    
    # Let's inspect the raw ranked actions
    ranked = await aco.rank_actions(dist)
    
    # We should have Rollback, Replan, and Retrieval candidates.
    assert len(ranked) >= 3
    # Check that they are sorted by priority (descending)
    priorities = [r.priority for r in ranked]
    assert priorities == sorted(priorities, reverse=True)


async def test_cooldowns_and_limits():
    config = ControllerConfig(cooldown_seconds=0.5, max_rollbacks=2)
    aco = AdaptiveCognitiveOrchestrator(config)
    
    dist = mock_dist(failure=0.9)
    
    # First rollback execution should succeed
    d1 = await aco.execute_policy("exec_limits", dist)
    assert d1.action == InterventionAction.ROLLBACK_CHECKPOINT
    
    # Immediate second execution should hit the cooldown, defaulting to NO_ACTION
    d2 = await aco.execute_policy("exec_limits", dist)
    assert d2.action == InterventionAction.NO_ACTION
    assert "cooldown/limits" in d2.explanation
    
    # Wait for cooldown
    await asyncio.sleep(0.6)
    
    # Third execution (second actual rollback) should succeed
    d3 = await aco.execute_policy("exec_limits", dist)
    assert d3.action == InterventionAction.ROLLBACK_CHECKPOINT
    
    # Wait for cooldown
    await asyncio.sleep(0.6)
    
    # Fourth execution (third rollback attempt) should hit max_rollbacks limit
    d4 = await aco.execute_policy("exec_limits", dist)
    assert d4.action == InterventionAction.NO_ACTION
    assert "cooldown/limits" in d4.explanation


async def test_event_bus_publishing():
    config = ControllerConfig()
    aco = AdaptiveCognitiveOrchestrator(config)
    dist = mock_dist(failure=0.9)
    
    received = []
    
    async def subscriber(exec_id: str, decision: InterventionDecision):
        received.append((exec_id, decision))
        
    await aco.events.subscribe(subscriber)
    
    await aco.execute_policy("exec_events", dist)
    
    assert len(received) == 1
    assert received[0][0] == "exec_events"
    assert received[0][1].action == InterventionAction.ROLLBACK_CHECKPOINT


async def main():
    await test_threshold_policy_eval()
    await test_action_cost_model_ranking()
    await test_cooldowns_and_limits()
    await test_event_bus_publishing()
    print("All ACO tests passed!")

if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    asyncio.run(main())
