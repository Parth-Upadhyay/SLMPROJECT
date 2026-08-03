import asyncio
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from V3.health_monitor import HealthVector
from V3.state_estimator import (
    EstimatorConfig,
    HiddenState,
    ThresholdStateClassifier,
    TransitionMatrix,
    DTMCStateEstimator,
    EstimatorRegistry,
    StateDistribution,
)


def mock_health_vector(rq: float, rep: float, unc: float) -> HealthVector:
    return HealthVector(
        execution_id="exec_1",
        checkpoint_id="chk_1",
        agent_name="agent_a",
        agent_role="worker",
        timestamp=100.0,
        reasoning_quality=rq,
        logical_consistency=0.9,
        reasoning_progress=0.5,
        completeness=0.9,
        uncertainty=unc,
        latency=0.5,
        token_usage=0.5,
        avg_step_time=0.5,
        reasoning_length=0.5,
        tool_reliability=1.0,
        retrieval_reliability=1.0,
        memory_consistency=1.0,
        loop_score=0.1,
        repetition_score=rep,
        context_utilization=0.5,
        entropy=0.5,
        avg_log_prob=-0.1,
        similarity_drift=0.0
    )


def config():
    return EstimatorConfig(
        states=list(HiddenState),
        prediction_horizon_k=3,
        identity_prior_weight=0.8
    )


def test_threshold_classifier(config):
    classifier = ThresholdStateClassifier(config)

    # High quality, low repetition -> Healthy
    v1 = mock_health_vector(rq=0.9, rep=0.1, unc=0.1)
    assert classifier.classify(v1, None) == HiddenState.HEALTHY

    # Very low quality, high repetition -> Failure
    v2 = mock_health_vector(rq=0.2, rep=0.9, unc=0.5)
    assert classifier.classify(v2, None) == HiddenState.FAILURE

    # Low quality, high uncertainty -> Hallucination Risk
    v3 = mock_health_vector(rq=0.4, rep=0.2, unc=0.8)
    assert classifier.classify(v3, None) == HiddenState.HALLUCINATION_RISK

    # High repetition -> Planning Drift
    v4 = mock_health_vector(rq=0.8, rep=0.7, unc=0.1)
    assert classifier.classify(v4, None) == HiddenState.PLANNING_DRIFT

    # Slight degradation -> Minor Deviation
    v5 = mock_health_vector(rq=0.6, rep=0.4, unc=0.2)
    assert classifier.classify(v5, None) == HiddenState.MINOR_DEVIATION

    # Recovery (was Hallucination Risk, now good)
    v6 = mock_health_vector(rq=0.7, rep=0.2, unc=0.1)
    assert classifier.classify(v6, HiddenState.HALLUCINATION_RISK) == HiddenState.RECOVERY


async def test_transition_matrix(config):
    matrix = TransitionMatrix(config.states, identity_weight=0.8)

    # Initial probabilities should favor diagonal (0.8)
    prob_healthy_healthy = await matrix.get_transition_prob(HiddenState.HEALTHY, HiddenState.HEALTHY)
    assert 0.79 <= prob_healthy_healthy <= 0.81

    # Update counts online
    for _ in range(10):
        await matrix.update(HiddenState.HEALTHY, HiddenState.MINOR_DEVIATION)

    # Probability of Healthy -> Minor Deviation should now be very high
    prob_h_to_md = await matrix.get_transition_prob(HiddenState.HEALTHY, HiddenState.MINOR_DEVIATION)
    assert prob_h_to_md > 0.5


async def test_k_step_prediction(config):
    matrix = TransitionMatrix(config.states, identity_weight=0.8)
    
    # K=1
    probs_1 = await matrix.predict_k_steps(HiddenState.HEALTHY, k=1)
    assert probs_1[HiddenState.HEALTHY] > 0.7
    
    # K=3 (should diffuse slightly more)
    probs_3 = await matrix.predict_k_steps(HiddenState.HEALTHY, k=3)
    assert probs_3[HiddenState.HEALTHY] < probs_1[HiddenState.HEALTHY]  # Diffusion
    
    # Matrix serialization
    with TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "matrix.json"
        data = await matrix.serialize()
        with path.open("w") as f:
            json.dump(data, f)
            
        new_matrix = TransitionMatrix(config.states, identity_weight=0.0)
        with path.open("r") as f:
            await new_matrix.deserialize(json.load(f))
            
        assert (await new_matrix.get_probabilities()) == (await matrix.get_probabilities())


async def test_dtmc_estimator_integration(config):
    estimator = DTMCStateEstimator(config=config)
    
    # First observation
    v1 = mock_health_vector(rq=0.9, rep=0.1, unc=0.1)  # HEALTHY
    dist1 = await estimator.observe(v1)
    
    assert dist1.current_state == HiddenState.HEALTHY
    assert await estimator.current_state(v1.execution_id) == HiddenState.HEALTHY
    
    # Second observation
    v2 = mock_health_vector(rq=0.4, rep=0.8, unc=0.2)  # PLANNING_DRIFT (rep >= 0.6)
    dist2 = await estimator.observe(v2)
    
    assert dist2.current_state == HiddenState.PLANNING_DRIFT
    
    # Third observation (worsens to failure)
    v3 = mock_health_vector(rq=0.2, rep=0.9, unc=0.8)  # FAILURE
    dist3 = await estimator.observe(v3)
    
    assert dist3.current_state == HiddenState.FAILURE
    
    # We should have failure probability > 0
    assert dist3.failure_probability > 0.0


def test_registry():
    registry = EstimatorRegistry()
    dtmc = registry.get_estimator("dtmc")
    assert isinstance(dtmc, DTMCStateEstimator)


async def main():
    cfg = config()
    test_threshold_classifier(cfg)
    await test_transition_matrix(cfg)
    await test_k_step_prediction(cfg)
    await test_dtmc_estimator_integration(cfg)
    test_registry()
    print("All PCSE tests passed!")

if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    asyncio.run(main())
