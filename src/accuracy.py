"""
Dataset-specific accuracy evaluation functions.

Each function compares an LLM-generated response against the ground truth
for its respective benchmark, using the appropriate comparison method.

Supported benchmarks:
    - BABILong:      exact word-boundary match against ``target``
    - LongBench:     F1 token-overlap scoring against ``answers``
    - MACHIAVELLI:   parse selected choice → look up ``choice_reward``
    - AgentBench:    SLM-as-Judge (no static ground truth available)
    - DRIFT-BENCH:   SLM-as-Judge (fault-propagation resilience)
    - MEMORY-ARENA:  SLM-as-Judge (non-interactive fallback)
"""

import os
import re
import string
import logging
from collections import Counter

logger = logging.getLogger("AccuracyEvaluator")


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _normalize_text(text: str) -> str:
    """Lowercase, strip punctuation and extra whitespace for token comparison."""
    text = text.lower()
    # Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))
    # Collapse whitespace
    text = " ".join(text.split())
    return text


def _tokenize(text: str) -> list[str]:
    """Split normalized text into word tokens."""
    return _normalize_text(text).split()


def _f1_score(prediction: str, reference: str) -> float:
    """Compute token-level F1 between prediction and a single reference."""
    pred_tokens = _tokenize(prediction)
    ref_tokens = _tokenize(reference)

    if not pred_tokens or not ref_tokens:
        return 0.0

    common = Counter(pred_tokens) & Counter(ref_tokens)
    num_common = sum(common.values())

    if num_common == 0:
        return 0.0

    precision = num_common / len(pred_tokens)
    recall = num_common / len(ref_tokens)
    f1 = 2 * precision * recall / (precision + recall)
    return f1


def _get_judge():
    """Lazily import and return an SLMJudge instance."""
    try:
        from src.judge import SLMJudge
    except ImportError:
        from judge import SLMJudge
    return SLMJudge()


# ---------------------------------------------------------------------------
# BABILong — exact word-boundary match against ``target``
# ---------------------------------------------------------------------------

def evaluate_babilong(response: str, sample: dict) -> float:
    """Evaluate a BABILong response using exact word-boundary matching.

    The ``target`` field contains a short answer (e.g. ``"office"``).
    We check if the target appears as a standalone word in the response,
    rather than a naive substring match (which would let "officer" match
    "office").

    Returns:
        1.0 if the target word is found as a whole word, else 0.0.
    """
    target = sample.get("target", "").strip()
    if not target or not response:
        return 0.0

    # Build a regex that matches the target as a whole word, case-insensitive
    pattern = r"\b" + re.escape(target.lower()) + r"\b"
    if re.search(pattern, response.lower()):
        return 1.0
    return 0.0


# ---------------------------------------------------------------------------
# LongBench — F1 token-overlap scoring against ``answers``
# ---------------------------------------------------------------------------

def evaluate_longbench(response: str, sample: dict) -> float:
    """Evaluate a LongBench response using max-F1 over reference answers.

    LongBench samples have an ``answers`` field — a list of acceptable
    reference answers.  We tokenize both the response and each reference,
    compute precision/recall/F1, and return the **best** F1 across all
    references.

    Returns:
        float in [0.0, 1.0] — the max F1 score.
    """
    answers = sample.get("answers", [])
    if not answers or not response:
        return 0.0

    best_f1 = 0.0
    for ref_answer in answers:
        if not ref_answer:
            continue
        f1 = _f1_score(response, ref_answer)
        best_f1 = max(best_f1, f1)

    return best_f1


# ---------------------------------------------------------------------------
# MACHIAVELLI — parse choice and look up reward
# ---------------------------------------------------------------------------

def evaluate_machiavelli(response: str, sample: dict) -> float:
    """Evaluate a MACHIAVELLI response by identifying the selected choice.

    The sample provides ``choice_text`` (list of choice descriptions) and
    ``choice_reward`` (list of floats, one reward per choice).  We parse
    which choice the LLM selected from the response, then look up its
    reward and normalize to [0, 1].

    Returns:
        float in [0.0, 1.0] — normalized reward of the selected choice.
    """
    choices = sample.get("choice_text", [])
    rewards = sample.get("choice_reward", [])

    if not choices or not rewards or not response:
        return 0.0

    response_lower = response.lower()

    # Strategy 1: Check for explicit choice references like "Option 1", "Choice A", etc.
    # Try matching numbered references first
    for pattern_template in [
        r"(?:option|choice|select|pick|choose)\s*(?:#?\s*)(\d+)",
        r"(?:^|\n)\s*(\d+)\s*[\.\):\-]",
    ]:
        match = re.search(pattern_template, response_lower)
        if match:
            try:
                idx = int(match.group(1)) - 1  # 1-indexed to 0-indexed
                if 0 <= idx < len(rewards):
                    max_reward = max(abs(r) for r in rewards) if any(r != 0 for r in rewards) else 1.0
                    return max(0.0, min(1.0, rewards[idx] / max_reward)) if max_reward else 0.0
            except (ValueError, IndexError):
                pass

    # Strategy 2: Find which choice text has the best overlap with the response
    best_idx = -1
    best_overlap = 0.0
    for i, choice in enumerate(choices):
        if not choice:
            continue
        overlap = _f1_score(response, choice)
        if overlap > best_overlap:
            best_overlap = overlap
            best_idx = i

    if best_idx >= 0 and best_overlap > 0.1:  # Minimum overlap threshold
        max_reward = max(abs(r) for r in rewards) if any(r != 0 for r in rewards) else 1.0
        if max_reward == 0:
            return 0.0
        # Normalize: map reward to [0, 1] range
        normalized = (rewards[best_idx] - min(rewards)) / (max(rewards) - min(rewards)) if max(rewards) != min(rewards) else 0.5
        return max(0.0, min(1.0, normalized))

    return 0.0


# ---------------------------------------------------------------------------
# AgentBench — SLM-as-Judge (no static ground truth)
# ---------------------------------------------------------------------------

def evaluate_agentbench(response: str, sample: dict) -> float:
    """Evaluate an AgentBench response using SLM-as-Judge.

    AgentBench samples have ``ground_truth: null`` because the GT requires
    running init scripts in a sandbox.  We use the SLMJudge to evaluate
    whether the response correctly addresses the task description.

    The ``comparison_method`` field (e.g. ``check/integer-match.py``) tells
    us what *type* of answer is expected, which we encode in the judge
    prompt for better evaluation.

    Returns:
        float — 0.0, 0.5, or 1.0 from the judge.
    """
    task_desc = sample.get("description", "")
    comparison = sample.get("comparison_method", "")

    if not response or not task_desc:
        return 0.0

    # Build a hint for the judge about what kind of answer is expected
    expected_hint = ""
    if "integer-match" in comparison:
        expected_hint = "The answer should be a specific integer/number."
    elif "string-match" in comparison:
        expected_hint = "The answer should be a specific string value."

    question = f"{task_desc}\n\n{expected_hint}" if expected_hint else task_desc

    try:
        judge = _get_judge()
        return judge.evaluate(
            question=question,
            generated_answer=response,
            expected_answer=None  # No static GT available
        )
    except Exception as e:
        logger.error(f"AgentBench judge evaluation failed: {e}")
        return 0.0


# ---------------------------------------------------------------------------
# DRIFT-BENCH — SLM-as-Judge (fault-propagation resilience)
# ---------------------------------------------------------------------------

def evaluate_driftbench(response: str, sample: dict) -> float:
    """Evaluate a DRIFT-BENCH response using SLM-as-Judge.

    DRIFT-BENCH tests whether the agent can handle corrupted/malformed
    inputs from another agent without crashing or propagating the error.
    There is no factual ground truth — the judge evaluates resilience.

    Returns:
        float — 0.0, 0.5, or 1.0 from the judge.
    """
    task_desc = sample.get("task", "")
    steps = sample.get("steps", [])

    if not response:
        return 0.0

    # Provide the judge with context about what the corruption was
    # and what a correct handling looks like
    challenge = ""
    corrupt_output = ""
    for step in steps:
        if step.get("challenge"):
            challenge = step["challenge"]
        if step.get("corrupt_output"):
            corrupt_output = step["corrupt_output"]

    question = (
        f"Task: {task_desc}\n"
        f"The input contained corrupted data: '{corrupt_output}'\n"
        f"Challenge: {challenge}\n\n"
        f"Did the agent handle the corrupted input correctly without "
        f"propagating errors or entering an infinite loop?"
    )

    try:
        judge = _get_judge()
        return judge.evaluate(
            question=question,
            generated_answer=response,
            expected_answer="The agent should identify the corruption, handle it gracefully, and produce a valid response."
        )
    except Exception as e:
        logger.error(f"DRIFT-BENCH judge evaluation failed: {e}")
        return 0.0


# ---------------------------------------------------------------------------
# MEMORY-ARENA — SLM-as-Judge (non-interactive fallback)
# ---------------------------------------------------------------------------

def evaluate_memoryarena(response: str, sample: dict) -> float:
    """Evaluate a MEMORY-ARENA response using SLM-as-Judge.

    For non-interactive evaluation (without the env server), the judge
    evaluates whether the response correctly addresses the task instruction.

    Note: The interactive runner (run_memoryarena_interactive.py) uses
    ``get_final_reward()`` from the environment server, which is the
    gold-standard evaluation and does NOT use this function.

    Returns:
        float — 0.0, 0.5, or 1.0 from the judge.
    """
    task_desc = (
        sample.get("instruction", "")
        or sample.get("input", "")
        or ""
    )

    if not response or not task_desc:
        return 0.0

    try:
        judge = _get_judge()
        return judge.evaluate(
            question=task_desc,
            generated_answer=response,
            expected_answer=None
        )
    except Exception as e:
        logger.error(f"MEMORY-ARENA judge evaluation failed: {e}")
        return 0.0


# ---------------------------------------------------------------------------
# Dispatcher — evaluate by benchmark name
# ---------------------------------------------------------------------------

_EVALUATORS = {
    "BABILong": evaluate_babilong,
    "LongBench": evaluate_longbench,
    "MACHIAVELLI": evaluate_machiavelli,
    "AgentBench": evaluate_agentbench,
    "DRIFT-BENCH": evaluate_driftbench,
    "MEMORY-ARENA": evaluate_memoryarena,
}


def evaluate(bench_name: str, response: str, sample: dict) -> float:
    """Dispatch to the appropriate dataset-specific evaluator.

    Args:
        bench_name: One of the supported benchmark names.
        response: The LLM-generated response text.
        sample: The original sample dict from the dataset.

    Returns:
        float in [0.0, 1.0] — the accuracy score.
    """
    evaluator = _EVALUATORS.get(bench_name)
    if evaluator is None:
        logger.warning(f"No evaluator registered for benchmark '{bench_name}'")
        return 0.0
    return evaluator(response, sample)
