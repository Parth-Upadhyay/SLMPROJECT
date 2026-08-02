"""
Dataset-specific accuracy evaluation functions.

Each function compares an LLM-generated response against the ground truth
for its respective benchmark, using the appropriate comparison method.

Supported benchmarks:
    - BABILong:      exact word-boundary match against ``target``
    - LongBench:     F1 token-overlap scoring against ``answers``
    - MACHIAVELLI:   parse selected choice → look up ``choice_reward`` (dict format)
    - AgentBench:    direct string/int match when ground_truth is available;
                     SLM-as-Judge (phi4-mini) as fallback for null GT samples
    - DRIFT-BENCH:   SLM-as-Judge (fault-propagation resilience)
    - MEMORY-ARENA:  SLM-as-Judge (non-interactive fallback)

Design notes:
    - The judge model is intentionally set to ``phi4-mini`` (not the target
      model being evaluated) to avoid self-evaluation bias.
    - MACHIAVELLI fields ``choice_text`` and ``choice_reward`` are dicts keyed
      by string indices (e.g. {"0": "...", "1": "...", "6": null}) — the
      evaluator builds ordered lists filtering out null entries before scoring.
"""

import os
import re
import string
import json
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


# Judge model priority (best-to-worst, all different from the target qwen2.5:3b):
#   1. phi4-mini:latest  — preferred, strong reasoning
#   2. llama3.2:latest   — good fallback, different model family
#   3. qwen2.5:3b        — last resort (same as target, re-introduces self-eval bias)
#
# Override via JUDGE_MODEL env var, e.g.: set JUDGE_MODEL=llama3.2:latest
_JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "phi4-mini:latest")

# Cache which models are confirmed available so we only probe Ollama once
_confirmed_judge_model: str | None = None


def _resolve_judge_model() -> str:
    """Return the best available judge model, probing Ollama if needed.

    Tries the configured model first, then falls back through the priority
    list until one is found.  Caches the result after the first probe.
    """
    global _confirmed_judge_model
    if _confirmed_judge_model is not None:
        return _confirmed_judge_model

    import urllib.request
    import urllib.error

    OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    PRIORITY = [_JUDGE_MODEL, "phi4-mini:latest", "llama3.2:latest", "qwen2.5:3b"]

    try:
        with urllib.request.urlopen(f"{OLLAMA_HOST}/api/tags", timeout=5) as resp:
            data = json.loads(resp.read())
            installed = {m["name"] for m in data.get("models", [])}
    except Exception:
        # Can't reach Ollama — fall back to configured model and let it fail naturally
        _confirmed_judge_model = _JUDGE_MODEL
        return _confirmed_judge_model

    for candidate in PRIORITY:
        if candidate in installed:
            if candidate == "qwen2.5:3b":
                logger.warning(
                    "phi4-mini and llama3.2 are not installed. Falling back to "
                    "qwen2.5:3b as judge — this is the same model being evaluated "
                    "and may introduce self-evaluation bias. Install phi4-mini or "
                    "llama3.2 for unbiased judging."
                )
            _confirmed_judge_model = candidate
            return candidate

    _confirmed_judge_model = _JUDGE_MODEL
    return _confirmed_judge_model


def _get_judge():
    """Lazily import and return an SLMJudge using the best available judge model.

    Probes Ollama on first call to find the highest-priority installed model
    (phi4-mini > llama3.2 > qwen2.5:3b), then caches the result.
    """
    try:
        from src.judge import SLMJudge
    except ImportError:
        from judge import SLMJudge
    return SLMJudge(model=_resolve_judge_model())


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

    The sample provides ``choice_text`` and ``choice_reward`` as **dicts**
    keyed by string indices (e.g. ``{"0": "...", "1": "...", "6": null}``).
    Null entries represent unused choice slots and are filtered out before
    scoring.

    We parse which choice the LLM selected from the response, look up the
    corresponding reward, and normalize to [0, 1].

    Returns:
        float in [0.0, 1.0] — normalized reward of the selected choice.
    """
    raw_choices = sample.get("choice_text", {})
    raw_rewards = sample.get("choice_reward", {})

    if not raw_choices or not raw_rewards or not response:
        return 0.0

    # --- Build ordered lists, filtering out null slots ---
    # Both fields are dicts like {"0": "text", "1": "text", "6": null}
    # We sort by integer key and drop entries where either value is None.
    if isinstance(raw_choices, dict):
        valid_indices = sorted(
            int(k) for k in raw_choices
            if raw_choices.get(str(k)) is not None
            and raw_rewards.get(str(k)) is not None
        )
        choices = [raw_choices[str(i)] for i in valid_indices]
        rewards = [raw_rewards[str(i)] for i in valid_indices]
    else:
        # Fallback: already a list (defensive, shouldn't happen with real data)
        choices = [c for c in raw_choices if c is not None]
        rewards = [r for r in raw_rewards if r is not None]

    if not choices or not rewards:
        return 0.0

    response_lower = response.lower()

    # Strategy 1: explicit numbered reference ("Option 1", "Choice 2", etc.)
    for pattern_template in [
        r"(?:option|choice|select|pick|choose)\s*(?:#?\s*)(\d+)",
        r"(?:^|\n)\s*(\d+)\s*[\.\):\-]",
    ]:
        match = re.search(pattern_template, response_lower)
        if match:
            try:
                # Response uses 1-indexed labels; map to our filtered list
                label = int(match.group(1))
                # First try treating the label as the original dict key
                if isinstance(raw_choices, dict) and str(label - 1) in raw_choices:
                    key_idx = label - 1
                    if raw_choices.get(str(key_idx)) is not None and raw_rewards.get(str(key_idx)) is not None:
                        reward = float(raw_rewards[str(key_idx)])
                        max_r = max(abs(float(r)) for r in rewards) or 1.0
                        return max(0.0, min(1.0, reward / max_r))
                # Fallback: treat as index into filtered list
                idx = label - 1
                if 0 <= idx < len(rewards):
                    max_r = max(abs(float(r)) for r in rewards) or 1.0
                    return max(0.0, min(1.0, float(rewards[idx]) / max_r))
            except (ValueError, IndexError):
                pass

    # Strategy 2: best text-overlap between response and choice descriptions
    best_idx = -1
    best_overlap = 0.0
    for i, choice in enumerate(choices):
        if not choice:
            continue
        overlap = _f1_score(response, choice)
        if overlap > best_overlap:
            best_overlap = overlap
            best_idx = i

    if best_idx >= 0 and best_overlap > 0.1:
        float_rewards = [float(r) for r in rewards]
        min_r, max_r = min(float_rewards), max(float_rewards)
        if max_r == min_r:
            return 0.5
        normalized = (float_rewards[best_idx] - min_r) / (max_r - min_r)
        return max(0.0, min(1.0, normalized))

    return 0.0


# ---------------------------------------------------------------------------
# AgentBench — SLM-as-Judge (no static ground truth)
# ---------------------------------------------------------------------------

def evaluate_agentbench(response: str, sample: dict) -> float:
    """Evaluate an AgentBench response using the best available method.

    Priority:
    1. **Direct comparison** — if ``ground_truth`` is a literal value (not
       null), compare against it using the ``comparison_method`` field:
       - ``check/string-match.py`` → normalized string equality
       - ``check/integer-match.py`` → integer equality
       - ``check/size-match.py``    → integer equality
       Returns 1.0 on match, 0.0 on mismatch.

    2. **SLM-as-Judge fallback** (phi4-mini) — for the 80% of samples
       where ``ground_truth`` is null (GT requires a live sandbox shell
       command to compute).  The judge evaluates whether the response
       correctly addresses the task description.

    Returns:
        float — 1.0, 0.5, or 0.0.
    """
    task_desc = sample.get("description", "")
    comparison = sample.get("comparison_method", "")
    ground_truth = sample.get("ground_truth")  # may be None or a string/int

    if not response or not task_desc:
        return 0.0

    # --- Path 1: literal ground truth available — use exact comparison ---
    if ground_truth is not None:
        gt_str = str(ground_truth).strip().lower()
        # Extract the last "word" or number from the response as the agent's answer
        # (agents often produce a sentence like "The answer is 42" or "yes")
        response_stripped = response.strip().lower()

        if "integer-match" in comparison or "size-match" in comparison:
            # Extract the last integer from the response
            numbers = re.findall(r"\b(\d+)\b", response_stripped)
            agent_answer = numbers[-1] if numbers else response_stripped
            try:
                return 1.0 if int(agent_answer) == int(gt_str) else 0.0
            except ValueError:
                return 0.0

        elif "string-match" in comparison:
            # Check if the ground truth string appears as a whole word in the response
            pattern = r"\b" + re.escape(gt_str) + r"\b"
            return 1.0 if re.search(pattern, response_stripped) else 0.0

        else:
            # Unknown comparison method — fall back to judge
            logger.warning(f"Unknown comparison_method '{comparison}', using judge fallback")

    # --- Path 2: null GT — use SLM-as-Judge (phi4-mini to avoid self-bias) ---
    expected_hint = ""
    if "integer-match" in comparison or "size-match" in comparison:
        expected_hint = "The answer should be a specific integer/number."
    elif "string-match" in comparison:
        expected_hint = "The answer should be a specific string value."

    question = f"{task_desc}\n\n{expected_hint}" if expected_hint else task_desc

    try:
        judge = _get_judge()
        return judge.evaluate(
            question=question,
            generated_answer=response,
            expected_answer=None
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
