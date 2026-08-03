"""
Benchmark Dataset Adapters
===========================

Concrete ``BenchmarkDataset`` implementations for GSM8K, HotpotQA,
MATH-500, and GPQA.  Each adapter normalises the upstream data into
``DatasetSample`` objects and provides a dataset-specific ``evaluate()``
method that compares a prediction against the ground truth.

Loading strategy:
    1. If the ``datasets`` library (HuggingFace) is available, use it.
    2. Otherwise fall back to a local JSON file in ``data_dir``.

Adding a new dataset requires only subclassing ``BenchmarkDataset`` and
implementing the five abstract methods.
"""

from __future__ import annotations

import json
import logging
import math
import random
import re
import string
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from V3_COLAB.evaluation.exceptions import DatasetError
from V3_COLAB.evaluation.types import DatasetSample

logger = logging.getLogger("EvalDatasets")

# ── Optional HuggingFace datasets import ─────────────────────────────────
try:
    import datasets as hf_datasets  # type: ignore[import-untyped]
    _HF_AVAILABLE = True
except ImportError:
    hf_datasets = None  # type: ignore[assignment]
    _HF_AVAILABLE = False


# ============================================================================
# BASE CLASS
# ============================================================================

class BenchmarkDataset(ABC):
    """Abstract base class for all benchmark dataset adapters.

    Subclasses must implement:
        * ``load()``
        * ``sample()``
        * ``evaluate()``
        * ``ground_truth()``
        * ``metadata()``
    """

    def __init__(self) -> None:
        self._samples: List[DatasetSample] = []
        self._index: Dict[str, DatasetSample] = {}
        self._loaded: bool = False

    # ── Abstract interface ────────────────────────────────────────

    @property
    @abstractmethod
    def dataset_name(self) -> str:
        """Canonical dataset identifier (e.g. ``gsm8k``)."""
        ...

    @abstractmethod
    def load(self, data_dir: str | None = None) -> None:
        """Load dataset from HuggingFace or local JSON."""
        ...

    @abstractmethod
    def evaluate(self, prediction: str, ground_truth: str) -> bool:
        """Return ``True`` when *prediction* matches *ground_truth*."""
        ...

    def compute_metrics(self, prediction: str, ground_truth: str) -> Dict[str, float]:
        """Compute dataset-specific metrics (e.g. F1, Exact Match).
        Defaults to casting evaluate() to a float.
        """
        return {"is_correct": float(self.evaluate(prediction, ground_truth))}

    # ── Concrete shared methods ───────────────────────────────────

    def sample(self, n: int, seed: int = 42) -> List[DatasetSample]:
        """Deterministically sample *n* items from the loaded dataset.

        Raises ``DatasetError`` if the dataset has not been loaded yet.
        """
        if not self._loaded:
            raise DatasetError(
                f"Dataset '{self.dataset_name}' has not been loaded yet. Call load() first.",
                details={"dataset": self.dataset_name},
            )
        rng = random.Random(seed)
        k = min(n, len(self._samples))
        return rng.sample(self._samples, k)

    def ground_truth(self, sample_id: str) -> str:
        """Return the ground-truth answer for a given sample ID."""
        if sample_id not in self._index:
            raise DatasetError(
                f"Sample '{sample_id}' not found in dataset '{self.dataset_name}'.",
                details={"sample_id": sample_id, "dataset": self.dataset_name},
            )
        return self._index[sample_id].ground_truth

    def metadata(self) -> Dict[str, Any]:
        """Return dataset-level metadata."""
        return {
            "name": self.dataset_name,
            "size": len(self._samples),
            "loaded": self._loaded,
        }

    # ── Internal helpers ──────────────────────────────────────────

    def _register(self, samples: Sequence[DatasetSample]) -> None:
        """Store samples and build the lookup index."""
        self._samples = list(samples)
        self._index = {s.sample_id: s for s in self._samples}
        self._loaded = True
        logger.info(
            "Dataset '%s' loaded with %d samples.",
            self.dataset_name,
            len(self._samples),
        )

    def _load_local_json(self, path: Path) -> List[Dict[str, Any]]:
        """Load a JSON file and return a list of dicts."""
        if not path.exists():
            raise DatasetError(
                f"Local data file not found: {path}",
                details={"path": str(path), "dataset": self.dataset_name},
            )
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, list):
                return data
            if isinstance(data, dict) and "data" in data:
                return data["data"]
            raise DatasetError(
                f"Unexpected JSON structure in {path}",
                details={"path": str(path)},
            )
        except json.JSONDecodeError as exc:
            raise DatasetError(
                f"Failed to parse JSON from {path}: {exc}",
                details={"path": str(path)},
            ) from exc


# ============================================================================
# TEXT NORMALISATION UTILITIES
# ============================================================================

def _normalize_text(text: str) -> str:
    """Lowercase, strip punctuation and whitespace for soft matching."""
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    exclude = set(string.punctuation)
    text = "".join(ch for ch in text if ch not in exclude)
    return text.strip()


def _extract_number(text: str) -> Optional[float]:
    """Extract the last number from a string (handles GSM8K ``#### N`` format)."""
    # First try the GSM8K-specific pattern #### <number>
    match = re.search(r"####\s*([+-]?\d[\d,]*\.?\d*)", text)
    if match:
        return float(match.group(1).replace(",", ""))
    # Fallback: last standalone number in text
    numbers = re.findall(r"[+-]?\d[\d,]*\.?\d*", text)
    if numbers:
        return float(numbers[-1].replace(",", ""))
    return None


def _extract_boxed(text: str) -> Optional[str]:
    """Extract content from LaTeX ``\\boxed{…}`` (handles nested braces)."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    depth = 0
    start = idx + len("\\boxed{")
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            if depth == 0:
                return text[start:i].strip()
            depth -= 1
    return None

def _extract_answer_tags(text: str) -> Optional[str]:
    """Extract content from `<answer>...</answer>` tags or `**Answer:**`."""
    match = re.search(r"<answer>(.*?)</answer>", text, re.IGNORECASE | re.DOTALL)
    if match:
        return match.group(1).strip()
    match = re.search(r"\*\*Answer:\*\*\s*(.*)", text, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return None

def _normalize_latex(text: str) -> str:
    """Normalize a LaTeX expression for comparison."""
    text = text.strip()
    text = re.sub(r"\\left\s*", "", text)
    text = re.sub(r"\\right\s*", "", text)
    text = re.sub(r"\\text\{([^}]*)\}", r"\1", text)
    text = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", text)
    text = re.sub(r"\s+", "", text)
    return text


def _compute_f1(prediction: str, ground_truth: str) -> float:
    """Token-level F1 score for free-form QA (HotpotQA style)."""
    pred_tokens = _normalize_text(prediction).split()
    gt_tokens = _normalize_text(ground_truth).split()
    if not pred_tokens or not gt_tokens:
        return float(pred_tokens == gt_tokens)
    common = set(pred_tokens) & set(gt_tokens)
    if not common:
        return 0.0
    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(gt_tokens)
    return 2 * precision * recall / (precision + recall)


# ============================================================================
# GSM8K
# ============================================================================

class GSM8KDataset(BenchmarkDataset):
    """Grade School Math 8K — numeric answer extraction and exact match.

    Ground truth format: ``#### <number>`` at the end of the solution string.
    """

    @property
    def dataset_name(self) -> str:
        return "gsm8k"

    def load(self, data_dir: str | None = None) -> None:
        if _HF_AVAILABLE:
            try:
                ds = hf_datasets.load_dataset("openai/gsm8k", "main", split="test")
                samples: List[DatasetSample] = []
                for idx, row in enumerate(ds):
                    answer = row["answer"]
                    numeric = _extract_number(answer)
                    gt = str(int(numeric)) if numeric is not None and numeric == int(numeric) else str(numeric)
                    samples.append(DatasetSample(
                        sample_id=f"gsm8k_{idx}",
                        query=row["question"],
                        ground_truth=gt,
                        difficulty="grade_school",
                        domain="math",
                        metadata={"full_solution": answer},
                    ))
                self._register(samples)
                return
            except Exception as exc:
                logger.warning("HuggingFace load failed for GSM8K, falling back to local: %s", exc)

        if data_dir is None:
            raise DatasetError("No data_dir provided and HuggingFace datasets unavailable.")
        raw = self._load_local_json(Path(data_dir) / "gsm8k_test.json")
        samples = []
        for idx, row in enumerate(raw):
            answer = row.get("answer", "")
            numeric = _extract_number(answer)
            gt = str(int(numeric)) if numeric is not None and numeric == int(numeric) else str(numeric)
            samples.append(DatasetSample(
                sample_id=f"gsm8k_{idx}",
                query=row.get("question", ""),
                ground_truth=gt,
                difficulty="grade_school",
                domain="math",
                metadata={"full_solution": answer},
            ))
        self._register(samples)

    def evaluate(self, prediction: str, ground_truth: str) -> bool:
        # Fallback to answer tags before pure numbers
        pred_tag = _extract_answer_tags(prediction)
        pred_to_check = pred_tag if pred_tag else prediction

        pred_num = _extract_number(pred_to_check)
        gt_num = _extract_number(ground_truth)
        if pred_num is None or gt_num is None:
            return _normalize_text(pred_to_check) == _normalize_text(ground_truth)
        return math.isclose(pred_num, gt_num, rel_tol=1e-6)


# ============================================================================
# HotpotQA
# ============================================================================

class HotpotQADataset(BenchmarkDataset):
    """HotpotQA — multi-hop question answering with F1 token overlap.

    Evaluation: exact match OR token-F1 ≥ 0.6 (configurable threshold).
    """

    def __init__(self, f1_threshold: float = 0.6) -> None:
        super().__init__()
        self._f1_threshold = f1_threshold

    @property
    def dataset_name(self) -> str:
        return "hotpotqa"

    def load(self, data_dir: str | None = None) -> None:
        if _HF_AVAILABLE:
            try:
                ds = hf_datasets.load_dataset("hotpot_qa", "fullwiki", split="validation")
                samples: List[DatasetSample] = []
                for idx, row in enumerate(ds):
                    samples.append(DatasetSample(
                        sample_id=f"hotpotqa_{idx}",
                        query=row["question"],
                        ground_truth=row["answer"],
                        difficulty=row.get("level", "unknown"),
                        domain="multi_hop_qa",
                        metadata={"type": row.get("type", "")},
                    ))
                self._register(samples)
                return
            except Exception as exc:
                logger.warning("HuggingFace load failed for HotpotQA, falling back to local: %s", exc)

        if data_dir is None:
            raise DatasetError("No data_dir provided and HuggingFace datasets unavailable.")
        raw = self._load_local_json(Path(data_dir) / "hotpotqa_dev.json")
        samples = []
        for idx, row in enumerate(raw):
            samples.append(DatasetSample(
                sample_id=f"hotpotqa_{idx}",
                query=row.get("question", ""),
                ground_truth=row.get("answer", ""),
                difficulty=row.get("level", "unknown"),
                domain="multi_hop_qa",
                metadata={"type": row.get("type", "")},
            ))
        self._register(samples)

    def evaluate(self, prediction: str, ground_truth: str) -> bool:
        if _normalize_text(prediction) == _normalize_text(ground_truth):
            return True
        return _compute_f1(prediction, ground_truth) >= self._f1_threshold

    def metadata(self) -> Dict[str, Any]:
        base = super().metadata()
        base["f1_threshold"] = self._f1_threshold
        return base


# ============================================================================
# MATH-500
# ============================================================================

class MATH500Dataset(BenchmarkDataset):
    """MATH-500 — competition mathematics with LaTeX ``\\boxed{}`` answers.

    Evaluation: symbolic LaTeX normalisation + exact string match.
    """

    @property
    def dataset_name(self) -> str:
        return "math500"

    def load(self, data_dir: str | None = None) -> None:
        if _HF_AVAILABLE:
            try:
                ds = hf_datasets.load_dataset("HuggingFaceH4/MATH-500", split="test")
                samples: List[DatasetSample] = []
                for idx, row in enumerate(ds):
                    answer = row.get("answer", "")
                    boxed = _extract_boxed(row.get("solution", ""))
                    gt = boxed if boxed else answer
                    samples.append(DatasetSample(
                        sample_id=f"math500_{idx}",
                        query=row["problem"],
                        ground_truth=gt,
                        difficulty=row.get("level", "unknown"),
                        domain=row.get("subject", "math"),
                        metadata={
                            "full_solution": row.get("solution", ""),
                            "subject": row.get("subject", ""),
                        },
                    ))
                self._register(samples)
                return
            except Exception as exc:
                logger.warning("HuggingFace load failed for MATH-500, falling back to local: %s", exc)

        if data_dir is None:
            raise DatasetError("No data_dir provided and HuggingFace datasets unavailable.")
        raw = self._load_local_json(Path(data_dir) / "math500_test.json")
        samples = []
        for idx, row in enumerate(raw):
            answer = row.get("answer", "")
            boxed = _extract_boxed(row.get("solution", ""))
            gt = boxed if boxed else answer
            samples.append(DatasetSample(
                sample_id=f"math500_{idx}",
                query=row.get("problem", row.get("question", "")),
                ground_truth=gt,
                difficulty=row.get("level", "unknown"),
                domain=row.get("subject", "math"),
                metadata={"full_solution": row.get("solution", "")},
            ))
        self._register(samples)

    def evaluate(self, prediction: str, ground_truth: str) -> bool:
        pred_tag = _extract_answer_tags(prediction)
        pred_to_check = pred_tag if pred_tag else prediction

        pred_boxed = _extract_boxed(pred_to_check)
        gt_boxed = _extract_boxed(ground_truth) if "\\boxed" in ground_truth else ground_truth

        pred_norm = _normalize_latex(pred_boxed if pred_boxed else pred_to_check)
        gt_norm = _normalize_latex(gt_boxed if gt_boxed else ground_truth)

        if pred_norm == gt_norm:
            return True

        pred_num = _extract_number(prediction)
        gt_num = _extract_number(ground_truth)
        if pred_num is not None and gt_num is not None:
            if math.isclose(pred_num, gt_num, rel_tol=1e-6):
                return True

        # SymPy-based algebraic equivalence fallback
        try:
            import sympy
            from sympy.parsing.sympy_parser import parse_expr

            def _to_sympy_clean(s: str) -> str:
                s = s.replace("\\frac{", "(").replace("}{", ")/(").replace("}", ")")
                s = s.replace("\\cdot", "*").replace("^", "**")
                s = s.replace("\\left", "").replace("\\right", "")
                return s.strip("$ ")

            expr_pred = parse_expr(_to_sympy_clean(pred_norm))
            expr_gt = parse_expr(_to_sympy_clean(gt_norm))
            if sympy.simplify(expr_pred - expr_gt) == 0:
                return True
        except Exception:
            pass

        return False


# ============================================================================
# GPQA
# ============================================================================

class GPQADataset(BenchmarkDataset):
    """GPQA — Graduate-Level Google-Proof Q&A (multiple choice A/B/C/D).

    Evaluation: exact choice-letter match.
    """

    @property
    def dataset_name(self) -> str:
        return "gpqa"

    def load(self, data_dir: str | None = None) -> None:
        if _HF_AVAILABLE:
            try:
                ds = hf_datasets.load_dataset("Idavidrein/gpqa", "gpqa_diamond", split="train")
                samples: List[DatasetSample] = []
                for idx, row in enumerate(ds):
                    correct_letter = row.get("correct_answer", "")
                    samples.append(DatasetSample(
                        sample_id=f"gpqa_{idx}",
                        query=row.get("question", row.get("Question", "")),
                        ground_truth=correct_letter.strip().upper(),
                        difficulty="graduate",
                        domain=row.get("subdomain", row.get("domain", "science")),
                        metadata={
                            "choices": {
                                "A": row.get("choice_a", row.get("Incorrect Answer 1", "")),
                                "B": row.get("choice_b", row.get("Incorrect Answer 2", "")),
                                "C": row.get("choice_c", row.get("Incorrect Answer 3", "")),
                                "D": row.get("choice_d", row.get("Correct Answer", "")),
                            },
                            "domain": row.get("subdomain", row.get("domain", "")),
                        },
                    ))
                self._register(samples)
                return
            except Exception as exc:
                logger.warning("HuggingFace load failed for GPQA, falling back to local: %s", exc)

        if data_dir is None:
            raise DatasetError("No data_dir provided and HuggingFace datasets unavailable.")
        raw = self._load_local_json(Path(data_dir) / "gpqa_test.json")
        samples = []
        for idx, row in enumerate(raw):
            gt = row.get("correct_answer", row.get("answer", "")).strip().upper()
            samples.append(DatasetSample(
                sample_id=f"gpqa_{idx}",
                query=row.get("question", ""),
                ground_truth=gt,
                difficulty="graduate",
                domain=row.get("domain", "science"),
                metadata={"choices": row.get("choices", {})},
            ))
        self._register(samples)

    def evaluate(self, prediction: str, ground_truth: str) -> bool:
        pred = self._extract_choice(prediction)
        gt = ground_truth.strip().upper()
        return pred == gt

    @staticmethod
    def _extract_choice(text: str) -> str:
        """Extract a single choice letter from free-form text."""
        text = text.strip().upper()
        if text in {"A", "B", "C", "D"}:
            return text
        match = re.search(r"\b([ABCD])\b", text)
        if match:
            return match.group(1)
        for letter in ["A", "B", "C", "D"]:
            if text.startswith(f"({letter})") or text.startswith(f"{letter}.") or text.startswith(f"{letter})"):
                return letter
        return text[:1] if text else ""


# ============================================================================
# MMLU
# ============================================================================

class MMLUDataset(BenchmarkDataset):
    """MMLU — Massive Multitask Language Understanding.
    Evaluation: exact choice-letter match (A/B/C/D).
    """

    @property
    def dataset_name(self) -> str:
        return "mmlu"

    def load(self, data_dir: str | None = None) -> None:
        if not _HF_AVAILABLE:
            raise DatasetError("HuggingFace datasets required for MMLU.")
            
        try:
            ds = hf_datasets.load_dataset("cais/mmlu", "all", split="test")
        except Exception as exc:
            raise DatasetError(f"Failed to load MMLU from HF: {exc}")
            
        samples = []
        for idx, row in enumerate(ds):
            # MMLU provides answer as an integer (0=A, 1=B, 2=C, 3=D)
            ans_idx = row.get("answer", -1)
            gt_letter = chr(65 + ans_idx) if 0 <= ans_idx <= 3 else ""
            
            samples.append(DatasetSample(
                sample_id=f"mmlu_{idx}",
                query=row.get("question", ""),
                ground_truth=gt_letter,
                difficulty="college",
                domain=row.get("subject", "general"),
                metadata={
                    "choices": row.get("choices", []),
                    "subject": row.get("subject", "")
                }
            ))
        self._register(samples)

    def evaluate(self, prediction: str, ground_truth: str) -> bool:
        pred = GPQADataset._extract_choice(prediction)
        return pred == ground_truth.strip().upper()


# ============================================================================
# ARC (AI2 Reasoning Challenge)
# ============================================================================

class ARCDataset(BenchmarkDataset):
    """ARC-Challenge — Grade-school science questions.
    Evaluation: exact choice-letter match (A/B/C/D or 1/2/3/4).
    """

    @property
    def dataset_name(self) -> str:
        return "arc"

    def load(self, data_dir: str | None = None) -> None:
        if not _HF_AVAILABLE:
            raise DatasetError("HuggingFace datasets required for ARC.")
            
        try:
            ds = hf_datasets.load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
        except Exception as exc:
            raise DatasetError(f"Failed to load ARC from HF: {exc}")
            
        samples = []
        for idx, row in enumerate(ds):
            samples.append(DatasetSample(
                sample_id=f"arc_{idx}",
                query=row.get("question", ""),
                ground_truth=row.get("answerKey", "").strip().upper(),
                difficulty="grade_school",
                domain="science",
                metadata={"choices": row.get("choices", {})}
            ))
        self._register(samples)

    def evaluate(self, prediction: str, ground_truth: str) -> bool:
        # ARC answer keys can be A, B, C, D, or 1, 2, 3, 4, etc.
        pred_norm = _normalize_text(prediction)
        gt_norm = ground_truth.strip().lower()
        if pred_norm == gt_norm:
            return True
        
        # Use GPQA extractor for letters
        if gt_norm in ["a", "b", "c", "d"]:
            return GPQADataset._extract_choice(prediction).lower() == gt_norm
            
        return gt_norm in pred_norm


# ============================================================================
# BBH (BigBench Hard)
# ============================================================================

BBH_TASKS = [
    "boolean_expressions", "causal_judgement", "date_understanding", "disambiguation_qa",
    "dyck_languages", "formal_fallacies", "geometric_shapes", "hyperbaton",
    "logical_deduction_five_objects", "logical_deduction_seven_objects",
    "logical_deduction_three_objects", "movie_recommendation", "navigate",
    "object_counting", "penguins_in_a_table", "reasoning_about_colored_objects",
    "ruin_names", "salient_translation_error_detection", "snarks", "sports_understanding",
    "temporal_sequences", "tracking_shuffled_objects_five_objects",
    "tracking_shuffled_objects_seven_objects", "tracking_shuffled_objects_three_objects",
    "web_of_lies"
]

class BBHDataset(BenchmarkDataset):
    """BigBench Hard (BBH) — Collection of 23 challenging tasks.
    Supports either a specific task (e.g., 'bbh_boolean_expressions') or 'all' for macro aggregation.
    """

    def __init__(self, task: str = "all") -> None:
        super().__init__()
        self.task = task
        if self.task != "all" and self.task not in BBH_TASKS:
            raise DatasetError(f"Unknown BBH task: {self.task}")

    @property
    def dataset_name(self) -> str:
        return f"bbh_{self.task}" if self.task != "all" else "bbh"

    def load(self, data_dir: str | None = None) -> None:
        if not _HF_AVAILABLE:
            raise DatasetError("HuggingFace datasets required for BBH.")
            
        tasks_to_load = BBH_TASKS if self.task == "all" else [self.task]
        samples = []
        for t in tasks_to_load:
            try:
                ds = hf_datasets.load_dataset("lukaemon/bbh", t, split="test")
                for idx, row in enumerate(ds):
                    samples.append(DatasetSample(
                        sample_id=f"bbh_{t}_{idx}",
                        query=row["input"],
                        ground_truth=row["target"],
                        difficulty="hard",
                        domain=t,
                        metadata={"task": t}
                    ))
            except Exception as exc:
                logger.warning(f"Failed to load BBH task {t}: {exc}")
                
        if not samples:
            raise DatasetError(f"Failed to load any BBH samples for task(s): {self.task}")
            
        self._register(samples)

    def evaluate(self, prediction: str, ground_truth: str) -> bool:
        pred_norm = _normalize_text(prediction)
        gt_norm = _normalize_text(ground_truth)
        
        # BBH is typically multiple choice or exact short phrase match
        if gt_norm == pred_norm:
            return True
        # If the GT is a letter (e.g., "A", "B", "C"), extract choice
        if len(gt_norm) == 1 and gt_norm in ["a", "b", "c", "d", "e"]:
            return GPQADataset._extract_choice(prediction).lower() == gt_norm
        # Fallback to checking if the exact normalized GT phrase is within the prediction
        return gt_norm in pred_norm


# ============================================================================
# MuSiQue
# ============================================================================

class MuSiQueDataset(BenchmarkDataset):
    """MuSiQue — Multi-hop QA dataset.
    Evaluation uses Token-F1 as primary, but also reports Exact Match (EM).
    """

    def __init__(self, f1_threshold: float = 0.6) -> None:
        super().__init__()
        self._f1_threshold = f1_threshold

    @property
    def dataset_name(self) -> str:
        return "musique"

    def load(self, data_dir: str | None = None) -> None:
        if not _HF_AVAILABLE:
            raise DatasetError("HuggingFace datasets required for MuSiQue.")
            
        try:
            # Try primary mirror
            ds = hf_datasets.load_dataset("dgslibisey/MuSiQue", split="validation")
        except Exception:
            try:
                # Fallback mirror
                ds = hf_datasets.load_dataset("fladhak/musique", split="validation")
            except Exception as exc:
                raise DatasetError(f"Failed to load MuSiQue dataset from HF: {exc}")
                
        samples = []
        for idx, row in enumerate(ds):
            samples.append(DatasetSample(
                sample_id=f"musique_{idx}",
                query=row["question"],
                ground_truth=row["answer"],
                difficulty="hard",
                domain="multi_hop_qa",
                metadata={"id": row.get("id", "")}
            ))
        self._register(samples)

    def evaluate(self, prediction: str, ground_truth: str) -> bool:
        return _compute_f1(prediction, ground_truth) >= self._f1_threshold

    def compute_metrics(self, prediction: str, ground_truth: str) -> Dict[str, float]:
        f1 = _compute_f1(prediction, ground_truth)
        pred_norm = _normalize_text(prediction)
        gt_norm = _normalize_text(ground_truth)
        em = float(pred_norm == gt_norm)
        return {
            "f1": f1,
            "em": em,
            "is_correct": float(f1 >= self._f1_threshold)
        }


# ============================================================================
# DATASET REGISTRY
# ============================================================================

DATASET_REGISTRY: Dict[str, type[BenchmarkDataset]] = {
    "gsm8k": GSM8KDataset,
    "hotpotqa": HotpotQADataset,
    "math500": MATH500Dataset,
    "gpqa": GPQADataset,
    "bbh": BBHDataset,
    "musique": MuSiQueDataset,
    "mmlu": MMLUDataset,
    "arc": ARCDataset,
}


def get_dataset(name: str) -> BenchmarkDataset:
    """Instantiate a dataset adapter by canonical name.

    Raises ``DatasetError`` if the name is not in the registry.
    """
    if name.lower().startswith("bbh_"):
        task_name = name[len("bbh_"):]
        if task_name in BBH_TASKS:
            return BBHDataset(task=task_name)
            
    cls = DATASET_REGISTRY.get(name.lower())
    if cls is None:
        raise DatasetError(
            f"Unknown dataset '{name}'. Available: {list(DATASET_REGISTRY.keys())}",
            details={"requested": name, "available": list(DATASET_REGISTRY.keys())},
        )
    return cls()
