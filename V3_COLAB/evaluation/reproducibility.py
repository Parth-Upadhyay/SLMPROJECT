"""
Reproducibility Metadata Capture
==================================

Automatically records experiment ID, configuration snapshot/hash,
git commit, random seed, Python version, framework version, dataset
version, model version, hardware/CPU/GPU information.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

from V3_COLAB.evaluation.exceptions import ReproducibilityError
from V3_COLAB.evaluation.types import ExperimentConfig

logger = logging.getLogger("EvalReproducibility")


# ============================================================================
# DATA CLASS
# ============================================================================

@dataclass
class ReproducibilityRecord:
    """Complete reproducibility metadata snapshot."""

    # ── Experiment identity ───────────────────────────────────────
    experiment_id: str
    config_snapshot: Dict[str, Any]
    config_hash: str

    # ── Source control ────────────────────────────────────────────
    git_commit: str
    git_branch: str
    git_dirty: bool

    # ── Seeds & versions ──────────────────────────────────────────
    random_seeds: list[int]
    python_version: str
    framework_version: str
    dataset_versions: Dict[str, str]
    model_versions: Dict[str, str]

    # ── Hardware ──────────────────────────────────────────────────
    hardware: Dict[str, Any]
    cpu_info: Dict[str, Any]
    gpu_info: Dict[str, Any]

    # ── Timestamp ─────────────────────────────────────────────────
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to a JSON-serializable dictionary."""
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        """Serialize to JSON string."""
        return json.dumps(self.to_dict(), indent=indent, default=str)


# ============================================================================
# METADATA CAPTURE
# ============================================================================

class ReproducibilityCapture:
    """Captures reproducibility metadata for an experiment."""

    def __init__(
        self,
        framework_version: str = "3.0.0",
        repo_root: str | Path | None = None,
    ) -> None:
        self._framework_version = framework_version
        self._repo_root = Path(repo_root) if repo_root else Path.cwd()

    def capture(
        self,
        config: ExperimentConfig,
        dataset_versions: Dict[str, str] | None = None,
        model_versions: Dict[str, str] | None = None,
    ) -> ReproducibilityRecord:
        """Capture all reproducibility metadata.

        Parameters
        ----------
        config : ExperimentConfig
            The experiment configuration to snapshot.
        dataset_versions : dict, optional
            Map of dataset name → version string.
        model_versions : dict, optional
            Map of model name → version string.

        Returns
        -------
        ReproducibilityRecord
        """
        git_commit, git_branch, git_dirty = self._get_git_info()

        return ReproducibilityRecord(
            experiment_id=config.experiment_id,
            config_snapshot=self._config_to_dict(config),
            config_hash=config.config_hash,
            git_commit=git_commit,
            git_branch=git_branch,
            git_dirty=git_dirty,
            random_seeds=list(config.random_seeds),
            python_version=platform.python_version(),
            framework_version=self._framework_version,
            dataset_versions=dataset_versions or {d: "latest" for d in config.dataset_names},
            model_versions=model_versions or {m: "latest" for m in config.model_names},
            hardware=self._get_hardware_info(),
            cpu_info=self._get_cpu_info(),
            gpu_info=self._get_gpu_info(),
        )

    def _config_to_dict(self, config: ExperimentConfig) -> Dict[str, Any]:
        """Convert config to dict, handling non-serializable fields."""
        return {
            "experiment_id": config.experiment_id,
            "dataset_names": config.dataset_names,
            "model_names": config.model_names,
            "framework_names": config.framework_names,
            "random_seeds": config.random_seeds,
            "ablation_mode": config.ablation_mode.value if config.ablation_mode else None,
            "ablation_components": config.ablation_components,
            "max_samples": config.max_samples,
            "parallel_workers": config.parallel_workers,
            "output_dir": config.output_dir,
        }

    def _get_git_info(self) -> tuple[str, str, bool]:
        """Get git commit hash, branch, and dirty status."""
        try:
            commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=str(self._repo_root),
                stderr=subprocess.DEVNULL,
            ).decode().strip()
        except (subprocess.CalledProcessError, FileNotFoundError):
            commit = "unknown"

        try:
            branch = subprocess.check_output(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                cwd=str(self._repo_root),
                stderr=subprocess.DEVNULL,
            ).decode().strip()
        except (subprocess.CalledProcessError, FileNotFoundError):
            branch = "unknown"

        try:
            status = subprocess.check_output(
                ["git", "status", "--porcelain"],
                cwd=str(self._repo_root),
                stderr=subprocess.DEVNULL,
            ).decode().strip()
            dirty = len(status) > 0
        except (subprocess.CalledProcessError, FileNotFoundError):
            dirty = False

        return commit, branch, dirty

    def _get_hardware_info(self) -> Dict[str, Any]:
        """Get general hardware information."""
        try:
            import psutil  # type: ignore[import-untyped]
            mem = psutil.virtual_memory()
            return {
                "platform": platform.platform(),
                "machine": platform.machine(),
                "processor": platform.processor(),
                "total_memory_bytes": mem.total,
                "available_memory_bytes": mem.available,
                "cpu_count_physical": psutil.cpu_count(logical=False),
                "cpu_count_logical": psutil.cpu_count(logical=True),
            }
        except ImportError:
            return {
                "platform": platform.platform(),
                "machine": platform.machine(),
                "processor": platform.processor(),
                "cpu_count_logical": os.cpu_count(),
            }

    def _get_cpu_info(self) -> Dict[str, Any]:
        """Get CPU-specific information."""
        return {
            "architecture": platform.machine(),
            "processor": platform.processor(),
            "python_compiler": platform.python_compiler(),
            "cpu_count": os.cpu_count(),
        }

    def _get_gpu_info(self) -> Dict[str, Any]:
        """Get GPU information if available."""
        # Try nvidia-smi
        try:
            output = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                 "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL,
            ).decode().strip()
            gpus = []
            for line in output.split("\n"):
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 3:
                    gpus.append({
                        "name": parts[0],
                        "memory_mb": parts[1],
                        "driver_version": parts[2],
                    })
            return {"nvidia_gpus": gpus}
        except (subprocess.CalledProcessError, FileNotFoundError):
            pass

        # Try PyTorch
        try:
            import torch  # type: ignore[import-untyped]
            if torch.cuda.is_available():
                gpus = []
                for i in range(torch.cuda.device_count()):
                    props = torch.cuda.get_device_properties(i)
                    gpus.append({
                        "name": props.name,
                        "memory_mb": props.total_mem // (1024 * 1024),
                        "compute_capability": f"{props.major}.{props.minor}",
                    })
                return {"cuda_gpus": gpus, "cuda_version": torch.version.cuda}
            return {"cuda_available": False}
        except ImportError:
            return {"gpu_detection": "unavailable"}
