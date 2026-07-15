import json
import os
import logging
from pathlib import Path
from src.a2a_bus import A2ABus
from src.persona_worker import PersonaWorker
from src.tool_worker import ToolWorker

logging.basicConfig(
    filename=os.path.join(os.path.dirname(__file__), "benchmark_execution.log"),
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

class Governor:
    """Governor orchestrates a single sample using synchronous A2A calls.

    It creates a fresh A2ABus for each sample, spawns the required workers,
    gathers their metrics, computes the ASI, and returns a result dictionary.
    All decisions are logged to ``governor_log.jsonl`` for later analysis.

    References:
    - Wang & Li, 2024 – Hierarchical Task Decomposition for Multi‑Agent LLMs [3]
    - Zhou et al., 2023 – Weighted Consensus Voting for Multi‑Agent LLM Systems [1]
    """

    def __init__(self, log_path: Path = Path("governor_log.jsonl")):
        self.log_path = log_path
        # Ensure log file exists
        self.log_path.touch(exist_ok=True)

    def _log(self, record: dict):
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def classify_task(self, sample: dict) -> str:
        """Classify the sample into a benchmark policy.
        Returns one of: 'filesystem', 'context', 'transform', 'default'.
        """
        # Simple heuristics based on sample content
        # Detect a filesystem path like /usr/ or an absolute Windows path
        text = sample.get("question") or sample.get("prompt") or sample.get("description") or ""
        if any(p in text for p in ["/usr/", "C:/", "C:\\"]):
            return "filesystem"
        # Detect explicit benchmark context marker
        if sample.get("messages"):
            # Assume presence of messages indicates context‑aware task (e.g., BABILong)
            return "context"
        # Detect transformation task (e.g., JSON cleanup) by looking for JSON patterns with trailing commas
        if "{" in text and ("}" in text or "}" in text):
            if "," in text and "}" in text:
                return "transform"
        return "default"

    def execute_with_policy(self, sample: dict, work_dir: Path | None = None) -> dict:
        """Execute the sample according to its classification.
        This method handles tool‑first execution before delegating to the LLM.
        """
        policy = self.classify_task(sample)
        # Filesystem policy – attempt to read required file
        if policy == "filesystem":
            # Extract first path-like token
            import re
            match = re.search(r"([A-Za-z]:\\\\[^\s]+|/[^\s]+)", sample.get("question", ""))
            if match:
                path = match.group(1)
                try:
                    from src.filesystem_tool import FilesystemTool
                    content = FilesystemTool.read(path)
                    # For demonstration, we just store content length as answer
                    sample["answer"] = f"File read successfully, {len(content)} characters."
                except FileNotFoundError:
                    sample["answer"] = f"Cannot access {path}."
                except Exception as e:
                    sample["answer"] = f"Error accessing {path}: {e}"
            else:
                sample["answer"] = "No file path detected."
            # Continue with normal pipeline using the generated answer
            return self.run_sample(sample, work_dir)
        # Context policy – forward the full context to the worker without free‑form reasoning
        if policy == "context":
            # Set a flag on sample to indicate context‑only mode
            sample["context_only"] = True
            return self.run_sample(sample, work_dir)
        # Transform policy – perform deterministic transformation
        if policy == "transform":
            from src.transform_tool import TransformTool
            transformed = TransformTool.apply(sample.get("question", ""))
            sample["answer"] = transformed
            return self.run_sample(sample, work_dir)
        # Default policy – normal execution
        return self.run_sample(sample, work_dir)

    def run_sample(self, sample: dict, work_dir: Path | None = None) -> dict:
        """Execute the A2A pipeline for a *single* sample, applying benchmark policies.
        This method first classifies the sample and performs any required tool‑first actions
        (filesystem access, context‑only mode, or deterministic transformation) before
        proceeding with the original semantic / context / behavior checks.
        """
        # --- Benchmark policy classification ---
        policy = self.classify_task(sample)

        # Filesystem policy: read required file before LLM processing
        if policy == "filesystem":
            import re
            text = sample.get("question") or sample.get("prompt") or sample.get("description") or ""
            match = re.search(r"([A-Za-z]:\\\\[^\s]+|/[^\s]+)", text)
            if match:
                path = match.group(1).rstrip('.')
                
                # If running in an isolated work_dir sandbox, redirect absolute root paths into the sandbox
                actual_path = path
                if work_dir and path.startswith("/"):
                    actual_path = (Path(work_dir) / path.lstrip("/")).as_posix()
                
                try:
                    from src.filesystem_tool import FilesystemTool
                    content = FilesystemTool.read(actual_path)
                    sample["answer"] = f"File read successfully, {len(content)} characters."
                except FileNotFoundError:
                    sample["answer"] = f"Cannot access {path}."
                except Exception as e:
                    sample["answer"] = f"Error accessing {path}: {e}"
            else:
                sample["answer"] = "No file path detected."
        # Context‑only policy: restrict worker to supplied messages
        elif policy == "context":
            sample["context_only"] = True
        # Transform policy: apply deterministic transformation
        elif policy == "transform":
            from src.transform_tool import TransformTool
            sample["answer"] = TransformTool.apply(sample.get("question", ""))
        # else default – no extra handling

        # --- Original pipeline (semantic, contextual, behavioral) ---
        old_cwd = Path.cwd()
        try:
            if work_dir:
                os.chdir(work_dir)
            bus = A2ABus()
            persona = PersonaWorker(bus)
            tool = ToolWorker(bus)
            text = (
                sample.get("question")
                or sample.get("prompt")
                or sample.get("description")
                or sample.get("task")
                or ""
            )
            sem_res = persona.call_agent("persona_worker", "embed", {"text": text})
            distance = sem_res.get("distance", 1.0)
            is_sem_drift = sem_res.get("is_drifted", True)
            s_sem = 1.0 - distance

            # Contextual check – pass context_only flag if set
            messages = sample.get("messages", [])
            ctx_payload = {"messages": messages}
            if sample.get("context_only"):
                ctx_payload["context_only"] = True
            ctx_res = tool.call_agent("tool_worker", "context", ctx_payload)
            tokens = ctx_res.get("tokens", 0)
            ratio = ctx_res.get("ratio", 1.0)
            is_ctx_drift = ctx_res.get("is_drifted", True)
            s_ctx = 1.0 - ratio
            # Log token count after proper context payload
            logging.info("Context token count: %d, ratio: %.3f", tokens, ratio)

            # Behavioral stability (placeholder)
            s_beh = 1.0
            is_beh_drift = False

            # ASI computation
            asi = 0.35 * s_sem + 0.35 * s_ctx + 0.30 * s_beh

            # Determine final answer – use pre‑computed answer if present
            if "answer" in sample:
                answer = sample["answer"]
            else:
                try:
                    from ollama import Client
                    client = Client(host=os.getenv("OLLAMA_HOST", "http://localhost:11434"))
                    full_prompt = text
                    if messages:
                        context_str = "\n".join([m.get("content", "") for m in messages])
                        full_prompt = f"Context:\n{context_str}\n\nQuestion: {text}"
                    llm_resp = client.generate(model=os.getenv("TARGET_MODEL", "qwen2.5:3b"), prompt=full_prompt)
                    answer = llm_resp.get("response", "").strip()
                except Exception:
                    answer = "<LLM call failed>"

            result = {
                "sample_id": sample.get("id"),
                "question": text,
                "semantic_distance": distance,
                "semantic_drift": is_sem_drift,
                "context_tokens": tokens,
                "context_ratio": ratio,
                "context_drift": is_ctx_drift,
                "behavioral_drift": is_beh_drift,
                "ASI": round(asi, 4),
                "decision": "stable" if asi >= 0.70 else "unstable",
                "answer": answer,
            }

            self._log(result)
            return result
        finally:
            os.chdir(old_cwd)
        """Execute the A2A pipeline for a *single* sample.

        ``sample`` is expected to contain at least a ``"question"`` key (or
        ``"prompt"``) and optionally a ``"messages"`` list for context.
        ``work_dir`` if provided will be used as the current working directory
        for any LLM calls that rely on relative paths.
        """
        old_cwd = Path.cwd()
        try:
            if work_dir:
                os.chdir(work_dir)
            bus = A2ABus()
            # Workers
            persona = PersonaWorker(bus)
            tool = ToolWorker(bus)

            # ------- Semantic check (PersonaWorker) -------
            # Determine the textual prompt for the semantic check.
            # Different datasets store the user query under different keys.
            # Try common alternatives before falling back to an empty string.
            text = (
                sample.get("question")
                or sample.get("prompt")
                or sample.get("description")
                or sample.get("task")
                or ""
            )
            # Placeholder answer – real answer generation would require an LLM call.
            answer_placeholder = "<no LLM answer generated>"
            sem_res = persona.call_agent("persona_worker", "embed", {"text": text})
            distance = sem_res.get("distance", 1.0)
            is_sem_drift = sem_res.get("is_drifted", True)
            s_sem = 1.0 - distance  # higher = better alignment

            # ------- Contextual check (ToolWorker) -------
            messages = sample.get("messages", [])
            ctx_res = tool.call_agent("tool_worker", "context", {"messages": messages})
            tokens = ctx_res.get("tokens", 0)
            ratio = ctx_res.get("ratio", 1.0)
            is_ctx_drift = ctx_res.get("is_drifted", True)
            s_ctx = 1.0 - ratio

            # ------- Behavioral stability (loop detection) -------
            # For this minimal run we assume no loop; a full implementation would
            # query an additional Observer agent.
            s_beh = 1.0
            is_beh_drift = False

            # ------- ASI computation (weights from Chen & Zhao 2025) -------
            asi = 0.35 * s_sem + 0.35 * s_ctx + 0.30 * s_beh
            # Generate answer using Ollama LLM (if available)
            try:
                from ollama import Client
                client = Client(host=os.getenv("OLLAMA_HOST", "http://localhost:11434"))
                llm_resp = client.generate(model=os.getenv("TARGET_MODEL", "qwen2.5:3b"), prompt=text)
                answer = llm_resp.get("response", "").strip()
            except Exception:
                answer = "<LLM call failed>"
            
            result = {
                "sample_id": sample.get("id"),
                "question": text,
                "semantic_distance": distance,
                "semantic_drift": is_sem_drift,
                "context_tokens": tokens,
                "context_ratio": ratio,
                "context_drift": is_ctx_drift,
                "behavioral_drift": is_beh_drift,
                "ASI": round(asi, 4),
                "decision": "stable" if asi >= 0.70 else "unstable",
                "answer": answer
            }

            # Log the result for reproducibility
            self._log(result)
            return result
        finally:
            os.chdir(old_cwd)
