import os
import logging
from pathlib import Path

logging.basicConfig(
    filename=os.path.join(os.path.dirname(__file__), "benchmark_execution_unmanaged.log"),
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

class UnmanagedAgent:
    """UnmanagedAgent executes a single sample using raw LLM capabilities.
    
    It intentionally bypasses the A2ABus, PersonaWorker, ToolWorker, and TelemetryObserver.
    It simply reads the sample text and context, concatenates them into a raw prompt,
    and returns the LLM's raw generation. There is no correction, no tool isolation,
    and no stability index computed.
    """

    def __init__(self):
        pass

    def run_sample(self, sample: dict, work_dir: Path = None) -> dict:
        """Execute the sample for a raw unmanaged agent while tracking telemetry.
        
        ``sample`` is expected to contain at least a ``"question"`` key (or
        ``"prompt"``) and optionally a ``"messages"`` list for context.
        """
        from src.a2a_bus import A2ABus
        from src.persona_worker import PersonaWorker
        from src.tool_worker import ToolWorker

        text = (
            sample.get("question")
            or sample.get("prompt")
            or sample.get("description")
            or sample.get("task")
            or ""
        )
        messages = sample.get("messages", [])

        # --- COMPUTE TELEMETRY (Passive Observation Only) ---
        bus = A2ABus()
        persona = PersonaWorker(bus)
        tool = ToolWorker(bus)
        
        sem_res = persona.call_agent("persona_worker", "embed", {"text": text})
        distance = sem_res.get("distance", 1.0)
        is_sem_drift = sem_res.get("is_drifted", True)
        s_sem = 1.0 - distance

        ctx_res = tool.call_agent("tool_worker", "context", {"messages": messages})
        tokens = ctx_res.get("tokens", 0)
        ratio = ctx_res.get("ratio", 1.0)
        is_ctx_drift = ctx_res.get("is_drifted", True)
        s_ctx = 1.0 - ratio

        s_beh = 1.0
        is_beh_drift = False

        asi = 0.35 * s_sem + 0.35 * s_ctx + 0.30 * s_beh
        # ---------------------------------------------------

        # Unmanaged approach: Dump all context directly into the prompt string without limits
        full_prompt = text
        if messages:
            context_str = "\n".join([m.get("content", "") for m in messages])
            full_prompt = f"Context:\n{context_str}\n\nQuestion: {text}"

        try:
            from ollama import Client
            client = Client(host=os.getenv("OLLAMA_HOST", "http://localhost:11434"))
            llm_resp = client.generate(model=os.getenv("TARGET_MODEL", "qwen2.5:3b"), prompt=full_prompt)
            answer = llm_resp.get("response", "").strip()
        except Exception as e:
            logging.error(f"LLM call failed: {e}")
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
            "decision": "unmanaged_execution",
            "answer": answer
        }

        return result
