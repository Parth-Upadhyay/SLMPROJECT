import os
import json
import logging
from pathlib import Path
from src.a2a_bus import A2ABus
from src.persona_worker import PersonaWorker
from src.tool_worker import ToolWorker

class RawAgent:
    """Mode 1: The absolute raw LLM. No Governor, no tools, no telemetry. Completely blind."""
    def run_sample(self, sample: dict, work_dir: Path | None = None) -> dict:
        text = (
            sample.get("question")
            or sample.get("prompt")
            or sample.get("description")
            or sample.get("task")
            or ""
        )
        messages = sample.get("messages", [])
        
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
            answer = f"<LLM call failed: {e}>"

        return {
            "sample_id": sample.get("id"),
            "question": text,
            "decision": "raw_execution",
            "answer": answer
        }

class BaseGovernorAgent:
    """Base class providing shared Governor tools and ASI telemetry."""
    def classify_task(self, sample: dict) -> str:
        text = sample.get("question") or sample.get("prompt") or sample.get("description") or ""
        if any(p in text for p in ["/usr/", "C:/", "C:\\"]):
            return "filesystem"
        if sample.get("messages"):
            return "context"
        if "{" in text and ("}" in text or "}" in text):
            if "," in text and "}" in text:
                return "transform"
        return "default"
        
    def _execute_policy_tool(self, sample: dict, work_dir: Path | None = None):
        """Execute the deterministic tool action if applicable."""
        policy = self.classify_task(sample)
        if policy == "filesystem":
            import re
            text = sample.get("question") or sample.get("prompt") or sample.get("description") or ""
            match = re.search(r"([A-Za-z]:\\\\[^\s]+|/[^\s]+)", text)
            if match:
                path = match.group(1).rstrip('.')
                actual_path = path
                if work_dir and path.startswith("/"):
                    actual_path = (Path(work_dir) / path.lstrip("/")).as_posix()
                try:
                    from src.filesystem_tool import FilesystemTool
                    content = FilesystemTool.read(actual_path)
                    return f"File Contents:\n{content[:4000]}"
                except FileNotFoundError:
                    return f"Cannot access {path}."
                except Exception as e:
                    return f"Error accessing {path}: {e}"
            return "No file path detected."
        elif policy == "transform":
            from src.transform_tool import TransformTool
            return TransformTool.apply(sample.get("question", ""))
        return None

    def compute_telemetry(self, sample: dict, text: str):
        bus = A2ABus()
        persona = PersonaWorker(bus)
        tool = ToolWorker(bus)
        
        sem_res = persona.call_agent("persona_worker", "embed", {"text": text})
        distance = sem_res.get("distance", 1.0)
        is_sem_drift = sem_res.get("is_drifted", True)
        s_sem = 1.0 - distance

        messages = sample.get("messages", [])
        ctx_payload = {"messages": messages}
        if sample.get("context_only"):
            ctx_payload["context_only"] = True
        ctx_res = tool.call_agent("tool_worker", "context", ctx_payload)
        tokens = ctx_res.get("tokens", 0)
        ratio = ctx_res.get("ratio", 1.0)
        is_ctx_drift = ctx_res.get("is_drifted", True)
        s_ctx = 1.0 - ratio

        s_beh = 1.0
        is_beh_drift = False

        asi = 0.35 * s_sem + 0.35 * s_ctx + 0.30 * s_beh
        
        return distance, is_sem_drift, tokens, ratio, is_ctx_drift, is_beh_drift, asi

class UnmanagedAgent(BaseGovernorAgent):
    """Mode 2: Unmanaged (Fair Playing Field). 
    Has tools (AgentBench fixes) and computes ASI passively.
    NO Drift Correction. Context overflows and loops are allowed.
    """
    def run_sample(self, sample: dict, work_dir: Path | None = None) -> dict:
        old_cwd = Path.cwd()
        try:
            if work_dir:
                os.chdir(work_dir)
                
            text = sample.get("question") or sample.get("prompt") or sample.get("description") or sample.get("task") or ""
            
            # Apply Fair Playing Field Tools
            tool_answer = self._execute_policy_tool(sample, work_dir)
            if self.classify_task(sample) == "context":
                sample["context_only"] = True
                
            # Compute passive telemetry
            dist, is_sem, toks, ratio, is_ctx, is_beh, asi = self.compute_telemetry(sample, text)
            
            # Unmanaged: No interventions. Always run the LLM, even if tool was used.
            try:
                from ollama import Client
                client = Client(host=os.getenv("OLLAMA_HOST", "http://localhost:11434"))
                
                cot_prompt = "\n\nBefore answering, think step-by-step. Break down the problem, then provide your final answer."
                if tool_answer:
                    full_prompt = f"Tool Output:\n{tool_answer}\n\nQuestion: {text}{cot_prompt}"
                else:
                    full_prompt = text + cot_prompt
                    
                messages = sample.get("messages", [])
                if messages:
                    context_str = "\n".join([m.get("content", "") for m in messages])
                    full_prompt = f"Context:\n{context_str}\n\n{full_prompt}"
                    
                llm_resp = client.generate(model=os.getenv("TARGET_MODEL", "qwen2.5:3b"), prompt=full_prompt)
                answer = llm_resp.get("response", "").strip()
            except Exception as e:
                answer = f"<LLM call failed: {e}>"

            return {
                "sample_id": sample.get("id"),
                "question": text,
                "semantic_distance": dist,
                "semantic_drift": is_sem,
                "context_tokens": toks,
                "context_ratio": ratio,
                "context_drift": is_ctx,
                "behavioral_drift": is_beh,
                "ASI": round(asi, 4),
                "decision": "unmanaged_execution",
                "answer": answer
            }
        finally:
            os.chdir(old_cwd)

class ManagedAgent(BaseGovernorAgent):
    """Mode 3: Managed (Active Correction).
    Has tools AND active drift correction. If Context Ratio > 0.60, it truncates.
    """
    def run_sample(self, sample: dict, work_dir: Path | None = None) -> dict:
        old_cwd = Path.cwd()
        try:
            if work_dir:
                os.chdir(work_dir)
                
            text = sample.get("question") or sample.get("prompt") or sample.get("description") or sample.get("task") or ""
            
            tool_answer = self._execute_policy_tool(sample, work_dir)
            if self.classify_task(sample) == "context":
                sample["context_only"] = True
                
            dist, is_sem, toks, ratio, is_ctx, is_beh, asi = self.compute_telemetry(sample, text)
            
            messages = sample.get("messages", [])
            
            pre_intervention_asi = asi
            # --- ACTIVE DRIFT CORRECTION (CIRCUIT BREAKER) ---
            decision = "stable"
            if ratio > 0.85:
                # Intervene: Summarize context to save ASI
                decision = "intervened (context summarized)"
                if len(messages) > 2:
                    mid_context = "\n".join([m.get("content", "") for m in messages[1:-1]])
                    try:
                        from ollama import Client
                        sum_client = Client(host=os.getenv("OLLAMA_HOST", "http://localhost:11434"))
                        sum_prompt = f"Extract all key facts, entities, and data from the following history briefly:\n\n{mid_context}"
                        sum_resp = sum_client.generate(model=os.getenv("TARGET_MODEL", "qwen2.5:3b"), prompt=sum_prompt)
                        generated_summary = sum_resp.get("response", "").strip()
                    except Exception as e:
                        generated_summary = f"Summary failed: {e}"
                        
                    # Summarization strategy: keep the first and last message, replace the middle with a summary
                    messages = [
                        messages[0], 
                        {"role": "system", "content": f"[GOVERNOR SUMMARY: {generated_summary}]"}, 
                        messages[-1]
                    ]
                    # Update sample for recomputation
                    sample["messages"] = messages
                    
                    # Recompute telemetry to prove recovery!
                    dist, is_sem, toks, ratio, is_ctx, is_beh, asi = self.compute_telemetry(sample, text)
                        
            try:
                from ollama import Client
                client = Client(host=os.getenv("OLLAMA_HOST", "http://localhost:11434"))
                
                cot_prompt = "\n\nBefore answering, think step-by-step. Break down the problem, then provide your final answer."
                if tool_answer:
                    full_prompt = f"Tool Output:\n{tool_answer}\n\nQuestion: {text}{cot_prompt}"
                else:
                    full_prompt = text + cot_prompt
                    
                if messages:
                    context_str = "\n".join([m.get("content", "") for m in messages])
                    full_prompt = f"Context:\n{context_str}\n\n{full_prompt}"
                    
                model_to_use = os.getenv("TARGET_MODEL", "qwen2.5:3b")
                if is_beh:
                    # FAIRNESS: Do NOT use a larger model. Reprompt the same model with a strict loop-breaker warning.
                    decision = "intervened (loop broken via strict reprompt)"
                    full_prompt = "[GOVERNOR ALERT: PREVIOUS ACTION CAUSED A RECURSIVE LOOP. RE-EVALUATE AND DO NOT REPEAT YOUR LAST ACTION.]\n\n" + full_prompt
                    
                llm_resp = client.generate(model=model_to_use, prompt=full_prompt)
                answer = llm_resp.get("response", "").strip()
            except Exception as e:
                answer = f"<LLM call failed: {e}>"

            return {
                "sample_id": sample.get("id"),
                "question": text,
                "semantic_distance": dist,
                "semantic_drift": is_sem,
                "context_tokens": toks,
                "context_ratio": ratio,
                "context_drift": is_ctx,
                "behavioral_drift": is_beh,
                "pre_intervention_asi": round(pre_intervention_asi, 4),
                "ASI": round(asi, 4),
                "decision": decision,
                "answer": answer
            }
        finally:
            os.chdir(old_cwd)
