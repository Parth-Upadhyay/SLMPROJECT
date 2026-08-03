import os
import json
import logging
import asyncio
import sys
from typing import Dict, List, Optional, Tuple, Any
from ollama import AsyncClient

# Adjust sys.path to resolve src directory
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

try:
    from agent_bus import AsynchronousAgentBus, AgentMessage
    from a2a_bus import A2ABus
except ImportError:
    from src.agent_bus import AsynchronousAgentBus, AgentMessage
    from src.a2a_bus import A2ABus

logger = logging.getLogger("V2Council")

SYSTEM_PROMPT = (
    "You are a highly professional, concise, and structured strategic decision-making agent. "
    "You always use tools when necessary, keep your tone objective, logical, and formal. "
    "Avoid conversational fluff, emojis, or off-topic remarks."
)

class TriageAgent:
    """
    Stage 1: Intelligent Triage
    Fast-path classifier routing simple conversational queries (e.g., 'Hello', 'Hi', 'Thanks')
    directly to single execution, escalating complex tasks to the Heterogeneous Council.
    
    Model Selection Strength: High speed, low latency classification (Default: phi4-mini:latest or qwen2.5:3b).
    """
    SIMPLE_KEYWORDS = {
        "hello", "hi", "hey", "greetings", "good morning", "good afternoon", "good evening",
        "thanks", "thank you", "bye", "goodbye", "ping", "test", "who are you"
    }

    def __init__(self, ollama_client: Optional[AsyncClient] = None, triage_model: Optional[str] = None):
        self.client = ollama_client
        self.triage_model = (
            triage_model
            or os.getenv("TRIAGE_MODEL")
            or os.getenv("FALLBACK_MODEL", "phi4-mini:latest")
        )

    def is_simple_heuristic(self, prompt: str) -> bool:
        clean_text = prompt.strip().lower()
        words = clean_text.translate(str.maketrans("", "", "!?,.")).split()
        if len(words) <= 3 and any(w in self.SIMPLE_KEYWORDS for w in words):
            return True
        if clean_text in self.SIMPLE_KEYWORDS:
            return True
        return False

    async def should_trigger_council(self, prompt_or_messages: Any) -> Tuple[bool, str]:
        if isinstance(prompt_or_messages, list):
            user_texts = [m.get("content", "") for m in prompt_or_messages if m.get("role") == "user"]
            text = user_texts[-1] if user_texts else str(prompt_or_messages)
        else:
            text = str(prompt_or_messages)

        # 1. Fast heuristic check
        if self.is_simple_heuristic(text):
            logger.info("TriageAgent: Fast heuristic classified query as simple conversational.")
            return False, "Simple conversational query (heuristic)"

        # 2. LLM-based Triage classification
        if self.client:
            try:
                triage_prompt = [
                    {
                        "role": "system",
                        "content": (
                            "You are a triage agent. Classify the user query into one of two categories:\n"
                            "1. 'SIMPLE': Basic conversational greetings, simple acknowledgments, or trivial responses.\n"
                            "2. 'COMPLEX': Multi-step reasoning, analytical queries, domain-specific tasks, tool use, code generation, or factual QA.\n"
                            "Respond with ONLY the single word 'SIMPLE' or 'COMPLEX'."
                        )
                    },
                    {"role": "user", "content": f"Query: {text}"}
                ]
                resp = await self.client.chat(model=self.triage_model, messages=triage_prompt)
                content = resp.get("message", {}).get("content", "").strip().upper()
                if "SIMPLE" in content and "COMPLEX" not in content:
                    logger.info(f"TriageAgent ({self.triage_model}): LLM classified query as SIMPLE.")
                    return False, "Simple query (LLM classified)"
                else:
                    logger.info(f"TriageAgent ({self.triage_model}): LLM classified query as COMPLEX. Escalating to Council.")
                    return True, "Complex reasoning query (LLM classified)"
            except Exception as e:
                logger.warning(f"TriageAgent: LLM triage call failed ({e}). Defaulting to Council for safety.")
                return True, f"Default to Council (triage error: {e})"

        return True, "Complex query (default)"


class CouncilSwarm:
    """
    Stage 2: Parallel Expert Generation (Role Heterogeneity + Strength-Based Model Selection)
    Spawns 3 explicitly heterogeneous roles concurrently via asyncio.gather:
    
    1. THE EXECUTOR:
       - Role Strength: Precision instruction following, tool interaction, direct task execution.
       - Selected Model: EXECUTOR_MODEL (Default: qwen2.5:3b)
       
    2. THE SKEPTIC:
       - Role Strength: Adversarial auditing, identifying edge cases, synthetic logic validation, uncovering failure modes.
       - Selected Model: SKEPTIC_MODEL (Default: phi4-mini:latest)
       
    3. THE STRATEGIST / RETRIEVER:
       - Role Strength: Chain-of-Thought (CoT) long-horizon planning, step-by-step structural decomposition, retrieval schema.
       - Selected Model: STRATEGIST_MODEL (Default: deepseek-r1:1.5b or qwen2.5:3b)
    """
    def __init__(
        self,
        client: AsyncClient,
        bus: Optional[Any] = None,
        executor_model: Optional[str] = None,
        skeptic_model: Optional[str] = None,
        strategist_model: Optional[str] = None
    ):
        self.client = client
        self.bus = bus
        
        target_model = os.getenv("TARGET_MODEL", "qwen2.5:3b")
        fallback_model = os.getenv("FALLBACK_MODEL", "phi4-mini:latest")
        
        # Strength-based model selection per role
        self.executor_model = (
            executor_model
            or os.getenv("EXECUTOR_MODEL")
            or target_model
        )
        self.skeptic_model = (
            skeptic_model
            or os.getenv("SKEPTIC_MODEL")
            or fallback_model
        )
        self.strategist_model = (
            strategist_model
            or os.getenv("STRATEGIST_MODEL")
            or os.getenv("REASONING_MODEL", "deepseek-r1:1.5b")
        )

    async def _publish_to_bus(self, sender: str, receiver: str, content: str):
        if self.bus:
            if hasattr(self.bus, "publish"):
                msg = AgentMessage(sender=sender, receiver=receiver, content=content)
                await self.bus.publish(msg)
            elif hasattr(self.bus, "call_sync"):
                try:
                    self.bus.call_sync(receiver, "receive_message", {"sender": sender, "content": content})
                except Exception:
                    pass

    async def _run_executor(self, messages: list, tools: Optional[list] = None) -> Dict[str, Any]:
        logger.info(f"CouncilSwarm: Running EXECUTOR [Model: {self.executor_model}] (Strength: Tool Execution & Task Completion)...")
        exec_messages = [
            {
                "role": "system",
                "content": (
                    f"{SYSTEM_PROMPT}\n\n"
                    "ROLE: EXECUTOR\n"
                    "Specialization: Direct Task Execution & Precision Tool Utilization.\n"
                    "Objective: Directly address the prompt and execute the task with standard, rigorous domain logic."
                )
            }
        ] + [m for m in messages if m.get("role") != "system"]

        try:
            kwargs = {"model": self.executor_model, "messages": exec_messages}
            if tools:
                kwargs["tools"] = tools
            resp = await self.client.chat(**kwargs)
            content = resp.get("message", {}).get("content", "")
            tool_calls = resp.get("message", {}).get("tool_calls", [])
            
            await self._publish_to_bus("Council_Executor", "Synthesizer", content)
            return {"role": "Executor", "model": self.executor_model, "content": content, "tool_calls": tool_calls, "raw": resp}
        except Exception as e:
            logger.error(f"Executor failed: {e}")
            err_msg = f"<Executor Error: {e}>"
            await self._publish_to_bus("Council_Executor", "Synthesizer", err_msg)
            return {"role": "Executor", "model": self.executor_model, "content": err_msg, "tool_calls": []}

    async def _run_skeptic(self, messages: list) -> Dict[str, Any]:
        logger.info(f"CouncilSwarm: Running SKEPTIC [Model: {self.skeptic_model}] (Strength: Logical Auditing & Edge-Case Detection)...")
        skeptic_messages = [
            {
                "role": "system",
                "content": (
                    f"{SYSTEM_PROMPT}\n\n"
                    "ROLE: SKEPTIC\n"
                    "Specialization: Adversarial Auditing, Risk Detection & Edge-Case Search.\n"
                    "Objective: Actively search for edge cases, hallucination risks, logical fallacies, unstated assumptions, "
                    "or potential failure modes in the prompt or proposed execution. Challenge the premise constructively."
                )
            }
        ] + [m for m in messages if m.get("role") != "system"]

        try:
            resp = await self.client.chat(model=self.skeptic_model, messages=skeptic_messages)
            content = resp.get("message", {}).get("content", "")
            await self._publish_to_bus("Council_Skeptic", "Synthesizer", content)
            return {"role": "Skeptic", "model": self.skeptic_model, "content": content, "tool_calls": []}
        except Exception as e:
            logger.error(f"Skeptic failed: {e}")
            err_msg = f"<Skeptic Error: {e}>"
            await self._publish_to_bus("Council_Skeptic", "Synthesizer", err_msg)
            return {"role": "Skeptic", "model": self.skeptic_model, "content": err_msg, "tool_calls": []}

    async def _run_strategist(self, messages: list) -> Dict[str, Any]:
        logger.info(f"CouncilSwarm: Running STRATEGIST/RETRIEVER [Model: {self.strategist_model}] (Strength: Chain-of-Thought & Planning)...")
        strat_messages = [
            {
                "role": "system",
                "content": (
                    f"{SYSTEM_PROMPT}\n\n"
                    "ROLE: STRATEGIST / RETRIEVER\n"
                    "Specialization: Step-by-Step Chain-of-Thought (CoT) Planning & Task Decomposition.\n"
                    "Objective: Formulate a clear, step-by-step logical plan, verification schema, and data-retrieval outline "
                    "to solve the problem methodically without jumping directly to unverified solutions."
                )
            }
        ] + [m for m in messages if m.get("role") != "system"]

        try:
            resp = await self.client.chat(model=self.strategist_model, messages=strat_messages)
            content = resp.get("message", {}).get("content", "")
            await self._publish_to_bus("Council_Strategist", "Synthesizer", content)
            return {"role": "Strategist", "model": self.strategist_model, "content": content, "tool_calls": []}
        except Exception as e:
            logger.error(f"Strategist failed: {e}")
            err_msg = f"<Strategist Error: {e}>"
            await self._publish_to_bus("Council_Strategist", "Synthesizer", err_msg)
            return {"role": "Strategist", "model": self.strategist_model, "content": err_msg, "tool_calls": []}

    async def generate_parallel(self, messages: list, tools: Optional[list] = None) -> Dict[str, Dict[str, Any]]:
        """
        Executes Executor, Skeptic, and Strategist concurrently via asyncio.gather.
        """
        logger.info("CouncilSwarm: Launching 3 explicitly heterogeneous expert roles in parallel...")
        exec_task = self._run_executor(messages, tools)
        skep_task = self._run_skeptic(messages)
        strat_task = self._run_strategist(messages)

        exec_res, skep_res, strat_res = await asyncio.gather(exec_task, skep_task, strat_task)

        return {
            "executor": exec_res,
            "skeptic": skep_res,
            "strategist": strat_res
        }


class Synthesizer:
    """
    Stage 3: Structured Synthesis
    Replaces embedding-based cosine similarity (homogeneous consensus).
    Takes outputs of Executor, Skeptic, and Strategist, analyzes points of agreement/disagreement,
    and outputs one final, highly-verified response.
    
    Model Selection Strength: High contextual comprehension & authoritative multi-perspective arbitration.
    """
    def __init__(self, client: AsyncClient, bus: Optional[Any] = None, synthesis_model: Optional[str] = None):
        self.client = client
        self.bus = bus
        self.synthesis_model = (
            synthesis_model
            or os.getenv("SYNTHESIZER_MODEL")
            or os.getenv("TARGET_MODEL", "qwen2.5:3b")
        )

    async def _publish_to_bus(self, sender: str, receiver: str, content: str):
        if self.bus:
            if hasattr(self.bus, "publish"):
                msg = AgentMessage(sender=sender, receiver=receiver, content=content)
                await self.bus.publish(msg)
            elif hasattr(self.bus, "call_sync"):
                try:
                    self.bus.call_sync(receiver, "receive_message", {"sender": sender, "content": content})
                except Exception:
                    pass

    async def synthesize(
        self,
        messages: list,
        executor_res: Dict[str, Any],
        skeptic_res: Dict[str, Any],
        strategist_res: Dict[str, Any]
    ) -> str:
        logger.info(f"Synthesizer: Performing structured synthesis call [Model: {self.synthesis_model}]...")

        synthesis_prompt = [
            {
                "role": "system",
                "content": (
                    f"{SYSTEM_PROMPT}\n\n"
                    "ROLE: COUNCIL SYNTHESIZER\n"
                    "Specialization: High-Level Arbitration & Consensus Synthesis.\n"
                    "You are the final arbiter of a heterogeneous agent council. You have received perspectives from three expert roles:\n"
                    "1. EXECUTOR (Model: {executor_res.get('model')}): Proposed direct solution.\n"
                    "2. SKEPTIC (Model: {skeptic_res.get('model')}): Identified edge cases, risks, and potential flaws.\n"
                    "3. STRATEGIST (Model: {strategist_res.get('model')}): Outlined logical plan and structure.\n\n"
                    "Your task: Analyze points of agreement and disagreement. Address the risks identified by the Skeptic, "
                    "follow the structured methodology of the Strategist, refine the Executor's solution, and generate ONE final, "
                    "highly-verified, authoritative answer."
                )
            }
        ]

        user_context = [m for m in messages if m.get("role") != "system"]
        synthesis_prompt.extend(user_context)

        reports_text = (
            f"=== COUNCIL EXPERT REPORTS ===\n\n"
            f"--- 1. EXECUTOR OUTPUT (Model: {executor_res.get('model')}) ---\n"
            f"{executor_res.get('content', '')}\n\n"
            f"--- 2. SKEPTIC CRITIQUE (Model: {skeptic_res.get('model')}) ---\n"
            f"{skeptic_res.get('content', '')}\n\n"
            f"--- 3. STRATEGIST PLAN (Model: {strategist_res.get('model')}) ---\n"
            f"{strategist_res.get('content', '')}\n\n"
            f"=== END COUNCIL REPORTS ===\n\n"
            f"Now generate the final synthesized response."
        )

        synthesis_prompt.append({"role": "user", "content": reports_text})

        try:
            resp = await self.client.chat(model=self.synthesis_model, messages=synthesis_prompt)
            final_content = resp.get("message", {}).get("content", "").strip()
            await self._publish_to_bus("CouncilSynthesizer", "AgentBus_Broadcast", final_content)
            return final_content
        except Exception as e:
            logger.error(f"Synthesizer call failed: {e}")
            fallback = executor_res.get("content", f"<Synthesis failed: {e}>")
            await self._publish_to_bus("CouncilSynthesizer", "AgentBus_Broadcast", fallback)
            return fallback


class CouncilPipeline:
    """
    Complete V2 Council Pipeline orchestrating Triage, CouncilSwarm, and Synthesizer.
    Supports native AgentBus / A2ABus integration and strength-based heterogeneous model selection.
    """
    def __init__(
        self,
        client: AsyncClient,
        bus: Optional[Any] = None,
        triage_model: Optional[str] = None,
        executor_model: Optional[str] = None,
        skeptic_model: Optional[str] = None,
        strategist_model: Optional[str] = None,
        synthesis_model: Optional[str] = None
    ):
        self.client = client
        self.bus = bus
        self.triage_agent = TriageAgent(ollama_client=client, triage_model=triage_model)
        self.council_swarm = CouncilSwarm(
            client=client,
            bus=bus,
            executor_model=executor_model,
            skeptic_model=skeptic_model,
            strategist_model=strategist_model
        )
        self.synthesizer = Synthesizer(client=client, bus=bus, synthesis_model=synthesis_model)

    async def execute(
        self,
        messages: list,
        tools: Optional[list] = None
    ) -> Dict[str, Any]:
        user_texts = [m.get("content", "") for m in messages if m.get("role") == "user"]
        query_text = user_texts[-1] if user_texts else ""

        should_trigger, triage_reason = await self.triage_agent.should_trigger_council(query_text)

        if not should_trigger:
            logger.info(f"CouncilPipeline: Fast-path execution ({triage_reason}).")
            exec_res = await self.council_swarm._run_executor(messages, tools)
            return {
                "triaged_to_council": False,
                "triage_reason": triage_reason,
                "expert_outputs": {"executor": exec_res},
                "final_answer": exec_res.get("content", ""),
                "tool_calls": exec_res.get("tool_calls", [])
            }

        logger.info(f"CouncilPipeline: Council triggered ({triage_reason}). Executing 3-stage pipeline.")
        expert_outputs = await self.council_swarm.generate_parallel(messages, tools)

        final_answer = await self.synthesizer.synthesize(
            messages=messages,
            executor_res=expert_outputs["executor"],
            skeptic_res=expert_outputs["skeptic"],
            strategist_res=expert_outputs["strategist"]
        )

        tool_calls = expert_outputs["executor"].get("tool_calls", [])

        return {
            "triaged_to_council": True,
            "triage_reason": triage_reason,
            "expert_outputs": expert_outputs,
            "final_answer": final_answer,
            "tool_calls": tool_calls
        }
