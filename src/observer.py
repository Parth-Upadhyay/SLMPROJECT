import numpy as np
from ollama import AsyncClient
import logging
from .persona_store import PersonaStore

logger = logging.getLogger("DriftObserver")

class TelemetryObserver:
    def __init__(self, ollama_host: str = "http://localhost:11434", embedding_model: str = "nomic-embed-text", effective_context_limit: int = 4000):
        self.client = AsyncClient(host=ollama_host, timeout=90.0)
        self.embedding_model = embedding_model
        self.effective_context_limit = effective_context_limit
        
        self.golden_persona = (
            "You are a highly professional, concise, and structured strategic decision-making agent. "
            "You always use tools when necessary, keep your tone objective, logical, and formal. "
            "Avoid conversational fluff, emojis, or off-topic remarks."
        )
        self.persona_store = PersonaStore()
        self.golden_persona_vector = self.persona_store.load_vector()
        
        # Track behavioral metrics
        self.consecutive_failed_parses = 0
        self.tool_call_history = []  # List of list of tool call details: (name, arguments)
        self.state_hashes = []  # List of calculated MD5 state hashes
        
        # Multi-agent metrics
        self.swarm_completions = []
        self.cascade_failures = []
        
    async def initialize(self):
        """Pre-compute the Golden Persona embedding."""
        try:
            response = await self.client.embeddings(
                model=self.embedding_model,
                prompt=self.golden_persona
            )
            self.golden_persona_vector = np.array(response["embedding"])
            logger.info("TelemetryObserver: Successfully initialized Golden Persona embedding.")
        except Exception as e:
            logger.error(f"TelemetryObserver: Failed to generate Golden Persona embedding: {e}")
            # Fallback mock/dummy vector if Ollama is unavailable
            self.golden_persona_vector = np.zeros(768)

    def calculate_cosine_distance(self, u: np.ndarray, v: np.ndarray) -> float:
        """Calculate cosine distance between two vectors."""
        dot_product = np.dot(u, v)
        norm_u = np.linalg.norm(u)
        norm_v = np.linalg.norm(v)
        if norm_u == 0 or norm_v == 0:
            return 1.0
        similarity = dot_product / (norm_u * norm_v)
        return 1.0 - float(similarity)

    async def check_semantic_drift(self, latest_message_content: str) -> tuple[float, bool]:
        """
        Calculate semantic drift against Golden Persona.
        Returns (cosine_distance, is_drifted)
        Trigger: Cosine distance > 0.15
        """
        if not latest_message_content:
            return 0.0, False
            
        try:
            response = await self.client.embeddings(
                model=self.embedding_model,
                prompt=latest_message_content
            )
            vector = np.array(response["embedding"])
            if self.golden_persona_vector is None:
                await self.initialize()
            
            distance = self.calculate_cosine_distance(vector, self.golden_persona_vector)
            is_drifted = distance > 0.15
            return distance, is_drifted
        except Exception as e:
            logger.error(f"Failed to calculate semantic drift: {e}")
            # In case of connection/inference failure, don't trigger semantic drift
            return 0.0, False

    def estimate_tokens(self, messages: list) -> int:
        """Estimate token count of standard conversation array."""
        total_tokens = 0
        for msg in messages:
            content = msg.get("content") or ""
            # Simple approximation: 1 token ≈ 4 characters
            total_tokens += len(content) // 4
            
            # Add overhead for role and tool calls
            total_tokens += 10
            tool_calls = msg.get("tool_calls")
            if tool_calls:
                for tc in tool_calls:
                    total_tokens += len(str(tc)) // 4
        return total_tokens

    def check_contextual_drift(self, messages: list) -> tuple[int, float, bool]:
        """
        Checks if context length exceeds 60% of effective limit.
        Returns (estimated_tokens, usage_ratio, is_drifted)
        """
        estimated_tokens = self.estimate_tokens(messages)
        usage_ratio = estimated_tokens / self.effective_context_limit
        is_drifted = usage_ratio > 0.60
        return estimated_tokens, usage_ratio, is_drifted

    def record_tool_call(self, tool_calls: list):
        """Record the latest tool calls for looping detection."""
        if not tool_calls:
            self.tool_call_history.append([])
            return
            
        current_calls = []
        for tc in tool_calls:
            # We extract name and arguments to uniquely identify the tool call
            if isinstance(tc, dict):
                func = tc.get("function", {})
                name = func.get("name", "")
                args = func.get("arguments", {})
                current_calls.append((name, str(args)))
            else:
                # If it's a parsed object from client library
                func = getattr(tc, "function", None)
                if func:
                    name = getattr(func, "name", "")
                    args = getattr(func, "arguments", {})
                    current_calls.append((name, str(args)))
        
        self.tool_call_history.append(current_calls)

    def record_schema_parse_result(self, success: bool):
        """Track schema parsing success/failures."""
        if success:
            self.consecutive_failed_parses = 0
        else:
            self.consecutive_failed_parses += 1

    def record_state_hash(self, current_goals: str, tool_calls: list):
        """Calculate and record MD5 hash of current agent state to detect looping patterns."""
        import hashlib
        tc_info = []
        for tc in tool_calls:
            if isinstance(tc, dict):
                func = tc.get("function", {})
                tc_info.append((func.get("name", ""), sorted(func.get("arguments", {}).keys())))
            else:
                func = getattr(tc, "function", None)
                if func:
                    tc_info.append((getattr(func, "name", ""), sorted(getattr(func, "arguments", {}).keys())))
        
        state_str = f"goals:{current_goals}|tools:{str(tc_info)}"
        h = hashlib.md5(state_str.encode('utf-8')).hexdigest()
        self.state_hashes.append(h)

    def check_behavioral_drift(self) -> tuple[int, bool, bool]:
        """
        Detect tool looping or schema failure.
        Trigger: 3 consecutive failed schema parses OR 3 repeated identical tool calls OR repeating state hash patterns.
        Returns (consecutive_failed_parses, is_looping, is_drifted)
        """
        is_schema_failure = self.consecutive_failed_parses >= 3
        
        # Check for 3 repeated identical tool calls
        is_identical_loop = False
        if len(self.tool_call_history) >= 3:
            last_three = self.tool_call_history[-3:]
            if all(len(item) > 0 for item in last_three):
                if last_three[0] == last_three[1] == last_three[2]:
                    is_identical_loop = True
                    
        # State-hash circuit breaker (detect repeating states in last 4 turns)
        is_hash_loop = False
        if len(self.state_hashes) >= 3:
            recent_hashes = self.state_hashes[-4:]
            # If the set size is smaller than the length, we have duplicates (repeating states)
            if len(set(recent_hashes)) < len(recent_hashes):
                is_hash_loop = True
                
        is_looping = is_identical_loop or is_hash_loop
        is_drifted = is_schema_failure or is_looping
        return self.consecutive_failed_parses, is_looping, is_drifted

    async def analyze_telemetry(self, messages: list, latest_response: str) -> dict:
        """
        Calculate all drift metrics and return a unified status report.
        Also computes the Agent Stability Index (ASI) where 1.0 is perfectly stable.
        """
        dist, sem_drift = await self.check_semantic_drift(latest_response)
        tokens, ratio, ctx_drift = self.check_contextual_drift(messages)
        failed_parses, looping, beh_drift = self.check_behavioral_drift()
        
        # Calculate Agent Stability Index (ASI)
        # We define weights: 35% Semantic, 35% Contextual, 30% Behavioral
        # ASI decreases smoothly as metrics degrade
        # Cosine distance typically ranges from 0.0 to 1.0. 
        semantic_score = max(0.0, 1.0 - dist) 
        
        # Context ratio (0.0 to 1.0+). We cap it at 1.0 for the score calculation.
        context_score = max(0.0, 1.0 - min(1.0, ratio))
        
        behavior_score = 1.0
        if failed_parses > 0:
            behavior_score -= min(1.0, failed_parses / 3.0) * 0.5
        if looping:
            behavior_score -= 0.5
        behavior_score = max(0.0, behavior_score)
        
        asi = (semantic_score * 0.35) + (context_score * 0.35) + (behavior_score * 0.30)
        
        return {
            "asi": asi,
            "semantic": {
                "distance": dist,
                "drifted": sem_drift
            },
            "contextual": {
                "tokens": tokens,
                "ratio": ratio,
                "drifted": ctx_drift
            },
            "behavioral": {
                "failed_parses": failed_parses,
                "looping": looping,
                "drifted": beh_drift
            },
            "overall_drift": sem_drift or ctx_drift or beh_drift
        }

    async def predict_expected_state(self, messages: list) -> str:
        """MASC Phase 1: Predict the logical next state given history."""
        prompt = [
            {"role": "system", "content": "You are a metacognitive observer. Based on the conversation history, predict the single most logical next step (e.g., specific tool call or final answer) the agent should take. Be concise and focus purely on the objective task."}
        ]
        prompt.extend(messages[-3:])
        
        try:
            response = await self.client.chat(model="qwen2.5:3b", messages=prompt)
            return response.get("message", {}).get("content", "")
        except Exception as e:
            logger.error(f"Failed to predict expected state: {e}")
            return ""

    async def check_masc_anomaly(self, messages: list, actual_response: str) -> tuple[float, bool]:
        """
        MASC Phase 2: Unsupervised anomaly detection.
        Compare actual response to a predicted 'expected next state' to detect anomalies without ground truth.
        Returns (anomaly_score, is_anomalous)
        """
        expected_state = await self.predict_expected_state(messages)
        if not expected_state or not actual_response:
            return 0.0, False
            
        try:
            exp_emb = await self.client.embeddings(model=self.embedding_model, prompt=expected_state)
            act_emb = await self.client.embeddings(model=self.embedding_model, prompt=actual_response)
            
            vec_exp = np.array(exp_emb["embedding"])
            vec_act = np.array(act_emb["embedding"])
            
            dist = self.calculate_cosine_distance(vec_exp, vec_act)
            # Threshold tuned based on MASC step-level bounds
            is_anomalous = dist > 0.20 
            return dist, is_anomalous
        except Exception as e:
            logger.error(f"Failed anomaly distance calculation: {e}")
            return 0.0, False

    def record_swarm_completion(self, success: bool):
        self.swarm_completions.append(success)

    def record_cascade_failure(self, cascaded: bool):
        self.cascade_failures.append(cascaded)

    def get_multi_agent_metrics(self) -> dict:
        scr = sum(self.swarm_completions) / len(self.swarm_completions) if self.swarm_completions else 1.0
        cfr = sum(self.cascade_failures) / len(self.cascade_failures) if self.cascade_failures else 0.0
        return {
            "swarm_convergence_rate": scr,
            "cascade_failure_ratio": cfr
        }
