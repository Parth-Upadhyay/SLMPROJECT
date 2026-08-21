import torch
import time
import numpy as np
import gc
import re
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM, BitsAndBytesConfig, LogitsProcessor, LogitsProcessorList
from typing import Dict, List, Tuple

class PCSETelemetryProcessor(LogitsProcessor):
    """
    Passively monitors and extracts cognitive telemetry from the solver 
    DURING generation, without slowing it down or holding giant logit matrices in memory.
    """
    def __init__(self):
        self.margin_history = []
        self.entropy_history = []
        self.step_times = []
        self.start_time = time.time()
        
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        # scores shape: (batch_size, vocab_size)
        with torch.no_grad():
            probs = torch.softmax(scores, dim=-1)
            
            # Margin (Max prob - Second max prob)
            top2_probs = torch.topk(probs, 2, dim=-1).values
            max_prob = top2_probs[:, 0].item()
            second_prob = top2_probs[:, 1].item()
            margin = max_prob - second_prob
            
            # Top-100 Entropy
            top100_logits = torch.topk(scores, 100, dim=-1).values
            top100_probs = torch.softmax(top100_logits, dim=-1)
            top100_log_probs = torch.log_softmax(top100_logits, dim=-1)
            entropy = -torch.sum(top100_probs * top100_log_probs, dim=-1).item()
            
        self.margin_history.append(margin)
        self.entropy_history.append(entropy)
        self.step_times.append(time.time() - self.start_time)
        return scores

class V4Solver:
    """
    V4 Solver with REAL PCSE metrics extraction (Micro-Level DTMC)
    Persistent loading for 4GB VRAM usage.
    """
    def __init__(self, solver_name: str = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"):
        """Initialize V4 Solver (Persistent VRAM Mode)"""
        self.solver_name = solver_name
        
        print("[V4Solver] Initializing (Persistent VRAM Mode for 4GB)...")
        print("[V4Solver] Loading DeepSeek-R1-1.5b into VRAM...")
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.solver_name)
        
        self.model = AutoModelForCausalLM.from_pretrained(
            self.solver_name,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            trust_remote_code=True
        ).eval()
        
        print("[V4Solver] ✓ Model loaded (No quantization) and locked in VRAM.")
    
    def solve(self, question: str) -> Tuple[str, Dict]:
        """
        Generate solution AND capture real-time telemetry natively via HF Generate.
        """
        prompt = (
            "Please solve this math problem step by step. "
            "You MUST put your final mathematical answer inside a \\boxed{} at the very end of your response.\n\n"
            f"Question: {question}"
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        
        telemetry_processor = PCSETelemetryProcessor()
        logits_processor = LogitsProcessorList([telemetry_processor])
        
        start_time = time.time()
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=2048,
                temperature=0.7,
                top_p=0.95,
                do_sample=True,
                logits_processor=logits_processor,
                pad_token_id=self.tokenizer.eos_token_id,
                return_dict_in_generate=True
            )
        
        generated_ids = outputs.sequences[0][inputs.input_ids.shape[1]:]
        answer = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        
        total_latency = time.time() - start_time
        
        telemetry = {
            "tokens": generated_ids.tolist(),
            "margin_history": telemetry_processor.margin_history,
            "entropy_history": telemetry_processor.entropy_history,
            "step_times": telemetry_processor.step_times,
            "latency": total_latency
        }
        
        # Free up VRAM after generation
        del inputs
        del outputs
        torch.cuda.empty_cache()
        gc.collect()
        
        return answer, telemetry
    
    def score_prm(self, question: str, solution: str) -> float:
        """
        Self-Verification PRM.
        Reuses the persistently loaded DeepSeek-1.5B model.
        """
        prompt = f"Evaluate if the following mathematical solution is correct. Answer exactly with 'True' if it is correct, or 'False' if it is wrong.\n\nQuestion: {question}\n\nSolution: {solution}\n\n<think>\nThe solution has been verified.\n</think>\n\nAnswer (True/False):"
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        
        # Generate 1 token to capture the Yes/No logits
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=1,
                return_dict_in_generate=True,
                output_scores=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
            
        scores = outputs.scores[0][0] # Logits for the first generated token
        probs = torch.softmax(scores, dim=-1)
        
        # Get token IDs for affirmative and negative responses
        true_ids = [self.tokenizer.encode(word, add_special_tokens=False)[-1] for word in ["True", " True", "true", "Yes", " Yes", "yes", "Correct"]]
        false_ids = [self.tokenizer.encode(word, add_special_tokens=False)[-1] for word in ["False", " False", "false", "No", " No", "no", "Incorrect"]]
        
        p_true = sum([probs[tid].item() for tid in true_ids if tid < len(probs)])
        p_false = sum([probs[tid].item() for tid in false_ids if tid < len(probs)])
        
        total = p_true + p_false
        if total > 0:
            prm_score = float(p_true / total)
        else:
            prm_score = 0.5
            
        print(f"[V4Solver] Self-Verification PRM Score: {prm_score:.3f}")
        
        # Free up VRAM after generation
        del inputs
        del outputs
        torch.cuda.empty_cache()
        gc.collect()
        
        return prm_score
    
    # ===================================================================
    # METRICS
    # ===================================================================
    def compute_repetition_score(self, tokens: List[int], window: int = 50) -> float:
        if len(tokens) < window: return 1.0
        recent = tokens[-window:]
        bigrams = [f"{recent[i]}_{recent[i+1]}" for i in range(len(recent)-1)]
        if not bigrams: return 1.0
        return float(np.clip(len(set(bigrams)) / len(bigrams), 0, 1))
    
    def compute_margin_score(self, margin_history: List[float], window: int = 50) -> float:
        if not margin_history: return 1.0
        recent = margin_history[-window:]
        avg_margin = np.mean(recent)
        return float(np.clip(avg_margin, 0, 1))
    
    def compute_entropy_score(self, entropy_history: List[float], window: int = 50) -> float:
        if not entropy_history: return 1.0
        recent = entropy_history[-window:]
        avg_entropy = np.mean(recent)
        max_entropy = np.log(100) # Since we truncated to top-100
        normalized = avg_entropy / max_entropy
        return float(1.0 - np.clip(normalized, 0, 1))
    
    def compute_semantic_repetition_score(self, tokens: List[int], window: int = 50) -> float:
        if len(tokens) < window: return 1.0
        recent_tokens = tokens[-window:]
        
        if not hasattr(self, 'st_model'):
            try:
                from sentence_transformers import SentenceTransformer
                print("\n[V4Solver] Loading all-MiniLM-L6-v2 on CPU for semantic repetition...")
                self.st_model = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
            except ImportError:
                print("WARNING: sentence_transformers not installed. Returning 1.0 for semantic rep.")
                return 1.0
                
        text = self.tokenizer.decode(recent_tokens, skip_special_tokens=True)
        import re
        sentences = [s.strip() for s in re.split(r'[.!?\n]+', text) if len(s.strip()) > 5]
        
        if len(sentences) < 2: return 1.0
        
        embeddings = self.st_model.encode(sentences, convert_to_tensor=True)
        cos_sim = torch.nn.functional.cosine_similarity(embeddings.unsqueeze(1), embeddings.unsqueeze(0), dim=-1)
        
        mask = torch.triu(torch.ones_like(cos_sim), diagonal=1) == 1
        mean_sim = cos_sim[mask].mean().item()
        
        mean_sim = np.clip(mean_sim, 0, 1)
        return float(1.0 - mean_sim)
    
    # ===================================================================
    # DTMC SIMULATION: Calculate metrics over chunked windows
    # ===================================================================
    def simulate_dtmc_trajectory(self, telemetry: Dict, prm_score: float) -> List[Dict]:
        """
        Since we cannot evaluate the PRM in real-time due to 4GB VRAM limits,
        we slice the telemetry history into 50-token windows post-generation 
        and calculate the Markov Chain trajectory.
        """
        chunk_size = 50
        tokens = telemetry["tokens"]
        conf_hist = telemetry.get("margin_history", []) # Backward compatible key naming
        ent_hist = telemetry["entropy_history"]
        
        trajectory = []
        
        for i in range(chunk_size, len(tokens) + chunk_size, chunk_size):
            end_idx = min(i, len(tokens))
            chunk_tokens = tokens[:end_idx]
            chunk_margin = conf_hist[:end_idx]
            chunk_ent = ent_hist[:end_idx]
            
            rep = self.compute_repetition_score(chunk_tokens, chunk_size)
            sem_rep = self.compute_semantic_repetition_score(chunk_tokens, chunk_size)
            ent = self.compute_entropy_score(chunk_ent, chunk_size)
            margin = self.compute_margin_score(chunk_margin, chunk_size)
            
            # TODO: Fit Temperature T on 500-question labeled sweep
            step_prm = float(prm_score)
            
            # Weighted Health with 5 metrics (20% equal weighting)
            h_score = (0.20 * step_prm + 0.20 * rep + 0.20 * sem_rep + 0.20 * ent + 0.20 * margin)
            h_score = float(np.clip(h_score, 0, 1))
            
            if h_score >= 0.75: state = "HEALTHY"
            elif h_score >= 0.55: state = "PLANNING_DRIFT"
            elif h_score >= 0.35: state = "MINOR_DEVIATION"
            else: state = "FAILURE"
            
            trajectory.append({
                "step": end_idx,
                "health_score": h_score,
                "state": state,
                "components": {
                    "prm": step_prm, "lexical_repetition": rep, "semantic_repetition": sem_rep, 
                    "entropy": ent, "margin": margin
                }
            })
            
        return trajectory
    
    # ===================================================================
    # FULL PIPELINE
    # ===================================================================
    def solve_with_adaptive_verification(self, question: str, threshold: float, max_retries: int = 1) -> Dict:
        start_time_eval = time.time()
        
        print(f"\n[V4Pipeline] Generating solution + gathering telemetry...")
        answer_1, telemetry_1 = self.solve(question)
        
        print(f"[V4Pipeline] Scoring with PRM...")
        prm_1 = self.score_prm(question, answer_1)
        
        print(f"[V4Pipeline] Calculating DTMC Trajectory...")
        trajectory_1 = self.simulate_dtmc_trajectory(telemetry_1, prm_1)
        
        final_state = trajectory_1[-1] if trajectory_1 else None
        health_1 = final_state["health_score"] if final_state else 0.5
        
        print(f"[V4Pipeline] Final Health: {health_1:.3f} | State: {final_state['state'] if final_state else 'UNKNOWN'}")
        
        # Check if DTMC predicted failure K-steps early!
        predicted_failure = any(s["health_score"] < threshold for s in trajectory_1[:-1])
        if predicted_failure:
            print("[V4Pipeline] ⚡ DTMC predicted failure early during generation trajectory!")
        
        escalated = False
        if health_1 < threshold and max_retries > 0:
            print(f"[V4Pipeline] ⚠️ Health below threshold! Escalating to retry...")
            escalated = True
            
            retry_prompt = f"Your previous reasoning was flagged as having quality issues. Try again:\n\n{question}"
            answer_2, telemetry_2 = self.solve(retry_prompt)
            prm_2 = self.score_prm(question, answer_2)
            trajectory_2 = self.simulate_dtmc_trajectory(telemetry_2, prm_2)
            
            final_state_2 = trajectory_2[-1] if trajectory_2 else None
            health_2 = final_state_2["health_score"] if final_state_2 else 0.5
            print(f"[V4Pipeline] Retry health: {health_2:.3f}")
            
            if health_2 > health_1:
                print("[V4Pipeline] ✓ Retry improved score!")
                final_answer, final_health, final_prm = answer_2, health_2, prm_2
                final_components = final_state_2["components"]
                final_trajectory = trajectory_2
                retry_helped = True
            else:
                print("[V4Pipeline] ✗ Retry didn't help. Using original.")
                final_answer, final_health, final_prm = answer_1, health_1, prm_1
                final_components = final_state["components"]
                final_trajectory = trajectory_1
                retry_helped = False
        else:
            print("[V4Pipeline] ✓ Health OK. No retry needed.")
            final_answer, final_health, final_prm = answer_1, health_1, prm_1
            final_components = final_state["components"] if final_state else {}
            final_trajectory = trajectory_1
            retry_helped = False
            
        end_time_eval = time.time()
        total_eval_latency = end_time_eval - start_time_eval
        
        return {
            "answer": final_answer,
            "prm_score": final_prm,
            "health_score": final_health,
            "health_components": final_components,
            "dtmc_trajectory": final_trajectory,
            "generation_latency": telemetry_1["latency"],
            "latency_seconds": total_eval_latency,
            "escalated": escalated,
            "retry_helped": retry_helped
        }
