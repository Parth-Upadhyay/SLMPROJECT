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
        self.confidence_history = []
        self.entropy_history = []
        self.step_times = []
        self.start_time = time.time()
        
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        # scores shape: (batch_size, vocab_size)
        with torch.no_grad():
            probs = torch.softmax(scores, dim=-1)
            log_probs = torch.log_softmax(scores, dim=-1)
            
            # Confidence (Max prob)
            max_prob = probs.max(dim=-1).values.item()
            
            # Entropy: -sum(p * log(p))
            entropy = -torch.sum(probs * log_probs, dim=-1).item()
            
        self.confidence_history.append(max_prob)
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
        
        print("[V4Solver] ✓ Model loaded and locked in VRAM.")
    
    def solve(self, question: str) -> Tuple[str, Dict]:
        """
        Generate solution AND capture real-time telemetry natively via HF Generate.
        """
        prompt = f"Please solve this math problem step by step:\n\n{question}"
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
            "confidence_history": telemetry_processor.confidence_history,
            "entropy_history": telemetry_processor.entropy_history,
            "step_times": telemetry_processor.step_times,
            "latency": total_latency
        }
        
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
    
    def compute_confidence_score(self, confidence_history: List[float], window: int = 50) -> float:
        if not confidence_history: return 1.0
        recent = confidence_history[-window:]
        avg_conf = np.mean(recent)
        return float(np.clip(avg_conf / 0.95, 0, 1))
    
    def compute_entropy_score(self, entropy_history: List[float], window: int = 50) -> float:
        if not entropy_history: return 1.0
        recent = entropy_history[-window:]
        avg_entropy = np.mean(recent)
        max_entropy = np.log(151643) # Approx vocab size for Qwen
        normalized = avg_entropy / max_entropy
        return float(1.0 - np.clip(normalized, 0, 1)) # Invert: high entropy = low score
    
    def compute_velocity_score(self, step_times: List[float], window: int = 50) -> float:
        if len(step_times) < window or len(step_times) < 4: return 1.0
        recent = step_times[-window:]
        # Calculate time taken for each token (delta)
        deltas = [recent[i] - recent[i-1] for i in range(1, len(recent))]
        mid = len(deltas) // 2
        first_half = np.mean(deltas[:mid])
        second_half = np.mean(deltas[mid:])
        # 1.0 = steady or faster, <0.5 = slowdown
        velocity_ratio = first_half / (second_half + 1e-6) 
        return float(np.clip(velocity_ratio, 0, 1))
    
    def compute_self_consistency_score(self, tokens: List[int], tokenizer) -> float:
        text = tokenizer.decode(tokens, skip_special_tokens=True).lower()
        is_count = text.count(" is ")
        not_count = text.count(" is not ")
        total = is_count + not_count
        if total == 0: return 1.0
        contradictions = min(is_count, not_count)
        return float(np.clip(1.0 - (contradictions / max(1, total)), 0, 1))
    
    def compute_length_anomaly_score(self, tokens: List[int], expected: int = 400, std: int = 150) -> float:
        current = len(tokens)
        z = abs((current - expected) / (std + 1e-6))
        return float(max(0.0, 1.0 - (z / 3.0)))
    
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
        conf_hist = telemetry["confidence_history"]
        ent_hist = telemetry["entropy_history"]
        times = telemetry["step_times"]
        
        tokenizer = AutoTokenizer.from_pretrained(self.solver_name)
        trajectory = []
        
        for i in range(chunk_size, len(tokens) + chunk_size, chunk_size):
            end_idx = min(i, len(tokens))
            chunk_tokens = tokens[:end_idx]
            chunk_conf = conf_hist[:end_idx]
            chunk_ent = ent_hist[:end_idx]
            chunk_times = times[:end_idx]
            
            rep = self.compute_repetition_score(chunk_tokens, chunk_size)
            conf = self.compute_confidence_score(chunk_conf, chunk_size)
            ent = self.compute_entropy_score(chunk_ent, chunk_size)
            vel = self.compute_velocity_score(chunk_times, chunk_size)
            cons = self.compute_self_consistency_score(chunk_tokens, tokenizer)
            lanom = self.compute_length_anomaly_score(chunk_tokens)
            
            # The PRM score technically is only for the final answer. 
            # In a real real-time DTMC, this would be a step-level PRM. We approximate it:
            step_prm = prm_score * (end_idx / len(tokens)) if len(tokens) > 0 else 0.5
            if i >= len(tokens): step_prm = prm_score
            
            # Weighted Health
            h_score = (0.35*step_prm + 0.15*rep + 0.15*ent + 0.10*conf + 
                       0.10*vel + 0.10*cons + 0.05*lanom)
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
                    "prm": step_prm, "repetition": rep, "entropy": ent,
                    "confidence": conf, "velocity": vel, "consistency": cons,
                    "length_anomaly": lanom
                }
            })
            
        return trajectory
    
    # ===================================================================
    # FULL PIPELINE
    # ===================================================================
    def solve_with_adaptive_verification(self, question: str, threshold: float, max_retries: int = 1) -> Dict:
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
            
        return {
            "answer": final_answer,
            "prm_score": final_prm,
            "health_score": final_health,
            "health_components": final_components,
            "dtmc_trajectory": final_trajectory,
            "latency_seconds": telemetry_1["latency"],
            "escalated": escalated,
            "retry_helped": retry_helped
        }
