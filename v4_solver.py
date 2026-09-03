import sys
import io
import torch
import time
import numpy as np
import gc
import re
from typing import Dict, List, Tuple, TypedDict

# Monkey-patch math_verify timeout on Windows to avoid multiprocessing crashes
import os
if os.name == 'nt':
    try:
        import math_verify.utils
        math_verify.utils.timeout = lambda t=None: lambda f: f
    except ImportError:
        pass

# Fix Windows unicode printing errors
try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except Exception:
    pass

# Compatibility patch for Phi-4-mini remote code on latest transformers
import transformers.utils
if not hasattr(transformers.utils, "LossKwargs"):
    transformers.utils.LossKwargs = TypedDict("LossKwargs", {}, total=False)

from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM, BitsAndBytesConfig, LogitsProcessor, LogitsProcessorList, StoppingCriteria, StoppingCriteriaList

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

class DTMCEarlyStop(StoppingCriteria):
    def __init__(self, telemetry_processor, chunk_size=50, floor=0.25, patience=2):
        self.tp = telemetry_processor
        self.chunk_size = chunk_size
        self.floor = floor
        self.patience = patience
        self.bad_streak = 0
        self.last_checked = 0

    def __call__(self, input_ids, scores, **kwargs):
        n = input_ids.shape[-1]
        if n - self.last_checked < self.chunk_size:
            return False
        self.last_checked = n
        
        if len(self.tp.margin_history) < self.chunk_size:
            return False
            
        recent_margin = np.mean(self.tp.margin_history[-self.chunk_size:])
        recent_entropy = np.mean(self.tp.entropy_history[-self.chunk_size:])
        proxy = 0.5 * np.clip(recent_margin, 0, 1) + 0.5 * (1 - np.clip(recent_entropy / np.log(100), 0, 1))
        
        if proxy < self.floor:
            self.bad_streak += 1
        else:
            self.bad_streak = 0
            
        return self.bad_streak >= self.patience

# ===================================================================
# FEW-SHOT PROMPT: 3 diverse synthetic examples (NOT from MATH-500)
# covering algebra, geometry, and combinatorics to give the model
# high-quality reasoning templates and reliable \boxed{} placement.
# ===================================================================
FEW_SHOT_PROMPT = (
    "Please solve this math problem step by step. "
    "You MUST put your final mathematical answer inside a \\boxed{} at the very end.\n\n"
    "Here are some examples of how to solve and format your answer:\n\n"
    "---\n"
    "Question: Solve for x: 3x + 7 = 22\n\n"
    "Solution: We need to isolate x.\n"
    "Step 1: Subtract 7 from both sides: 3x = 22 - 7 = 15\n"
    "Step 2: Divide both sides by 3: x = 15/3 = 5\n\n"
    "The answer is \\boxed{5}\n\n"
    "---\n"
    "Question: A right triangle has legs of length 5 and 12. What is the length of the hypotenuse?\n\n"
    "Solution: By the Pythagorean theorem, c^2 = a^2 + b^2.\n"
    "Step 1: c^2 = 5^2 + 12^2 = 25 + 144 = 169\n"
    "Step 2: c = sqrt(169) = 13\n\n"
    "The answer is \\boxed{13}\n\n"
    "---\n"
    "Question: How many ways can you choose 3 items from a set of 7 distinct items?\n\n"
    "Solution: This is a combination problem: C(n, k) = n! / (k!(n-k)!)\n"
    "Step 1: C(7, 3) = 7! / (3! * 4!)\n"
    "Step 2: = (7 * 6 * 5) / (3 * 2 * 1) = 210 / 6 = 35\n\n"
    "The answer is \\boxed{35}\n\n"
    "---\n\n"
    "Now solve the following problem:\n\n"
)

class V4Solver:
    """
    V4 Solver supporting both Ollama backend (fastest, pre-downloaded) and HuggingFace PyTorch backend.
    """
    def __init__(self, solver_name: str = "phi4-mini:latest"):
        """Initialize V4 Solver"""
        self.solver_name = solver_name
        self.is_ollama = not (solver_name.startswith("microsoft/") or solver_name.startswith("deepseek-ai/"))
        
        if self.is_ollama:
            self.ollama_model = solver_name.replace("ollama:", "")
            if not self.ollama_model.endswith(":latest") and ":" not in self.ollama_model:
                self.ollama_model += ":latest"
            print(f"[V4Solver] Initializing with Ollama backend (Model: {self.ollama_model})...")
            self._sentence_embed_cache = []
            print(f"[V4Solver] [OK] Ollama solver initialized and connected.")
        else:
            print(f"[V4Solver] Initializing {solver_name} (Persistent VRAM Mode for 4GB)...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.solver_name, trust_remote_code=True)
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
                
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
            )
            
            self.model = AutoModelForCausalLM.from_pretrained(
                self.solver_name,
                device_map="auto",
                quantization_config=bnb_config,
                torch_dtype=torch.bfloat16,
                trust_remote_code=True
            ).eval()
            
            self._sentence_embed_cache = []
            print(f"[V4Solver] [OK] Model {solver_name} loaded in 4-bit and locked in VRAM.")
    
    def solve(self, question: str) -> Tuple[str, Dict]:
        """
        Generate solution AND capture real-time telemetry natively via HF Generate.
        """
        prompt = FEW_SHOT_PROMPT + f"Question: {question}"
        if self.is_ollama:
            start_time = time.time()
            answer = self._ollama_generate(prompt, temperature=0.7, max_tokens=2048)
            total_latency = time.time() - start_time
            telemetry = {
                "tokens": [],
                "margin_history": [],
                "entropy_history": [],
                "step_times": [],
                "latency": total_latency
            }
            return answer, telemetry

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        
        telemetry_processor = PCSETelemetryProcessor()
        logits_processor = LogitsProcessorList([telemetry_processor])
        
        early_stop = DTMCEarlyStop(telemetry_processor, chunk_size=50, floor=0.25, patience=2)
        stopping_criteria = StoppingCriteriaList([early_stop])
        
        start_time = time.time()
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=2048,
                temperature=0.7,
                top_p=0.95,
                do_sample=True,
                logits_processor=logits_processor,
                stopping_criteria=stopping_criteria,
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
        Reuses the persistently loaded model.
        """
        prompt = f"Evaluate if the following mathematical solution is correct. Answer exactly with 'True' if it is correct, or 'False' if it is wrong.\n\nQuestion: {question}\n\nSolution: {solution}\n\n<think>\nThe solution has been verified.\n</think>\n\nAnswer (True/False):"
        
        if self.is_ollama:
            resp = self._ollama_generate(prompt, temperature=0.1, max_tokens=10)
            if "True" in resp or "true" in resp or "Yes" in resp or "yes" in resp:
                return 1.0
            elif "False" in resp or "false" in resp or "No" in resp or "no" in resp:
                return 0.0
            return 0.5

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
                device = 'cuda' if torch.cuda.is_available() else 'cpu'
                print(f"\n[V4Solver] Loading all-MiniLM-L6-v2 on {device} for semantic repetition...")
                self.st_model = SentenceTransformer('all-MiniLM-L6-v2', device=device)
            except ImportError:
                print("WARNING: sentence_transformers not installed. Returning 1.0 for semantic rep.")
                return 1.0
                
        text = self.tokenizer.decode(recent_tokens, skip_special_tokens=True)
        import re
        sentences = [s.strip() for s in re.split(r'[.!?\n]+', text) if len(s.strip()) > 5]
        
        if not sentences: return 1.0
        
        new_embeddings = self.st_model.encode(sentences, convert_to_tensor=True)
        if not self._sentence_embed_cache:
            self._sentence_embed_cache.append(new_embeddings)
            return 1.0
            
        all_prev = torch.cat(self._sentence_embed_cache, dim=0)
        sims = torch.nn.functional.cosine_similarity(
            new_embeddings.unsqueeze(1), all_prev.unsqueeze(0), dim=-1
        )
        self._sentence_embed_cache.append(new_embeddings)
        max_sim_per_new = sims.max(dim=1).values.mean().item()
        
        return float(1.0 - np.clip(max_sim_per_new, 0, 1))
    
    # ===================================================================
    # DTMC SIMULATION: Calculate metrics over chunked windows
    # ===================================================================
    def simulate_dtmc_trajectory(self, telemetry: Dict, prm_score: float) -> List[Dict]:
        """
        Since we cannot evaluate the PRM in real-time due to 4GB VRAM limits,
        we slice the telemetry history into 50-token windows post-generation 
        and calculate the Markov Chain trajectory.
        """
        self._sentence_embed_cache = []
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

    def _ollama_generate(self, prompt: str, temperature: float = 0.8, max_tokens: int = 2048, retries: int = 3) -> str:
        import urllib.request
        import json
        payload = {
            "model": self.ollama_model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "top_p": 0.95,
                "num_predict": max_tokens,
                "stop": ["\n\n---", "\n\nQuestion:"]
            }
        }
        
        for attempt in range(retries):
            try:
                req = urllib.request.Request(
                    "http://localhost:11434/api/generate",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"}
                )
                with urllib.request.urlopen(req, timeout=180) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    return data.get("response", "")
            except Exception as e:
                print(f"[V4Solver] Ollama request attempt {attempt + 1}/{retries} failed: {e}")
                if attempt < retries - 1:
                    time.sleep(2 * (attempt + 1))
                else:
                    print(f"[V4Solver] All Ollama retries exhausted for prompt.")
                    return ""

    def solve_self_consistent(self, question: str, k_max: int = 3, prm_mode: str = "off") -> Dict:
        prompt = FEW_SHOT_PROMPT + f"Question: {question}"
        start = time.time()
        
        def extract_boxed_answer(text: str) -> str:
            idx = text.rfind('\\boxed{')
            if idx == -1:
                return text.strip().split('\n')[-1].strip()
            depth = 0
            start = idx + len('\\boxed{')
            for i in range(start, len(text)):
                if text[i] == '{':
                    depth += 1
                elif text[i] == '}':
                    if depth == 0:
                        return text[start:i]
                    depth -= 1
            return text[start:]

        from math_verify import parse, verify
        from v4_evaluate import normalize_latex
        
        def are_equivalent(a: str, b: str) -> bool:
            # Normalize both sides first
            a_norm = normalize_latex(a)
            b_norm = normalize_latex(b)
            
            # Try math_verify on normalized strings
            try:
                pa = parse(a_norm, parsing_timeout=0)
                pb = parse(b_norm, parsing_timeout=0)
                if verify(pa, pb, timeout_seconds=0):
                    return True
            except Exception:
                pass
            
            # Try math_verify on original strings
            try:
                pa = parse(a, parsing_timeout=0)
                pb = parse(b, parsing_timeout=0)
                if verify(pa, pb, timeout_seconds=0):
                    return True
            except Exception:
                pass
            
            def clean(s: str) -> str:
                s = s.lower()
                for tok in ['\\left', '\\right', '\\!', '\\,', '\\ ', '\\text{', '\\dfrac{',
                            '\\tfrac{', '\\cfrac{', '\\frac{', ' ', ',', '$']:
                    s = s.replace(tok, '' if not tok.endswith('{') else '(')
                s = s.replace('}', ')')
                return s.strip()
            if clean(a) == clean(b) and bool(clean(a)):
                return True
            if clean(a_norm) == clean(b_norm) and bool(clean(a_norm)):
                return True
            return False

        answers = []
        k_used = 2
        
        # Single-pass BASELINE (k_max == 1)
        if k_max == 1:
            if self.is_ollama:
                print(f"\n       [Baseline k=1] Generating 1 path...", end="", flush=True)
                resp_text = self._ollama_generate(prompt, temperature=0.0, max_tokens=2048)
                print(" ✓ Done", flush=True)
                answers = [resp_text]
            else:
                inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
                with torch.no_grad():
                    outputs = self.model.generate(
                        **inputs,
                        max_new_tokens=2048,
                        temperature=0.0,
                        do_sample=False,
                        pad_token_id=self.tokenizer.eos_token_id,
                    )
                gen = outputs[0][inputs.input_ids.shape[1]:]
                answers = [self.tokenizer.decode(gen, skip_special_tokens=True)]
                del inputs, outputs
                torch.cuda.empty_cache()
                gc.collect()

            boxed = [extract_boxed_answer(a) for a in answers]
            latency = time.time() - start
            return {
                "majority_answer": answers[0],
                "boxed_answers": boxed,
                "agreement_rate": 1.0,
                "k_max": 1,
                "samples_used": 1,
                "confidence_tier": "BASELINE",
                "tie_break_applied": False,
                "force_continue_applied": False,
                "prm_mode": "off",
                "prm_calls_made": 0,
                "latency_seconds": latency
            }

        # Step 1: always generate exactly 2 samples first for k_max >= 2
        if self.is_ollama:
            for idx in range(2):
                print(f"\n       [Self-Consistency] Generating path {idx+1}/{k_max}...", end="", flush=True)
                resp_text = self._ollama_generate(prompt, temperature=0.8, max_tokens=2048)
                print(" ✓ Done", end="", flush=True)
                answers.append(resp_text)
        else:
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=2048,
                    temperature=0.8,
                    top_p=0.95,
                    do_sample=True,
                    num_return_sequences=2,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            for seq in outputs:
                gen = seq[inputs.input_ids.shape[1]:]
                answers.append(self.tokenizer.decode(gen, skip_special_tokens=True))
            del outputs
            torch.cuda.empty_cache()
            
        boxed = [extract_boxed_answer(a) for a in answers]
        
        if k_max > 2 and are_equivalent(boxed[0], boxed[1]):
            print(f"\n       [Self-Consistency] Early exit: first 2 agreed.")
            k_used = 2
            agreement_rate = 1.0
            majority_answer_text = answers[0]
            tie_break_applied = False
            prm_calls_made = 0
            
            if k_max == 3:
                confidence_tier = "HIGH"
            else:
                confidence_tier = "HIGH"
                
            if self.is_ollama:
                print() # newline after paths
            elif not self.is_ollama:
                del inputs
                gc.collect()
                
            clusters = [[boxed[0], boxed[1]]]
        else:
            # Escalate: generate remaining (k_max - 2) samples
            remaining = k_max - 2
            if remaining > 0:
                if self.is_ollama:
                    for idx in range(remaining):
                        curr_idx = idx + 3
                        print(f"\n       [Self-Consistency] Generating path {curr_idx}/{k_max}...", end="", flush=True)
                        resp_text = self._ollama_generate(prompt, temperature=0.8, max_tokens=2048)
                        print(" ✓ Done", end="", flush=True)
                        answers.append(resp_text)
                    print()
                else:
                    with torch.no_grad():
                        outputs = self.model.generate(
                            **inputs,
                            max_new_tokens=2048,
                            temperature=0.8,
                            top_p=0.95,
                            do_sample=True,
                            num_return_sequences=remaining,
                            pad_token_id=self.tokenizer.eos_token_id,
                        )
                    for seq in outputs:
                        gen = seq[inputs.input_ids.shape[1]:]
                        answers.append(self.tokenizer.decode(gen, skip_special_tokens=True))
                    del inputs
                    del outputs
                    torch.cuda.empty_cache()
                    gc.collect()
            
            k_used = k_max
            boxed = [extract_boxed_answer(a) for a in answers]
            
            clusters = []
            for b in boxed:
                placed = False
                for cluster in clusters:
                    if are_equivalent(b, cluster[0]):
                        cluster.append(b)
                        placed = True
                        break
                if not placed:
                    clusters.append([b])
                    
            best_cluster = max(clusters, key=len)
            agreement_rate = len(best_cluster) / k_max
            
            if k_max == 3:
                if agreement_rate == 1.0: confidence_tier = "HIGH"
                elif agreement_rate > 0.5: confidence_tier = "MEDIUM"
                else: confidence_tier = "LOW"
            else:
                if agreement_rate >= 0.8: confidence_tier = "HIGH"
                elif agreement_rate > 0.5: confidence_tier = "MEDIUM"
                else: confidence_tier = "LOW"
                
            prm_calls_made = 0
            if len(best_cluster) == 1 and len(clusters) > 1:
                tie_break_applied = True
                
                if prm_mode in ["full", "capped"]:
                    clusters_to_score = clusters
                    if prm_mode == "capped":
                        clusters_to_score = sorted(clusters, key=len, reverse=True)[:2]
                        
                    best_score = -1.0
                    best_answer_text = answers[boxed.index(clusters_to_score[0][0])]
                    for cluster in clusters_to_score:
                        idx = boxed.index(cluster[0])
                        ans_text = answers[idx]
                        score = self.score_prm(question, ans_text)
                        prm_calls_made += 1
                        if score > best_score:
                            best_score = score
                            best_answer_text = ans_text
                    majority_answer_text = best_answer_text
                else:
                    majority_answer_text = answers[boxed.index(best_cluster[0])]
            else:
                tie_break_applied = False
                majority_answer_text = answers[boxed.index(best_cluster[0])]

        force_continue_applied = False
        if confidence_tier == "LOW" or "\\boxed{" not in majority_answer_text:
            majority_answer_text = self.force_continue(question, majority_answer_text)
            force_continue_applied = True

        latency = time.time() - start

        return {
            "answers": answers,
            "boxed_answers": boxed,
            "majority_answer": majority_answer_text,
            "agreement_rate": agreement_rate,
            "k_max": k_max,
            "samples_used": k_used,
            "confidence_tier": confidence_tier,
            "tie_break_applied": tie_break_applied,
            "force_continue_applied": force_continue_applied,
            "prm_mode": prm_mode,
            "prm_calls_made": prm_calls_made,
            "latency_seconds": latency,
        }

    def force_continue(self, question: str, partial_answer: str) -> str:
        prompt = FEW_SHOT_PROMPT + f"Question: {question}"
        full_text = prompt + partial_answer + "\nWait, let me double check this."
        
        if self.is_ollama:
            continued = self._ollama_generate(full_text, temperature=0.7, max_tokens=512)
            return partial_answer + "\nWait, let me double check this." + continued
        else:
            inputs = self.tokenizer(full_text, return_tensors="pt").to(self.model.device)
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=512,
                    temperature=0.7,
                    top_p=0.95,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            gen = outputs[0][inputs.input_ids.shape[1]:]
            continued = self.tokenizer.decode(gen, skip_special_tokens=True)
            del inputs
            del outputs
            torch.cuda.empty_cache()
            gc.collect()
            return partial_answer + "\nWait, let me double check this." + continued
