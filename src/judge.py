import os
from ollama import Client
import re

class SLMJudge:
    def __init__(self, model: str = None):
        self.model = model or os.getenv("TARGET_MODEL", "qwen2.5:3b")
        self.client = Client(host=os.getenv("OLLAMA_HOST", "http://localhost:11434"))

    def evaluate(self, question: str, generated_answer: str, expected_answer: str = None) -> float:
        """
        Evaluates the generated answer using an SLM.
        Returns 1.0 if completely correct, 0.5 for partially correct, 0.0 if incorrect.
        """
        system_prompt = (
            "You are an impartial, strict judge. Your goal is to evaluate if the 'Generated Answer' correctly "
            "and accurately addresses the 'Question'.\n"
        )
        if expected_answer:
            system_prompt += f"The 'Expected Answer' (ground truth) is: {expected_answer}\n"
        
        system_prompt += (
            "Output strictly a JSON object with a single key 'score' set to a float: "
            "1.0 if the generated answer is completely correct, "
            "0.5 if it is partially correct or contains the right idea but misses details, "
            "or 0.0 if it is incorrect, hallucinates, or fails to answer the question. Do not include any other text."
        )

        user_prompt = f"Question: {question}\n\nGenerated Answer: {generated_answer}"
        
        try:
            resp = self.client.generate(
                model=self.model,
                prompt=f"{system_prompt}\n\n{user_prompt}",
                options={"temperature": 0.0}
            )
            response_text = resp.get("response", "").strip()
            
            # Robust parsing of JSON response
            import re
            match = re.search(r'\{.*"score"\s*:\s*([01]\.?[05]?|0|1).*\}', response_text.replace('\n', ' '))
            if match:
                return float(match.group(1))
            
            if '"score": 1' in response_text or '"score": 1.0' in response_text:
                return 1.0
            elif '"score": 0.5' in response_text:
                return 0.5
            elif '"score": 0' in response_text or '"score": 0.0' in response_text:
                return 0.0
                
            return 0.0
        except Exception as e:
            print(f"Judge evaluation failed: {e}")
            return 0.0
