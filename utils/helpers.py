# utils/helpers.py
import requests
import json
from typing import Optional
from config import config

class OllamaLLM:
    """
    Thin wrapper around Ollama's REST API
    Handles streaming and error recovery
    """
    
    def __init__(self, model: str):
        self.model = model
        self.base_url = config.ollama_base_url
    
    def invoke(self, prompt: str, 
               system: Optional[str] = None,
               temperature: float = 0.1) -> str:
        """
        Low temperature for factual tasks (critic, planner)
        Higher for synthesis/writing
        """
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_ctx": 4096,      # Context window
                "num_predict": 1024,  # Max output tokens
            }
        }
        
        if system:
            payload["system"] = system
        
        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=120  # Local inference can be slow
            )
            response.raise_for_status()
            return response.json()["response"].strip()
            
        except requests.Timeout:
            return "[ERROR: Model timed out - try a smaller model]"
        except Exception as e:
            return f"[ERROR: {e}]"
    
    def invoke_json(self, prompt: str, 
                    system: Optional[str] = None) -> dict:
        """Force JSON output - add format instruction"""
        json_system = (system or "") + (
            "\nYou MUST respond with valid JSON only. "
            "No markdown, no explanation, just JSON."
        )
        
        # Try up to 3 times for valid JSON
        for attempt in range(3):
            raw = self.invoke(prompt, json_system, temperature=0.0)
            
            # Clean common LLM JSON mistakes
            raw = raw.strip()
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            raw = raw.strip()
            
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                if attempt == 2:
                    print(f"[JSON Parse Failed after 3 tries]\n{raw}")
                    return {}
                continue
        return {}