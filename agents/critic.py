# agents/critic.py
from utils.helpers import OllamaLLM
from utils.prompts import CRITIC_SYSTEM, CRITIC_VERIFY
from config import config
from typing import List, Dict

class CriticAgent:
    """
    Fact-checks retrieved information
    Identifies contradictions and unsupported claims
    """
    
    def __init__(self):
        # Critic MUST use strongest available model
        self.llm = OllamaLLM(model=config.critic_model)
    
    def verify(self, question: str, 
               findings: str,
               sources: List[Dict]) -> Dict:
        """Verify a set of findings against sources"""
        print(f"\n[CRITIC] Verifying findings...")
        
        # Format sources concisely
        sources_text = "\n".join([
            f"[{i+1}] {s.get('metadata', {}).get('title', 'Unknown')} "
            f"({s.get('metadata', {}).get('source', '?')}): "
            f"{s.get('text', '')[:300]}"
            for i, s in enumerate(sources[:10])
        ])
        
        prompt = CRITIC_VERIFY.format(
            question=question,
            findings=findings[:1500],  # Keep within context
            sources=sources_text
        )
        
        result = self.llm.invoke_json(prompt, CRITIC_SYSTEM)
        
        if not result:
            result = {
                "verified_facts": [],
                "contradictions": [],
                "unsupported_claims": [],
                "confidence_score": 0.5,
                "recommendation": "proceed"
            }
        
        score = result.get("confidence_score", 0)
        rec = result.get("recommendation", "unknown")
        contradictions = result.get("contradictions", [])
        
        print(f"[CRITIC] Confidence: {score:.0%} | "
              f"Recommendation: {rec}")
        if contradictions:
            print(f"[CRITIC] Found {len(contradictions)} contradiction(s)")
        
        return result
    
    def generate_feedback(self, draft: str, 
                          verification: Dict) -> str:
        """Convert verification results into actionable feedback"""
        feedback_parts = []
        
        if verification.get("contradictions"):
            feedback_parts.append(
                "CONTRADICTIONS TO RESOLVE:\n" + 
                "\n".join(f"- {c}" 
                          for c in verification["contradictions"])
            )
        
        if verification.get("unsupported_claims"):
            feedback_parts.append(
                "UNSUPPORTED CLAIMS (remove or add sources):\n" +
                "\n".join(f"- {c}" 
                          for c in verification["unsupported_claims"])
            )
        
        if not feedback_parts:
            return "Report looks good. Minor improvements only."
        
        return "\n\n".join(feedback_parts)