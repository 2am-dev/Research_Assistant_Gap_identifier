# agents/planner.py
from utils.helpers import OllamaLLM
from utils.prompts import (PLANNER_SYSTEM, 
                           PLANNER_DECOMPOSE, 
                           PLANNER_GAPS)
from config import config
from typing import List, Dict

class PlannerAgent:
    """
    Decomposes questions and identifies research gaps
    Uses highest reasoning model
    """
    
    def __init__(self):
        self.llm = OllamaLLM(model=config.planner_model)
    
    def decompose(self, question: str) -> Dict:
        """Break main question into sub-questions"""
        print(f"\n[PLANNER] Decomposing: {question[:60]}...")
        
        prompt = PLANNER_DECOMPOSE.format(
            question=question,
            n=config.max_sub_questions
        )
        
        result = self.llm.invoke_json(prompt, PLANNER_SYSTEM)
        
        if not result:
            # Fallback if JSON fails
            result = {
                "sub_questions": [
                    {
                        "question": question,
                        "search_sources": ["web", "wiki"],
                        "priority": 1
                    }
                ],
                "research_angle": "Direct research approach"
            }
        
        sub_q = result.get("sub_questions", [])
        print(f"[PLANNER] Generated {len(sub_q)} sub-questions")
        for i, sq in enumerate(sub_q, 1):
            print(f"  {i}. {sq['question'][:70]}")
        
        return result
    
    def identify_gaps(self, question: str, 
                      searched: List[str],
                      snippets: List[Dict]) -> Dict:
        """After retrieval, find what's still missing"""
        print(f"\n[PLANNER] Identifying gaps...")
        
        # Summarize snippets to stay within context
        snippets_summary = "\n".join([
            f"- {s.get('metadata', {}).get('title', 'Unknown')}: "
            f"{s.get('text', '')[:200]}"
            for s in snippets[:8]
        ])
        
        prompt = PLANNER_GAPS.format(
            question=question,
            searched=", ".join(searched[:10]),
            snippets_summary=snippets_summary
        )
        
        result = self.llm.invoke_json(prompt, PLANNER_SYSTEM)
        
        sufficient = result.get("sufficient", True)
        gaps = result.get("gaps", [])
        follow_ups = result.get("follow_up_queries", [])
        
        print(f"[PLANNER] Sufficient info: {sufficient}")
        if gaps:
            print(f"[PLANNER] Gaps found: {gaps[:3]}")
        
        return result