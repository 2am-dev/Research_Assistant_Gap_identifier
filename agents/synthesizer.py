# agents/synthesizer.py
from utils.helpers import OllamaLLM
from utils.prompts import (SYNTHESIZER_SYSTEM, 
                           SYNTHESIZER_DRAFT,
                           SYNTHESIZER_REFINE)
from config import config
from typing import List, Dict
import os
from datetime import datetime

class SynthesizerAgent:
    """
    Writes the final research report
    Iteratively refines based on critic feedback
    """
    
    def __init__(self):
        self.llm = OllamaLLM(
            model=config.synthesizer_model
        )
    
    def create_findings_summary(self, 
                                sources: List[Dict],
                                question: str) -> str:
        """Create condensed findings from vector store results"""
        findings = []
        seen_urls = set()
        
        for s in sources:
            url = s.get("metadata", {}).get("url", "")
            if url in seen_urls:
                continue
            seen_urls.add(url)
            
            findings.append(
                f"• [{s['metadata'].get('title', 'Source')}]"
                f"({url}): {s.get('text', '')[:400]}"
            )
        
        return "\n\n".join(findings[:12])  # Top 12 sources
    
    def draft(self, question: str, 
              verified_findings: str,
              sources: List[Dict]) -> str:
        """Write initial draft"""
        print(f"\n[SYNTHESIZER] Writing draft...")
        
        sources_text = "\n".join([
            f"- [{s['metadata'].get('title', 'Source')}]"
            f"({s['metadata'].get('url', '#')})"
            for s in sources[:15]
        ])
        
        prompt = SYNTHESIZER_DRAFT.format(
            question=question,
            verified_findings=verified_findings[:2000],
            sources=sources_text
        )
        
        draft = self.llm.invoke(
            prompt, 
            SYNTHESIZER_SYSTEM,
            temperature=0.3  # Some creativity for writing
        )
        
        print(f"[SYNTHESIZER] Draft: {len(draft)} characters")
        return draft
    
    def refine(self, draft: str, feedback: str) -> str:
        """Improve draft based on critic feedback"""
        print(f"\n[SYNTHESIZER] Refining based on feedback...")
        
        prompt = SYNTHESIZER_REFINE.format(
            draft=draft,
            feedback=feedback
        )
        
        refined = self.llm.invoke(
            prompt,
            SYNTHESIZER_SYSTEM,
            temperature=0.2
        )
        
        print(f"[SYNTHESIZER] Refined: {len(refined)} characters")
        return refined
    
    def save_report(self, report: str, question: str) -> str:
        """Save report to outputs directory"""
        os.makedirs(config.output_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        # Clean question for filename
        clean_q = "".join(
            c if c.isalnum() or c in " -_" else "" 
            for c in question[:40]
        ).strip().replace(" ", "_")
        
        filename = f"{config.output_dir}/{timestamp}_{clean_q}.md"
        
        with open(filename, "w", encoding="utf-8") as f:
            f.write(f"# Research Report\n")
            f.write(f"**Query:** {question}\n")
            f.write(f"**Generated:** {datetime.now().isoformat()}\n\n")
            f.write("---\n\n")
            f.write(report)
        
        print(f"\n[SYNTHESIZER] Saved: {filename}")
        return filename