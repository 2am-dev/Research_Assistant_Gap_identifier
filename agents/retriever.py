# agents/retriever.py
from tools.search import SearchTools
from tools.scraper import WebScraper
from tools.vector_store import VectorStore
from utils.helpers import OllamaLLM
from config import config
from typing import List, Dict
import time

class RetrieverAgent:
    """
    Fetches information from multiple sources
    Stores everything in vector DB
    """
    
    def __init__(self, vector_store: VectorStore):
        self.search = SearchTools(config.max_search_results)
        self.scraper = WebScraper()
        self.vector_store = vector_store
        self.searched_queries = []  # Track what we've searched
        self.all_sources = []       # All source metadata
    
    def retrieve(self, query: str, 
                 sources: List[str] = ["web", "wiki"]) -> List[Dict]:
        """Search, scrape, and store results"""
        print(f"\n[RETRIEVER] Searching: {query[:60]}...")
        
        self.searched_queries.append(query)
        
        # 1. Search for URLs and snippets
        raw_results = self.search.multi_search(query, sources)
        print(f"[RETRIEVER] Found {len(raw_results)} raw results")
        
        # 2. Enrich web results with full page text
        enriched = []
        for result in raw_results:
            if result["source"] == "web" and result.get("url"):
                full_text = self.scraper.scrape_url(result["url"])
                if full_text:
                    result["snippet"] = full_text  # Replace snippet
            enriched.append(result)
            self.all_sources.append(result)
            time.sleep(0.3)  # Be nice to servers
        
        # 3. Store in vector DB
        self.vector_store.add_documents(enriched)
        print(f"[RETRIEVER] Stored {len(enriched)} docs in vector store")
        
        return enriched
    
    def retrieve_batch(self, 
                       sub_questions: List[Dict]) -> List[Dict]:
        """Process all sub-questions"""
        all_results = []
        
        for sq in sub_questions:
            question = sq["question"]
            sources = sq.get("search_sources", ["web", "wiki"])
            
            results = self.retrieve(question, sources)
            all_results.extend(results)
            
            time.sleep(1)  # Rate limit between searches
        
        return all_results
    
    def semantic_search(self, query: str, 
                        n_results: int = 8) -> List[Dict]:
        """Query the vector store for relevant chunks"""
        return self.vector_store.query(query, n_results)