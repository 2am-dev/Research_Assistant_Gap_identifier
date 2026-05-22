# tools/search.py
try:
    from ddgs import DDGS
except ImportError:
    from duckduckgo_search import DDGS

import arxiv
import wikipedia
from typing import List, Dict
import time

class SearchTools:
    
    def __init__(self, max_results: int = 5):
        self.max_results = max_results
    
    def web_search(self, query: str) -> List[Dict]:
        """DuckDuckGo search - free, no API key needed"""
        results = []
        try:
            with DDGS() as ddgs:
                for r in ddgs.text(
                    query, 
                    max_results=self.max_results,
                    safesearch='off'
                ):
                    results.append({
                        "title": r.get("title", ""),
                        "url": r.get("href", ""),
                        "snippet": r.get("body", ""),
                        "source": "web"
                    })
            time.sleep(0.5)  # Rate limiting
        except Exception as e:
            print(f"[Search Error] DuckDuckGo: {e}")
        return results
    
    def arxiv_search(self, query: str) -> List[Dict]:
        """Academic papers from ArXiv"""
        results = []
        try:
            search = arxiv.Search(
                query=query,
                max_results=self.max_results,
                sort_by=arxiv.SortCriterion.Relevance
            )
            for paper in search.results():
                results.append({
                    "title": paper.title,
                    "url": paper.entry_id,
                    "snippet": paper.summary[:600],
                    "authors": [a.name for a in paper.authors[:3]],
                    "published": str(paper.published.date()),
                    "source": "arxiv"
                })
        except Exception as e:
            print(f"[ArXiv Error] {e}")
        return results
    
    def wikipedia_search(self, query: str) -> List[Dict]:
        """Wikipedia for factual background"""
        results = []
        try:
            wikipedia.set_lang('en')
            # First search to get the exact page title
            search_results = wikipedia.search(query, results=1)
            
            if search_results:
                page = wikipedia.page(search_results[0], auto_suggest=False)
                results.append({
                    "title": page.title,
                    "url": page.url,
                    "snippet": page.summary[:800],
                    "source": "wikipedia"
                })
        except wikipedia.exceptions.DisambiguationError as e:
            print(f"[Wiki Warning] Disambiguation for '{query}'. Using first option.")
            try:
                page = wikipedia.page(e.options[0], auto_suggest=False)
                results.append({
                    "title": page.title,
                    "url": page.url,
                    "snippet": page.summary[:800],
                    "source": "wikipedia"
                })
            except Exception as ex:
                print(f"[Wiki Error] Failed on disambiguation fallback: {ex}")
        except Exception as e:
            print(f"[Wiki Error] {e}")
        return results
    
    def multi_search(self, query: str, 
                     sources: List[str] = ["web", "arxiv", "wiki"]
                     ) -> List[Dict]:
        """Search across all sources"""
        all_results = []
        if "web" in sources:
            all_results.extend(self.web_search(query))
        if "arxiv" in sources:
            all_results.extend(self.arxiv_search(query))
        if "wiki" in sources:
            all_results.extend(self.wikipedia_search(query))
        return all_results