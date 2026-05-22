# tools/scraper.py
import requests
from bs4 import BeautifulSoup
from typing import Optional
import re

class WebScraper:
    
    HEADERS = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 Chrome/91.0 Safari/537.36"
        )
    }
    
    def scrape_url(self, url: str, 
                   max_chars: int = 3000) -> Optional[str]:
        """Extract clean text from URL"""
        try:
            resp = requests.get(
                url, 
                headers=self.HEADERS, 
                timeout=10
            )
            resp.raise_for_status()
            
            soup = BeautifulSoup(resp.text, 'html.parser')
            
            # Remove noise
            for tag in soup(["script", "style", "nav", 
                              "footer", "header", "ads"]):
                tag.decompose()
            
            # Extract main content
            # Try article tag first, then main, then body
            content = (
                soup.find('article') or 
                soup.find('main') or 
                soup.find('body')
            )
            
            if content:
                text = content.get_text(separator=' ', strip=True)
                text = re.sub(r'\s+', ' ', text)  # Clean whitespace
                return text[:max_chars]
                
        except Exception as e:
            print(f"[Scrape Error] {url}: {e}")
        return None