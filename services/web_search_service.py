import requests
import os
from typing import List, Dict, Any
from dotenv import load_dotenv

load_dotenv()

class WebSearchService:
    def __init__(self):
        self.serp_api_key = os.getenv("SERP_API_KEY")
        self.brave_api_key = os.getenv("BRAVE_API_KEY")
    
    async def search(
        self,
        query: str,
        num_results: int = 5,
        engine: str = "serp"
    ) -> List[Dict[str, Any]]:
        """Perform web search using the specified engine"""
        
        if engine == "serp":
            return await self.search_with_serp(query, num_results)
        elif engine == "brave":
            return await self.search_with_brave(query, num_results)
        else:
            raise ValueError(f"Unsupported search engine: {engine}")
    
    async def search_with_serp(self, query: str, num_results: int) -> List[Dict[str, Any]]:
        """Search using SerpAPI"""
        if not self.serp_api_key:
            raise ValueError("SERP_API_KEY not configured")
        
        try:
            url = "https://serpapi.com/search"
            params = {
                "q": query,
                "api_key": self.serp_api_key,
                "engine": "google",
                "num": num_results,
                "format": "json"
            }
            
            response = requests.get(url, params=params)
            response.raise_for_status()
            
            data = response.json()
            results = []
            
            # Extract organic results
            for result in data.get("organic_results", [])[:num_results]:
                results.append({
                    "title": result.get("title", ""),
                    "link": result.get("link", ""),
                    "snippet": result.get("snippet", ""),
                    "source": "google"
                })
            
            return results
            
        except Exception as e:
            raise Exception(f"SerpAPI search error: {str(e)}")
    
    async def search_with_brave(self, query: str, num_results: int) -> List[Dict[str, Any]]:
        """Search using Brave Search API"""
        if not self.brave_api_key:
            raise ValueError("BRAVE_API_KEY not configured")
        
        try:
            url = "https://api.search.brave.com/res/v1/web/search"
            headers = {
                "Accept": "application/json",
                "Accept-Encoding": "gzip",
                "X-Subscription-Token": self.brave_api_key
            }
            params = {
                "q": query,
                "count": num_results,
                "search_lang": "en",
                "country": "US",
                "safesearch": "moderate"
            }
            
            response = requests.get(url, headers=headers, params=params)
            response.raise_for_status()
            
            data = response.json()
            results = []
            
            # Extract web results
            for result in data.get("web", {}).get("results", [])[:num_results]:
                results.append({
                    "title": result.get("title", ""),
                    "link": result.get("url", ""),
                    "snippet": result.get("description", ""),
                    "source": "brave"
                })
            
            return results
            
        except Exception as e:
            raise Exception(f"Brave Search API error: {str(e)}")
    
    async def search_and_summarize(
        self,
        query: str,
        num_results: int = 3,
        engine: str = "serp"
    ) -> str:
        """Search and return a summarized context"""
        results = await self.search(query, num_results, engine)
        
        if not results:
            return "No search results found."
        
        # Combine search results into context
        context_parts = []
        for i, result in enumerate(results, 1):
            context_parts.append(
                f"{i}. {result['title']}\n{result['snippet']}\nSource: {result['link']}"
            )
        
        return "\n\n".join(context_parts)
