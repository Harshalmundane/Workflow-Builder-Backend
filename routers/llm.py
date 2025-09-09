from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from typing import List, Optional, Dict, Any
from pydantic import BaseModel
import asyncio

from database import get_db
from services.llm_service import LLMService
from services.web_search_service import WebSearchService

router = APIRouter()

# Pydantic models
class LLMRequest(BaseModel):
    model: str = "gpt-3.5-turbo"
    messages: List[Dict[str, str]]
    temperature: float = 0.7
    max_tokens: int = 1000
    stream: bool = False
    use_web_search: bool = False
    web_search_query: Optional[str] = None

class LLMResponse(BaseModel):
    response: str
    model: str
    usage: Dict[str, Any]
    metadata: Optional[Dict[str, Any]] = {}

class WebSearchRequest(BaseModel):
    query: str
    num_results: int = 5
    search_engine: str = "serp"  # serp or brave

class WebSearchResponse(BaseModel):
    results: List[Dict[str, Any]]
    query: str
    total_results: int

class ModelListResponse(BaseModel):
    models: List[Dict[str, str]]

@router.get("/models", response_model=ModelListResponse)
async def list_available_models():
    """List all available LLM models"""
    models = [
        {"id": "gpt-3.5-turbo", "name": "GPT-3.5 Turbo", "provider": "openai"},
        {"id": "gpt-4", "name": "GPT-4", "provider": "openai"},
        {"id": "gpt-4-turbo", "name": "GPT-4 Turbo", "provider": "openai"},
        {"id": "gemini-pro", "name": "Gemini Pro", "provider": "google"},
        {"id": "gemini-ultra", "name": "Gemini Ultra", "provider": "google"},
    ]
    return ModelListResponse(models=models)

@router.post("/generate", response_model=LLMResponse)
async def generate_response(request: LLMRequest):
    """Generate a response using the specified LLM"""
    try:
        llm_service = LLMService()
        
        # Perform web search if requested
        web_context = None
        if request.use_web_search and request.web_search_query:
            web_search_service = WebSearchService()
            search_results = await web_search_service.search(
                query=request.web_search_query,
                num_results=3
            )
            
            # Format web results as context
            web_context = "\n".join([
                f"Source: {result.get('title', 'Unknown')}\n{result.get('snippet', '')}"
                for result in search_results
            ])
            
            # Add web context to messages
            if web_context:
                context_message = {
                    "role": "system",
                    "content": f"Here is some relevant information from web search:\n\n{web_context}\n\nUse this information to help answer the user's question."
                }
                request.messages.insert(-1, context_message)
        
        # Generate response
        response = await llm_service.generate_response(
            model=request.model,
            messages=request.messages,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            stream=request.stream
        )
        
        metadata = {}
        if web_context:
            metadata["web_search_used"] = True
            metadata["web_search_query"] = request.web_search_query
        
        return LLMResponse(
            response=response["content"],
            model=request.model,
            usage=response.get("usage", {}),
            metadata=metadata
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM generation failed: {str(e)}")

@router.post("/web-search", response_model=WebSearchResponse)
async def web_search(request: WebSearchRequest):
    """Perform web search using the specified search engine"""
    try:
        web_search_service = WebSearchService()
        results = await web_search_service.search(
            query=request.query,
            num_results=request.num_results,
            engine=request.search_engine
        )
        
        return WebSearchResponse(
            results=results,
            query=request.query,
            total_results=len(results)
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Web search failed: {str(e)}")

@router.post("/chat-completion")
async def chat_completion(request: LLMRequest):
    """Stream chat completion response"""
    try:
        llm_service = LLMService()
        
        if request.stream:
            # Return streaming response
            from fastapi.responses import StreamingResponse
            
            async def generate_stream():
                async for chunk in llm_service.generate_stream(
                    model=request.model,
                    messages=request.messages,
                    temperature=request.temperature,
                    max_tokens=request.max_tokens
                ):
                    yield f"data: {chunk}\n\n"
                yield "data: [DONE]\n\n"
            
            return StreamingResponse(
                generate_stream(),
                media_type="text/plain",
                headers={"Cache-Control": "no-cache"}
            )
        else:
            # Return regular response
            response = await llm_service.generate_response(
                model=request.model,
                messages=request.messages,
                temperature=request.temperature,
                max_tokens=request.max_tokens
            )
            return response
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chat completion failed: {str(e)}")
