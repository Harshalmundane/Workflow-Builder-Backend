from fastapi import APIRouter, Depends, HTTPException
from typing import Optional
from pydantic import BaseModel
import uuid
from datetime import datetime
import os
import time
import requests
from dotenv import load_dotenv

print("=== LOADING CHAT ROUTER WITH AI INTEGRATION ===")

# Load environment variables early
load_dotenv()

# AI Configuration - Using OpenAI from your .env
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_API_URL = "https://api.openai.com/v1/chat/completions"

if not OPENAI_API_KEY:
    print("⚠️ WARNING: OPENAI_API_KEY not found in .env. Responses will fallback to dummy.")

# Comment out DB if not ready
# from database import get_db
print("✓ Skipped get_db for now (commented out)")

class ChatSessionCreate(BaseModel):
    workflow_id: int

class ChatSessionResponse(BaseModel):
    id: int
    workflow_id: int
    session_id: str
    created_at: datetime

class ChatQueryRequest(BaseModel):
    workflow_id: int
    query: str
    session_id: Optional[str] = None

class ChatQueryResponse(BaseModel):
    response: str
    session_id: str
    execution_time: int
    token_usage: Optional[dict] = None
    knowledge_sources: Optional[int] = None
    web_search_used: Optional[bool] = None
    metadata: Optional[dict] = {}

router = APIRouter()
print("✓ Router created")

@router.post("/sessions", response_model=ChatSessionResponse)
async def create_chat_session(session_create: ChatSessionCreate):
    print(f"create_chat_session called with workflow_id: {session_create.workflow_id}")
    
    session_id = str(uuid.uuid4())
    dummy_id = 1  # Replace with real DB ID later
    
    print(f"✓ Session created: {session_id}")
    return {
        "id": dummy_id,
        "workflow_id": session_create.workflow_id,
        "session_id": session_id,
        "created_at": datetime.utcnow()
    }

@router.post("/query", response_model=ChatQueryResponse)
async def chat_query(query_request: ChatQueryRequest):
    print(f"chat_query called with: workflow_id={query_request.workflow_id} query='{query_request.query}' session_id='{query_request.session_id}'")
    
    start_time = time.time()
    dummy_session_id = query_request.session_id or str(uuid.uuid4())
    query_lower = query_request.query.lower().strip()
    response_text = ""
    token_usage = {"total_tokens": 0}
    sources = 0
    web_search = False

    # Special handling for date query (local for accuracy and speed)
    if "today" in query_lower and "date" in query_lower:
        response_text = f"Today's date is {datetime.now().strftime('%B %d, %Y')}."
        token_usage = {"total_tokens": 10}  # Minimal for local logic
    else:
        # Use OpenAI API for real AI responses
        if OPENAI_API_KEY:
            try:
                headers = {
                    "Authorization": f"Bearer {OPENAI_API_KEY}",
                    "Content-Type": "application/json",
                }
                payload = {
                    "model": "gpt-3.5-turbo",  # Or "gpt-4o-mini" for better/cheaper
                    "messages": [
                        {"role": "system", "content": "You are a helpful AI assistant for a workflow chat interface. Keep responses concise and relevant."},
                        {"role": "user", "content": query_request.query}
                    ],
                    "max_tokens": 150,  # Limit for brevity
                    "temperature": 0.7,
                }
                api_response = requests.post(OPENAI_API_URL, json=payload, headers=headers)
                api_response.raise_for_status()
                ai_data = api_response.json()
                
                response_text = ai_data["choices"][0]["message"]["content"].strip()
                usage = ai_data.get("usage", {})
                token_usage = {
                    "total_tokens": usage.get("total_tokens", 0),
                    "prompt_tokens": usage.get("prompt_tokens", 0),
                    "completion_tokens": usage.get("completion_tokens", 0)
                }
                print(f"✓ OpenAI API success: {len(response_text)} chars")
            except requests.exceptions.RequestException as e:
                print(f"OpenAI API error: {e}")
                response_text = "Sorry, there was an issue connecting to the AI service. Please try again."
                token_usage = {"total_tokens": 0}
            except KeyError:
                print("Invalid OpenAI response format")
                response_text = "Sorry, an unexpected error occurred with the AI response."
                token_usage = {"total_tokens": 0}
        else:
            # Fallback if no API key
            response_text = f"Sorry, AI service not configured. Query was: {query_request.query}"
            token_usage = {"total_tokens": 0}

    execution_time = int((time.time() - start_time) * 1000)  # ms
    
    return {
        "response": response_text,
        "session_id": dummy_session_id,
        "execution_time": execution_time,
        "token_usage": token_usage,
        "knowledge_sources": sources,
        "web_search_used": web_search,
        "metadata": {"model": "openai/gpt-3.5-turbo" if OPENAI_API_KEY else "fallback"}
    }

print("=== CHAT ROUTER WITH AI LOADED SUCCESSFULLY! ===")
print(f"Routes available: {[r.path for r in router.routes]}")
print(f"OpenAI Key loaded: {'Yes' if OPENAI_API_KEY else 'No'}")