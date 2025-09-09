import openai
import google.generativeai as genai
import json
from typing import List, Dict, Any, AsyncGenerator
import os
from dotenv import load_dotenv

load_dotenv()

class LLMService:
    def __init__(self):
        self.openai_client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
    
    async def generate_response(
        self,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 1000,
        stream: bool = False
    ) -> Dict[str, Any]:
        """Generate a response using the specified model"""
        
        if model.startswith("gpt"):
            return await self.generate_openai_response(
                model, messages, temperature, max_tokens, stream
            )
        elif model.startswith("gemini"):
            return await self.generate_gemini_response(
                model, messages, temperature, max_tokens
            )
        else:
            raise ValueError(f"Unsupported model: {model}")
    
    async def generate_openai_response(
        self,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: int,
        stream: bool = False
    ) -> Dict[str, Any]:
        """Generate response using OpenAI models"""
        try:
            response = self.openai_client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=stream
            )
            
            if stream:
                return {"stream": response}
            else:
                return {
                    "content": response.choices[0].message.content,
                    "usage": {
                        "prompt_tokens": response.usage.prompt_tokens,
                        "completion_tokens": response.usage.completion_tokens,
                        "total_tokens": response.usage.total_tokens
                    },
                    "model": model
                }
                
        except Exception as e:
            raise Exception(f"OpenAI API error: {str(e)}")
    
    async def generate_gemini_response(
        self,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: int
    ) -> Dict[str, Any]:
        """Generate response using Gemini models"""
        try:
            # Convert messages to Gemini format
            gemini_model = genai.GenerativeModel(
                model_name="gemini-pro" if model == "gemini-pro" else "gemini-pro"
            )
            
            # Combine messages into a single prompt for Gemini
            prompt = self.convert_messages_to_gemini_prompt(messages)
            
            response = gemini_model.generate_content(
                prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=temperature,
                    max_output_tokens=max_tokens
                )
            )
            
            return {
                "content": response.text,
                "usage": {
                    "prompt_tokens": 0,  # Gemini doesn't provide token counts
                    "completion_tokens": 0,
                    "total_tokens": 0
                },
                "model": model
            }
            
        except Exception as e:
            raise Exception(f"Gemini API error: {str(e)}")
    
    def convert_messages_to_gemini_prompt(self, messages: List[Dict[str, str]]) -> str:
        """Convert OpenAI-style messages to Gemini prompt format"""
        prompt_parts = []
        
        for message in messages:
            role = message.get("role", "user")
            content = message.get("content", "")
            
            if role == "system":
                prompt_parts.append(f"System: {content}")
            elif role == "user":
                prompt_parts.append(f"User: {content}")
            elif role == "assistant":
                prompt_parts.append(f"Assistant: {content}")
        
        return "\n\n".join(prompt_parts)
    
    async def generate_stream(
        self,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 1000
    ) -> AsyncGenerator[str, None]:
        """Generate streaming response"""
        
        if model.startswith("gpt"):
            async for chunk in self.generate_openai_stream(
                model, messages, temperature, max_tokens
            ):
                yield chunk
        else:
            # For non-streaming models, yield the complete response
            response = await self.generate_response(
                model, messages, temperature, max_tokens
            )
            yield json.dumps({"content": response["content"]})
    
    async def generate_openai_stream(
        self,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: int
    ) -> AsyncGenerator[str, None]:
        """Generate streaming response from OpenAI"""
        try:
            stream = self.openai_client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True
            )
            
            for chunk in stream:
                if chunk.choices[0].delta.content is not None:
                    yield json.dumps({
                        "content": chunk.choices[0].delta.content
                    })
                    
        except Exception as e:
            yield json.dumps({"error": f"OpenAI streaming error: {str(e)}"})
