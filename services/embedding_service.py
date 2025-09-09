import openai
import google.generativeai as genai
import numpy as np
from typing import List, Optional
import os
from dotenv import load_dotenv

load_dotenv()

class EmbeddingService:
    def __init__(self):
        self.openai_client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
    
    async def generate_embeddings(
        self,
        texts: List[str],
        model: str = "openai"
    ) -> List[Optional[np.ndarray]]:
        """Generate embeddings for a list of texts"""
        if model == "openai":
            return await self.generate_openai_embeddings(texts)
        elif model == "gemini":
            return await self.generate_gemini_embeddings(texts)
        else:
            raise ValueError(f"Unsupported embedding model: {model}")
    
    async def generate_openai_embeddings(self, texts: List[str]) -> List[Optional[np.ndarray]]:
        """Generate embeddings using OpenAI"""
        try:
            response = self.openai_client.embeddings.create(
                model="text-embedding-ada-002",
                input=texts
            )
            
            embeddings = []
            for embedding_data in response.data:
                embedding = np.array(embedding_data.embedding, dtype=np.float32)
                embeddings.append(embedding)
            
            return embeddings
            
        except Exception as e:
            print(f"OpenAI embedding error: {e}")
            return [None] * len(texts)
    
    async def generate_gemini_embeddings(self, texts: List[str]) -> List[Optional[np.ndarray]]:
        """Generate embeddings using Gemini"""
        try:
            embeddings = []
            
            for text in texts:
                result = genai.embed_content(
                    model="models/embedding-001",
                    content=text,
                    task_type="retrieval_document"
                )
                embedding = np.array(result['embedding'], dtype=np.float32)
                embeddings.append(embedding)
            
            return embeddings
            
        except Exception as e:
            print(f"Gemini embedding error: {e}")
            return [None] * len(texts)
    
    async def generate_query_embedding(
        self,
        query: str,
        model: str = "openai"
    ) -> Optional[np.ndarray]:
        """Generate embedding for a single query"""
        embeddings = await self.generate_embeddings([query], model)
        return embeddings[0] if embeddings else None
