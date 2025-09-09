import chromadb
import numpy as np
from typing import List, Dict, Any, Optional
from sqlalchemy.orm import Session
import os

from models.document_models import Document, DocumentChunk
from services.embedding_service import EmbeddingService

class VectorStoreService:
    def __init__(self):
        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(path="./chroma_db")
        self.embedding_service = EmbeddingService()
    
    def get_collection(self, collection_name: str = "documents"):
        """Get or create a ChromaDB collection"""
        try:
            collection = self.client.get_collection(collection_name)
        except:
            collection = self.client.create_collection(
                name=collection_name,
                metadata={"description": "Document embeddings for RAG"}
            )
        return collection
    
    async def add_chunks(
        self,
        document_id: int,
        chunks: List[Dict[str, Any]],
        embeddings: List[np.ndarray],
        embedding_model: str,
        collection_name: str = "documents"
    ):
        """Add document chunks to the vector store"""
        collection = self.get_collection(collection_name)
        
        # Prepare data for ChromaDB
        ids = []
        documents = []
        metadatas = []
        embeddings_list = []
        
        for chunk, embedding in zip(chunks, embeddings):
            if embedding is not None:
                chunk_id = f"doc_{document_id}_chunk_{chunk['index']}"
                ids.append(chunk_id)
                documents.append(chunk["content"])
                metadatas.append({
                    "document_id": document_id,
                    "chunk_index": chunk["index"],
                    "start_char": chunk["start_char"],
                    "end_char": chunk["end_char"],
                    "embedding_model": embedding_model
                })
                embeddings_list.append(embedding.tolist())
        
        if ids:
            collection.add(
                ids=ids,
                documents=documents,
                metadatas=metadatas,
                embeddings=embeddings_list
            )
    
    async def search_similar(
        self,
        query: str,
        limit: int = 5,
        threshold: float = 0.7,
        embedding_model: str = "openai",
        collection_name: str = "documents",
        db: Session = None
    ) -> List[Dict[str, Any]]:
        """Search for similar document chunks"""
        
        # Generate query embedding
        query_embedding = await self.embedding_service.generate_query_embedding(
            query, embedding_model
        )
        
        if query_embedding is None:
            return []
        
        collection = self.get_collection(collection_name)
        
        # Search in ChromaDB
        results = collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=limit,
            include=["documents", "metadatas", "distances"]
        )
        
        # Process results
        search_results = []
        
        if results["ids"] and results["ids"][0]:
            for i, (doc_id, document, metadata, distance) in enumerate(zip(
                results["ids"][0],
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0]
            )):
                # Convert distance to similarity score (ChromaDB uses cosine distance)
                similarity_score = 1 - distance
                
                if similarity_score >= threshold:
                    result = {
                        "id": doc_id,
                        "content": document,
                        "similarity_score": similarity_score,
                        "metadata": metadata
                    }
                    
                    # Add document info if database session is provided
                    if db and metadata.get("document_id"):
                        document_record = db.query(Document).filter(
                            Document.id == metadata["document_id"]
                        ).first()
                        
                        if document_record:
                            result["document"] = {
                                "id": document_record.id,
                                "filename": document_record.original_filename,
                                "file_type": document_record.file_type
                            }
                    
                    search_results.append(result)
        
        return search_results
    
    async def delete_document_chunks(
        self,
        document_id: int,
        collection_name: str = "documents"
    ):
        """Delete all chunks for a specific document"""
        collection = self.get_collection(collection_name)
        
        # Get all chunk IDs for the document
        results = collection.get(
            where={"document_id": document_id},
            include=["metadatas"]
        )
        
        if results["ids"]:
            collection.delete(ids=results["ids"])
    
    def get_collection_stats(self, collection_name: str = "documents") -> Dict[str, Any]:
        """Get statistics about the collection"""
        try:
            collection = self.get_collection(collection_name)
            count = collection.count()
            
            return {
                "collection_name": collection_name,
                "total_chunks": count,
                "status": "active"
            }
        except Exception as e:
            return {
                "collection_name": collection_name,
                "total_chunks": 0,
                "status": "error",
                "error": str(e)
            }
