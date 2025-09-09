import fitz  # PyMuPDF
import os
from typing import List, Dict, Any
from sqlalchemy.orm import Session
import asyncio

from models.document_models import Document, DocumentChunk
from services.embedding_service import EmbeddingService
from services.vector_store import VectorStoreService

class DocumentProcessor:
    def __init__(self):
        self.embedding_service = EmbeddingService()
        self.vector_store = VectorStoreService()
    
    async def process_document(self, document_id: int, db: Session):
        """Process a document: extract text, create chunks, generate embeddings"""
        document = db.query(Document).filter(Document.id == document_id).first()
        if not document:
            raise ValueError(f"Document {document_id} not found")
        
        try:
            # Update status
            document.processing_status = "extracting"
            db.commit()
            
            # Extract text
            extracted_text = await self.extract_text(document.file_path, document.file_type)
            document.extracted_text = extracted_text
            
            # Create chunks
            document.processing_status = "chunking"
            db.commit()
            
            chunks = self.create_chunks(extracted_text)
            
            # Generate embeddings
            document.processing_status = "embedding"
            db.commit()
            
            await self.generate_embeddings(document, chunks, db)
            
            # Update final status
            document.processing_status = "completed"
            document.chunk_count = len(chunks)
            db.commit()
            
        except Exception as e:
            document.processing_status = "failed"
            document.metadata = {"error": str(e)}
            db.commit()
            raise
    
    async def extract_text(self, file_path: str, file_type: str) -> str:
        """Extract text from different file types"""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        if file_type == ".pdf":
            return await self.extract_pdf_text(file_path)
        elif file_type == ".txt":
            return await self.extract_txt_text(file_path)
        elif file_type == ".docx":
            return await self.extract_docx_text(file_path)
        else:
            raise ValueError(f"Unsupported file type: {file_type}")
    
    async def extract_pdf_text(self, file_path: str) -> str:
        """Extract text from PDF using PyMuPDF"""
        text = ""
        doc = fitz.open(file_path)
        
        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            text += page.get_text()
            text += "\n\n"  # Add page separator
        
        doc.close()
        return text.strip()
    
    async def extract_txt_text(self, file_path: str) -> str:
        """Extract text from plain text file"""
        with open(file_path, 'r', encoding='utf-8') as file:
            return file.read()
    
    async def extract_docx_text(self, file_path: str) -> str:
        """Extract text from DOCX file"""
        try:
            from docx import Document as DocxDocument
            doc = DocxDocument(file_path)
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            return text.strip()
        except ImportError:
            raise ImportError("python-docx package required for DOCX processing")
    
    def create_chunks(
        self,
        text: str,
        chunk_size: int = 1000,
        overlap: int = 200
    ) -> List[Dict[str, Any]]:
        """Split text into overlapping chunks"""
        chunks = []
        start = 0
        chunk_index = 0
        
        while start < len(text):
            end = start + chunk_size
            
            # Try to break at sentence or word boundary
            if end < len(text):
                # Look for sentence ending
                sentence_end = text.rfind('.', start, end)
                if sentence_end > start + chunk_size // 2:
                    end = sentence_end + 1
                else:
                    # Look for word boundary
                    word_end = text.rfind(' ', start, end)
                    if word_end > start + chunk_size // 2:
                        end = word_end
            
            chunk_text = text[start:end].strip()
            
            if chunk_text:
                chunks.append({
                    "index": chunk_index,
                    "content": chunk_text,
                    "start_char": start,
                    "end_char": end
                })
                chunk_index += 1
            
            # Move start position with overlap
            start = max(start + 1, end - overlap)
        
        return chunks
    
    async def generate_embeddings(
        self,
        document: Document,
        chunks: List[Dict[str, Any]],
        db: Session
    ):
        """Generate embeddings for document chunks"""
        # Delete existing chunks
        db.query(DocumentChunk).filter(DocumentChunk.document_id == document.id).delete()
        
        # Process chunks in batches
        batch_size = 10
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            
            # Generate embeddings for batch
            texts = [chunk["content"] for chunk in batch]
            embeddings = await self.embedding_service.generate_embeddings(
                texts, document.embedding_model
            )
            
            # Save chunks with embeddings
            for chunk, embedding in zip(batch, embeddings):
                db_chunk = DocumentChunk(
                    document_id=document.id,
                    chunk_index=chunk["index"],
                    content=chunk["content"],
                    start_char=chunk["start_char"],
                    end_char=chunk["end_char"],
                    embedding_vector=embedding.tobytes() if embedding is not None else None,
                    embedding_model=document.embedding_model
                )
                db.add(db_chunk)
            
            db.commit()
            
            # Add to vector store
            await self.vector_store.add_chunks(
                document.id, batch, embeddings, document.embedding_model
            )
