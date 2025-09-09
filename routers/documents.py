from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form
from sqlalchemy.orm import Session
from typing import List, Optional
from pydantic import BaseModel
import os
import uuid
import aiofiles
from datetime import datetime

from database import get_db
from models.document_models import Document, DocumentChunk
from services.document_processor import DocumentProcessor
from services.vector_store import VectorStoreService

router = APIRouter()

# Pydantic models
class DocumentResponse(BaseModel):
    id: int
    filename: str
    original_filename: str
    file_size: int
    file_type: str
    upload_status: str
    processing_status: str
    chunk_count: int
    embedding_model: Optional[str]
    created_at: datetime

    class Config:
        from_attributes = True

class DocumentChunkResponse(BaseModel):
    id: int
    document_id: int
    chunk_index: int
    content: str
    start_char: int
    end_char: int
    embedding_model: Optional[str]

    class Config:
        from_attributes = True

class DocumentSearchRequest(BaseModel):
    query: str
    limit: int = 5
    similarity_threshold: float = 0.7
    embedding_model: str = "openai"

class DocumentSearchResult(BaseModel):
    chunk: DocumentChunkResponse
    similarity_score: float
    document: DocumentResponse

@router.get("/", response_model=List[DocumentResponse])
async def list_documents(
    skip: int = 0,
    limit: int = 100,
    status: Optional[str] = None,
    db: Session = Depends(get_db)
):
    """List all documents"""
    query = db.query(Document)
    
    if status:
        query = query.filter(Document.processing_status == status)
    
    documents = query.offset(skip).limit(limit).all()
    return documents

@router.post("/upload", response_model=DocumentResponse)
async def upload_document(
    file: UploadFile = File(...),
    embedding_model: str = Form("openai"),
    auto_process: bool = Form(True),
    db: Session = Depends(get_db)
):
    """Upload a document for processing"""
    
    # Validate file type
    allowed_types = {
        "application/pdf": ".pdf",
        "text/plain": ".txt",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx"
    }
    
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Allowed types: {list(allowed_types.values())}"
        )
    
    # Generate unique filename
    file_extension = allowed_types[file.content_type]
    unique_filename = f"{uuid.uuid4()}{file_extension}"
    file_path = f"uploads/{unique_filename}"
    
    # Ensure uploads directory exists
    os.makedirs("uploads", exist_ok=True)
    
    # Save file
    async with aiofiles.open(file_path, 'wb') as f:
        content = await file.read()
        await f.write(content)
    
    # Create database record
    document = Document(
        filename=unique_filename,
        original_filename=file.filename,
        file_path=file_path,
        file_size=len(content),
        file_type=file_extension,
        mime_type=file.content_type,
        embedding_model=embedding_model,
        upload_status="uploaded",
        processing_status="pending"
    )
    
    db.add(document)
    db.commit()
    db.refresh(document)
    
    # Process document if auto_process is enabled
    if auto_process:
        try:
            processor = DocumentProcessor()
            await processor.process_document(document.id, db)
        except Exception as e:
            # Update status to failed but don't raise error
            document.processing_status = "failed"
            document.metadata = {"error": str(e)}
            db.commit()
    
    return document

@router.get("/{document_id}", response_model=DocumentResponse)
async def get_document(document_id: int, db: Session = Depends(get_db)):
    """Get a specific document"""
    document = db.query(Document).filter(Document.id == document_id).first()
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    return document

@router.post("/{document_id}/process")
async def process_document(document_id: int, db: Session = Depends(get_db)):
    """Manually trigger document processing"""
    document = db.query(Document).filter(Document.id == document_id).first()
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    
    if document.processing_status == "completed":
        raise HTTPException(status_code=400, detail="Document already processed")
    
    try:
        processor = DocumentProcessor()
        await processor.process_document(document_id, db)
        return {"message": "Document processing started"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")

@router.get("/{document_id}/chunks", response_model=List[DocumentChunkResponse])
async def get_document_chunks(
    document_id: int,
    skip: int = 0,
    limit: int = 100,
    db: Session = Depends(get_db)
):
    """Get chunks for a specific document"""
    chunks = (
        db.query(DocumentChunk)
        .filter(DocumentChunk.document_id == document_id)
        .offset(skip)
        .limit(limit)
        .all()
    )
    return chunks

@router.post("/search", response_model=List[DocumentSearchResult])
async def search_documents(
    search_request: DocumentSearchRequest,
    db: Session = Depends(get_db)
):
    """Search documents using vector similarity"""
    try:
        vector_service = VectorStoreService()
        results = await vector_service.search_similar(
            query=search_request.query,
            limit=search_request.limit,
            threshold=search_request.similarity_threshold,
            embedding_model=search_request.embedding_model,
            db=db
        )
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")

@router.delete("/{document_id}")
async def delete_document(document_id: int, db: Session = Depends(get_db)):
    """Delete a document and its chunks"""
    document = db.query(Document).filter(Document.id == document_id).first()
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    
    # Delete file from filesystem
    if os.path.exists(document.file_path):
        os.remove(document.file_path)
    
    # Delete chunks
    db.query(DocumentChunk).filter(DocumentChunk.document_id == document_id).delete()
    
    # Delete document
    db.delete(document)
    db.commit()
    
    return {"message": "Document deleted successfully"}
