from sqlalchemy import Column, Integer, String, Text, DateTime, Boolean, JSON, Float, LargeBinary
from datetime import datetime
from database import Base

class Document(Base):
    __tablename__ = "documents"
    
    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String(255), nullable=False)
    original_filename = Column(String(255), nullable=False)
    file_path = Column(String(500), nullable=False)
    file_size = Column(Integer)
    file_type = Column(String(50))
    mime_type = Column(String(100))
    upload_status = Column(String(50), default="uploaded")  # uploaded, processing, processed, failed
    processing_status = Column(String(50), default="pending")  # pending, extracting, embedding, completed, failed
    extracted_text = Column(Text)
    chunk_count = Column(Integer, default=0)
    embedding_model = Column(String(100))
    document_metadata = Column("metadata", JSON)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

class DocumentChunk(Base):
    __tablename__ = "document_chunks"
    
    id = Column(Integer, primary_key=True, index=True)
    document_id = Column(Integer, nullable=False)
    chunk_index = Column(Integer, nullable=False)
    content = Column(Text, nullable=False)
    start_char = Column(Integer)
    end_char = Column(Integer)
    embedding_vector = Column(LargeBinary)  # Store embedding as binary
    embedding_model = Column(String(100))
    chunk_metadata = Column("metadata", JSON)
    created_at = Column(DateTime, default=datetime.utcnow)

class VectorStore(Base):
    __tablename__ = "vector_stores"
    
    id = Column(Integer, primary_key=True, index=True)
    collection_name = Column(String(255), nullable=False, unique=True)
    embedding_model = Column(String(100), nullable=False)
    dimension = Column(Integer, nullable=False)
    document_count = Column(Integer, default=0)
    chunk_count = Column(Integer, default=0)
    store_metadata = Column("metadata", JSON)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
