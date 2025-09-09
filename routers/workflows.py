from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from typing import List, Optional
from pydantic import BaseModel
from datetime import datetime, timezone  # Use timezone for UTC

from database import get_db
from models.workflow_models import Workflow, WorkflowExecution

router = APIRouter()

# Pydantic models
class WorkflowCreate(BaseModel):
    name: str
    description: Optional[str] = None
    nodes: List[dict] = []
    edges: List[dict] = []
    configuration: Optional[dict] = {}

class WorkflowUpdate(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    nodes: Optional[List[dict]] = None
    edges: Optional[List[dict]] = None
    configuration: Optional[dict] = None
    is_active: Optional[bool] = None

class WorkflowResponse(BaseModel):
    id: int
    name: str
    description: Optional[str]
    nodes: List[dict]
    edges: List[dict]
    configuration: dict
    is_active: bool
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True

class WorkflowExecutionCreate(BaseModel):
    workflow_id: int
    query: str
    session_id: Optional[str] = None  # For chat integration

class WorkflowExecutionResponse(BaseModel):
    id: int
    workflow_id: int
    query: str
    response: Optional[str]
    execution_time: Optional[int]
    status: str
    error_message: Optional[str]
    execution_metadata: Optional[dict] = None
    created_at: datetime

    class Config:
        from_attributes = True

class WorkflowValidationRequest(BaseModel):
    nodes: List[dict]
    edges: List[dict]

@router.get("/", response_model=List[WorkflowResponse])
async def list_workflows(
    skip: int = 0,
    limit: int = 100,
    active_only: bool = True,
    db: Session = Depends(get_db)
):
    """List all workflows"""
    query = db.query(Workflow)
    if active_only:
        query = query.filter(Workflow.is_active == True)
    
    workflows = query.offset(skip).limit(limit).all()
    return workflows

@router.post("/", response_model=WorkflowResponse)
async def create_workflow(workflow: WorkflowCreate, db: Session = Depends(get_db)):
    """Create a new workflow"""
    try:
        db_workflow = Workflow(
            name=workflow.name,
            description=workflow.description,
            nodes=workflow.nodes,
            edges=workflow.edges,
            configuration=workflow.configuration or {},  # Ensure dict
            is_active=True,  # Default active
            created_at=datetime.now(timezone.utc),
            updated_at=datetime.now(timezone.utc)
        )
        
        db.add(db_workflow)
        db.commit()
        db.refresh(db_workflow)
        return db_workflow
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Failed to create workflow: {str(e)}")

@router.get("/{workflow_id}", response_model=WorkflowResponse)
async def get_workflow(workflow_id: int, db: Session = Depends(get_db)):
    """Get a specific workflow"""
    workflow = db.query(Workflow).filter(Workflow.id == workflow_id).first()
    if not workflow:
        raise HTTPException(status_code=404, detail="Workflow not found")
    return workflow

@router.put("/{workflow_id}", response_model=WorkflowResponse)
async def update_workflow(
    workflow_id: int,
    workflow_update: WorkflowUpdate,
    db: Session = Depends(get_db)
):
    """Update a workflow"""
    workflow = db.query(Workflow).filter(Workflow.id == workflow_id).first()
    if not workflow:
        raise HTTPException(status_code=404, detail="Workflow not found")
    
    update_data = workflow_update.dict(exclude_unset=True)
    for field, value in update_data.items():
        setattr(workflow, field, value)
    
    workflow.updated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(workflow)
    return workflow

@router.delete("/{workflow_id}")
async def delete_workflow(workflow_id: int, db: Session = Depends(get_db)):
    """Delete a workflow"""
    workflow = db.query(Workflow).filter(Workflow.id == workflow_id).first()
    if not workflow:
        raise HTTPException(status_code=404, detail="Workflow not found")
    
    db.delete(workflow)
    db.commit()
    return {"message": "Workflow deleted successfully"}

@router.post("/validate", response_model=dict)
async def validate_workflow(
    validation_request: WorkflowValidationRequest,
    db: Session = Depends(get_db)  # Optional, if you want DB checks later
):
    """Validate a workflow configuration"""
    nodes = validation_request.nodes
    edges = validation_request.edges
    errors = []
    warnings = []
    
    # Check for required components
    has_user_query = any(node.get("type") == "userQuery" for node in nodes)
    has_output = any(node.get("type") == "output" for node in nodes)
    
    if not has_user_query:
        errors.append("Workflow must have at least one User Query component")
    
    if not has_output:
        errors.append("Workflow must have at least one Output component")
    
    if not edges:
        errors.append("Workflow must have connections between components")
    
    # Check for disconnected nodes
    connected_nodes = set()
    for edge in edges:
        connected_nodes.add(edge.get("source"))
        connected_nodes.add(edge.get("target"))
    
    disconnected_nodes = [
        node["id"] for node in nodes 
        if node["id"] not in connected_nodes
    ]
    
    if disconnected_nodes:
        warnings.append(f"Disconnected components: {', '.join(disconnected_nodes)}")
    
    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings
    }

@router.get("/{workflow_id}/executions", response_model=List[WorkflowExecutionResponse])
async def get_workflow_executions(
    workflow_id: int,
    skip: int = 0,
    limit: int = 50,
    db: Session = Depends(get_db)
):
    """Get execution history for a workflow"""
    executions = (
        db.query(WorkflowExecution)
        .filter(WorkflowExecution.workflow_id == workflow_id)
        .order_by(WorkflowExecution.created_at.desc())
        .offset(skip)
        .limit(limit)
        .all()
    )
    return executions

@router.post("/executions", response_model=WorkflowExecutionResponse)
async def execute_workflow(
    execution_create: WorkflowExecutionCreate,
    db: Session = Depends(get_db)
):
    """Execute a workflow and record the result"""
    # Verify workflow exists
    workflow = db.query(Workflow).filter(Workflow.id == execution_create.workflow_id).first()
    if not workflow:
        raise HTTPException(status_code=404, detail="Workflow not found")
    
    start_time = datetime.now(timezone.utc)
    response = None
    error_message = None
    status = "completed"
    execution_metadata = {}
    
    try:
        # TODO: Integrate with WorkflowExecutor from services/workflow_executor.py
        # For now, mock a simple response based on nodes/edges
        if any(node.get("type") == "llmEngine" for node in workflow.nodes):
            response = f"Mock LLM response to query: '{execution_create.query}' using workflow '{workflow.name}'"
            execution_metadata = {"mock": True, "token_usage": {"total_tokens": 100}}
        else:
            response = f"Basic response: Processed '{execution_create.query}' through {len(workflow.nodes)} nodes."
        
        execution_time = int((datetime.now(timezone.utc) - start_time).total_seconds() * 1000)
        
    except Exception as e:
        status = "failed"
        error_message = str(e)
        execution_time = int((datetime.now(timezone.utc) - start_time).total_seconds() * 1000)
    
    # Save execution record
    db_execution = WorkflowExecution(
        workflow_id=execution_create.workflow_id,
        query=execution_create.query,
        response=response,
        execution_time=execution_time,
        status=status,
        error_message=error_message,
        execution_metadata=execution_metadata,
        created_at=datetime.now(timezone.utc)
    )
    
    db.add(db_execution)
    db.commit()
    db.refresh(db_execution)
    return db_execution