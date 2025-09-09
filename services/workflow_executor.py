from typing import Dict, Any, List
from sqlalchemy.orm import Session
from datetime import datetime, timezone
import json
import time

from models.workflow_models import Workflow, WorkflowExecution

# Mock service classes (replace with real implementations when ready)
class LLMService:
    async def generate_response(self, model: str, messages: List[Dict[str, str]], temperature: float, max_tokens: int) -> Dict[str, Any]:
        """Mock LLM response"""
        time.sleep(0.5)  # Simulate API call
        content = f"Mock LLM response for query: {messages[-1]['content']}"
        return {
            "content": content,
            "usage": {"total_tokens": 150, "prompt_tokens": 100, "completion_tokens": 50}
        }

class VectorStoreService:
    async def search_similar(self, query: str, limit: int, threshold: float, embedding_model: str, db: Session) -> List[Dict[str, Any]]:
        """Mock vector store search"""
        return [
            {
                "document": {"filename": "mock_doc.txt"},
                "content": f"Mock knowledge base content for query: {query}",
                "similarity_score": 0.85
            }
        ]

class WebSearchService:
    async def search_and_summarize(self, query: str, num_results: int) -> str:
        """Mock web search"""
        return f"Mock web search results for: {query}"

class WorkflowExecutor:
    def __init__(self):
        self.llm_service = LLMService()
        self.vector_store = VectorStoreService()
        self.web_search_service = WebSearchService()
    
    async def execute_workflow(
        self,
        workflow_id: int,
        query: str,
        db: Session
    ) -> Dict[str, Any]:
        """Execute a complete workflow"""
        if len(query.strip()) < 1:
            raise ValueError("Query cannot be empty")
        if len(query) > 5000:
            raise ValueError("Query too long")
        
        workflow = db.query(Workflow).filter(Workflow.id == workflow_id).first()
        if not workflow:
            raise ValueError(f"Workflow {workflow_id} not found")
        
        execution = WorkflowExecution(
            workflow_id=workflow_id,
            query=query,
            status="running"
        )
        db.add(execution)
        db.commit()
        db.refresh(execution)
        
        try:
            start_time = datetime.now(timezone.utc)
            
            result = await self.process_workflow_nodes(
                workflow.nodes,
                workflow.edges,
                query,
                db
            )
            
            execution_time = int((datetime.now(timezone.utc) - start_time).total_seconds() * 1000)
            
            execution.response = result["response"]
            execution.execution_time = execution_time
            execution.execution_metadata = result.get("metadata", {})
            execution.status = "completed"
            db.commit()
            
            # Ensure frontend-compatible response
            metadata = result.get("metadata", {})
            metadata.setdefault("knowledge_sources", 0)
            metadata.setdefault("web_search_used", False)
            metadata.setdefault("token_usage", {"total_tokens": 0})
            
            return {
                "response": result["response"],
                "execution_time": execution_time,
                "token_usage": metadata["token_usage"],
                "knowledge_sources": metadata["knowledge_sources"],
                "web_search_used": metadata["web_search_used"],
                "metadata": metadata
            }
            
        except Exception as e:
            execution.status = "failed"
            execution.error_message = str(e)
            db.commit()
            raise
    
    async def process_workflow_nodes(
        self,
        nodes: List[Dict[str, Any]],
        edges: List[Dict[str, Any]],
        initial_query: str,
        db: Session
    ) -> Dict[str, Any]:
        """Process workflow nodes in the correct order"""
        execution_order = self.build_execution_order(nodes, edges)
        
        context = {
            "query": initial_query,
            "knowledge_context": None,
            "web_context": None,
            "response": None,
            "metadata": {
                "knowledge_sources": 0,
                "web_search_used": False,
                "token_usage": {"total_tokens": 0}
            }
        }
        
        for node_id in execution_order:
            node = next((n for n in nodes if n["id"] == node_id), None)
            if not node:
                print(f"Warning: Node {node_id} not found in workflow")
                continue
            
            node_type = node.get("type")
            node_config = node.get("data", {}).get("config", {})
            
            if node_type == "userQuery":
                context = await self.process_user_query_node(node_config, context)
            elif node_type == "knowledgeBase":
                context = await self.process_knowledge_base_node(node_config, context, db)
            elif node_type == "llmEngine":
                context = await self.process_llm_engine_node(node_config, context)
            elif node_type == "output":
                context = await self.process_output_node(node_config, context)
            else:
                print(f"Warning: Unknown node type '{node_type}' for node {node_id}")
        
        return {
            "response": context.get("response", "No response generated"),
            "metadata": context.get("metadata", {})
        }
    
    def build_execution_order(
        self,
        nodes: List[Dict[str, Any]],
        edges: List[Dict[str, Any]]
    ) -> List[str]:
        """Build the correct execution order based on node connections"""
        incoming_edges = {edge["target"] for edge in edges}
        start_nodes = [
            node["id"] for node in nodes
            if node.get("type") == "userQuery" and node["id"] not in incoming_edges
        ]
        
        if not start_nodes:
            raise ValueError("No starting node found (userQuery without incoming edges)")
        
        graph = {}
        for edge in edges:
            source = edge["source"]
            target = edge["target"]
            if source not in graph:
                graph[source] = []
            graph[source].append(target)
        
        visited = set()
        rec_stack = set()
        order = []
        
        def dfs(node_id):
            if node_id in rec_stack:
                raise ValueError(f"Cycle detected involving node {node_id}")
            if node_id in visited:
                return
            visited.add(node_id)
            rec_stack.add(node_id)
            
            for child in graph.get(node_id, []):
                dfs(child)
            
            rec_stack.remove(node_id)
            order.append(node_id)
        
        for start_node in start_nodes:
            dfs(start_node)
        
        all_node_ids = {node["id"] for node in nodes}
        if len(visited) < len(all_node_ids):
            disconnected = all_node_ids - visited
            print(f"Warning: Disconnected nodes: {disconnected}")
        
        return list(reversed(order))
    
    async def process_user_query_node(
        self,
        config: Dict[str, Any],
        context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Process user query node"""
        return context
    
    async def process_knowledge_base_node(
        self,
        config: Dict[str, Any],
        context: Dict[str, Any],
        db: Session
    ) -> Dict[str, Any]:
        """Process knowledge base node"""
        query = context["query"]
        embedding_model = config.get("embedding_model", "openai")
        similarity_threshold = config.get("similarity_threshold", 0.7)
        
        try:
            search_results = await self.vector_store.search_similar(
                query=query,
                limit=5,
                threshold=similarity_threshold,
                embedding_model=embedding_model,
                db=db
            )
        except Exception as e:
            print(f"Knowledge base error: {e}")
            search_results = []
        
        if search_results:
            knowledge_parts = [
                f"Document: {result.get('document', {}).get('filename', 'Unknown')}\n"
                f"Content: {result['content']}\n"
                f"Relevance: {result['similarity_score']:.2f}"
                for result in search_results
            ]
            context["knowledge_context"] = "\n\n".join(knowledge_parts)
            context["metadata"]["knowledge_sources"] = len(search_results)
        else:
            context["metadata"]["knowledge_sources"] = 0
        
        return context
    
    async def process_llm_engine_node(
        self,
        config: Dict[str, Any],
        context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Process LLM engine node"""
        model = config.get("model", "gpt-3.5-turbo")
        temperature = config.get("temperature", 0.7)
        max_tokens = config.get("max_tokens", 1000)
        use_web_search = config.get("useWebSearch", False)
        system_prompt = config.get("systemPrompt", "You are a helpful assistant.")
        custom_prompt = config.get("customPrompt", "")
        
        messages = [{"role": "system", "content": system_prompt}]
        if custom_prompt:
            messages.append({"role": "system", "content": custom_prompt})
        
        if context.get("knowledge_context"):
            messages.append({
                "role": "system",
                "content": f"Knowledge base:\n{context['knowledge_context']}"
            })
        
        if use_web_search:
            try:
                web_results = await self.web_search_service.search_and_summarize(
                    query=context["query"],
                    num_results=3
                )
                if web_results:
                    if len(web_results) > 2000:
                        web_results = web_results[:2000] + "... (truncated)"
                    messages.append({
                        "role": "system",
                        "content": f"Web search results:\n{web_results}"
                    })
                    context["metadata"]["web_search_used"] = True
                else:
                    context["metadata"]["web_search_used"] = False
            except Exception as e:
                context["metadata"]["web_search_used"] = False
                context["metadata"]["web_search_error"] = str(e)
                print(f"Web search error: {e}")
        
        messages.append({"role": "user", "content": context["query"]})
        
        try:
            response = await self.llm_service.generate_response(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens
            )
        except Exception as e:
            print(f"LLM error: {e}")
            response = {"content": f"Error generating response: {str(e)}", "usage": {"total_tokens": 0}}
        
        context["response"] = response["content"]
        context["metadata"]["llm_model"] = model
        context["metadata"]["token_usage"] = response.get("usage", {"total_tokens": 0})
        
        return context
    
    async def process_output_node(
        self,
        config: Dict[str, Any],
        context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Process output node"""
        display_format = config.get("displayFormat", "chat")
        
        if display_format == "markdown" and context.get("response"):
            context["response"] = f"**Response:** {context['response']}"
        elif display_format == "json" and context.get("response"):
            try:
                context["response"] = json.dumps({"answer": context["response"]})
            except:
                pass
        
        context["metadata"]["output_format"] = display_format
        return context