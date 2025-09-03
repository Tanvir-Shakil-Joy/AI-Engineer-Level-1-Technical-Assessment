from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, Dict, Any
from .rag_pipeline import RAGPipeline

app = FastAPI(title="Multilingual RAG API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

rag_pipeline: Optional[RAGPipeline] = None

class QueryRequest(BaseModel):
    query: str
    evaluate: bool = False

class QueryResponse(BaseModel):
    query: str
    response: str
    retrieved_documents_count: int
    evaluation: Optional[Dict[str, float]] = None

def set_rag_pipeline(pipeline: RAGPipeline):
    global rag_pipeline
    rag_pipeline = pipeline

@app.get("/health")
async def health_check():
    return {"status": "healthy", "message": "RAG API is running"}

@app.post("/query", response_model=QueryResponse)
async def process_query(request: QueryRequest):
    if not rag_pipeline:
        raise HTTPException(status_code=500, detail="RAG pipeline not initialized")
    
    try:
        result = rag_pipeline.process_query(request.query)
        
        response_data = {
            "query": result["query"],
            "response": result["response"],
            "retrieved_documents_count": result["retrieved_documents_count"]
        }
        
        if request.evaluate:
            retrieved_docs = rag_pipeline.retrieve_documents(request.query)
            evaluation = rag_pipeline.evaluate_response(
                request.query, 
                result["response"], 
                retrieved_docs
            )
            response_data["evaluation"] = evaluation
        
        return QueryResponse(**response_data)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")

@app.get("/memory/stats")
async def get_memory_stats():
    if not rag_pipeline:
        raise HTTPException(status_code=500, detail="RAG pipeline not initialized")
    
    return rag_pipeline.memory_manager.get_conversation_summary()

@app.delete("/memory/clear")
async def clear_memory():
    if not rag_pipeline:
        raise HTTPException(status_code=500, detail="RAG pipeline not initialized")
    
    rag_pipeline.memory_manager.clear_short_term_memory()
    return {"message": "Memory cleared successfully"}

@app.get("/documents/stats")
async def get_document_stats():
    if not rag_pipeline:
        raise HTTPException(status_code=500, detail="RAG pipeline not initialized")
    
    return rag_pipeline.vector_store.get_collection_stats()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)