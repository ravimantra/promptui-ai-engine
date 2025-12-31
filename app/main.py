"""
PromptUI AI Engine - FastAPI Service
Provides AI-powered features: Embeddings, RAG, Evaluation
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Optional

# Lazy imports (will be implemented)
try:
    from app.embeddings.retriever import EmbeddingRetriever
except ImportError:
    EmbeddingRetriever = None

try:
    from app.rag.system import ComponentRAG
except ImportError:
    ComponentRAG = None

try:
    from app.evaluation.evaluator import ComponentEvaluator
except ImportError:
    ComponentEvaluator = None

app = FastAPI(
    title="PromptUI AI Engine",
    description="AI-powered services for PromptUI component generation",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "https://uxclicks.com"],  # Next.js dev & prod
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize services (lazy initialization)
embedding_retriever = EmbeddingRetriever() if EmbeddingRetriever else None
rag_system = ComponentRAG() if ComponentRAG else None
evaluator = ComponentEvaluator() if ComponentEvaluator else None


# Request/Response Models
class RetrieveRequest(BaseModel):
    query: str
    component_type: str
    limit: int = 2


class EmbeddingRequest(BaseModel):
    text: str


class EvaluationRequest(BaseModel):
    user_query: str
    generated_config: Dict
    expected_features: List[str]


# Health check
@app.get("/health")
async def health():
    return {"status": "healthy", "service": "PromptUI AI Engine"}


# Embeddings endpoint
@app.post("/api/embeddings/retrieve")
async def retrieve_examples(request: RetrieveRequest):
    """
    Retrieve relevant examples using embedding-based semantic search
    Replaces keyword matching with vector similarity
    """
    if not embedding_retriever:
        return {"error": "EmbeddingRetriever not initialized", "examples": []}
    
    results = await embedding_retriever.find_relevant_examples(
        request.query,
        request.component_type,
        request.limit
    )
    return {"examples": results}


@app.post("/api/embeddings/generate")
async def generate_embedding(request: EmbeddingRequest):
    """
    Generate embedding vector for given text
    """
    if not embedding_retriever:
        return {"error": "EmbeddingRetriever not initialized"}
    
    embedding = await embedding_retriever._get_embedding(request.text)
    return {"embedding": embedding, "dimensions": len(embedding)}


# RAG endpoint
@app.post("/api/rag/retrieve")
async def retrieve_rag_context(request: RetrieveRequest):
    """
    Retrieve context using RAG (Retrieval-Augmented Generation)
    Combines semantic search with context retrieval
    """
    if not rag_system:
        return {"error": "RAG system not initialized", "examples": []}
    
    context = await rag_system.retrieve_context(
        request.query,
        request.component_type,
        k=request.limit
    )
    return context


# Evaluation endpoint
@app.post("/api/evaluation/evaluate")
async def evaluate_component(request: EvaluationRequest):
    """
    Evaluate component generation quality
    Returns: accuracy, completeness, correctness, production_ready scores
    """
    if not evaluator:
        return {"error": "Evaluator not initialized"}
    
    evaluation = evaluator.evaluate(
        request.user_query,
        request.generated_config,
        request.expected_features
    )
    return evaluation


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

