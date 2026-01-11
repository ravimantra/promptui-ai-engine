"""
Day 12: API Design Best Practices

Mathematical Concepts:
- API Design: Consistency, predictability, usability
- Response Time: P50, P95, P99 percentiles
- API Versioning: Backward compatibility
"""

from fastapi import FastAPI, APIRouter, Header, Depends
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import Optional, List
from enum import Enum
import time


# API Versioning
class APIVersion(str, Enum):
    """API version enumeration"""
    V1 = "v1"
    V2 = "v2"


# Request/Response Models
class EmbeddingRequest(BaseModel):
    """Request model for embedding generation"""
    text: str = Field(..., min_length=1, max_length=10000, description="Text to embed")
    model: Optional[str] = Field(default="text-embedding-3-small", description="Embedding model")
    
    class Config:
        schema_extra = {
            "example": {
                "text": "Create a table with user data",
                "model": "text-embedding-3-small"
            }
        }


class EmbeddingResponse(BaseModel):
    """Response model for embedding generation"""
    embedding: List[float] = Field(..., description="Embedding vector")
    dimensions: int = Field(..., description="Vector dimensions")
    model: str = Field(..., description="Model used")
    text_length: int = Field(..., description="Input text length")


class ErrorResponse(BaseModel):
    """Standard error response"""
    error: str = Field(..., description="Error type")
    message: str = Field(..., description="Error message")
    code: Optional[str] = Field(None, description="Error code")
    timestamp: str = Field(..., description="Error timestamp")


# Create FastAPI app
app = FastAPI(
    title="PromptUI AI Engine API",
    description="Production-ready AI service for component generation",
    version="1.0.0",
    docs_url="/docs",  # Swagger UI
    redoc_url="/redoc",  # ReDoc
    openapi_url="/openapi.json"  # OpenAPI schema
)


# API Version Router
v1_router = APIRouter(prefix="/api/v1", tags=["v1"])
v2_router = APIRouter(prefix="/api/v2", tags=["v2"])


# Dependency: API Version
def get_api_version(api_version: Optional[str] = Header(None, alias="X-API-Version")) -> APIVersion:
    """Extract API version from header"""
    if api_version:
        try:
            return APIVersion(api_version.lower())
        except ValueError:
            return APIVersion.V1
    return APIVersion.V1


# Dependency: Request ID (for tracing)
def get_request_id(request_id: Optional[str] = Header(None, alias="X-Request-ID")) -> str:
    """Extract or generate request ID"""
    return request_id or f"req_{int(time.time() * 1000)}"


# V1 Endpoints (Legacy)
@v1_router.post("/embeddings/generate", response_model=EmbeddingResponse)
async def generate_embedding_v1(
    request: EmbeddingRequest,
    request_id: str = Depends(get_request_id)
):
    """
    Generate embedding (V1 API)
    
    Mathematical: API versioning enables evolution
    - Maintain backward compatibility
    - Gradual migration path
    - Deprecation strategy
    """
    # Simulate embedding generation
    embedding = [0.1] * 1536
    
    return EmbeddingResponse(
        embedding=embedding,
        dimensions=1536,
        model=request.model,
        text_length=len(request.text)
    )


# V2 Endpoints (Enhanced)
@v2_router.post("/embeddings/generate", response_model=EmbeddingResponse)
async def generate_embedding_v2(
    request: EmbeddingRequest,
    request_id: str = Depends(get_request_id)
):
    """
    Generate embedding (V2 API - Enhanced)
    
    Mathematical: API evolution
    - V2: Better performance, new features
    - V1: Maintained for compatibility
    - Migration path: Gradual adoption
    """
    # V2: Enhanced with caching, batching, etc.
    embedding = [0.1] * 1536
    
    return EmbeddingResponse(
        embedding=embedding,
        dimensions=1536,
        model=request.model,
        text_length=len(request.text)
    )


# Include routers
app.include_router(v1_router)
app.include_router(v2_router)


# Root endpoint
@app.get("/")
async def root():
    """API root endpoint"""
    return {
        "service": "PromptUI AI Engine",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }


# Health check
@app.get("/health")
async def health():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": time.time()
    }


# API Design Principles Example
class APIDesignPrinciples:
    """
    API Design Best Practices
    
    Mathematical Principles:
    1. Consistency: Same patterns across endpoints
    2. Predictability: Expected behavior
    3. Usability: Easy to use and understand
    4. Performance: Fast response times
    """
    
    @staticmethod
    def design_restful_endpoints():
        """
        RESTful API design
        
        Mathematical: Resource-based design
        - GET: Retrieve (idempotent)
        - POST: Create (non-idempotent)
        - PUT: Update (idempotent)
        - DELETE: Remove (idempotent)
        """
        examples = {
            "GET /api/v1/embeddings/{id}": "Retrieve embedding by ID",
            "POST /api/v1/embeddings": "Create new embedding",
            "PUT /api/v1/embeddings/{id}": "Update embedding",
            "DELETE /api/v1/embeddings/{id}": "Delete embedding"
        }
        return examples
    
    @staticmethod
    def design_response_formats():
        """
        Consistent response formats
        
        Mathematical: Predictability
        - Success: {data, metadata}
        - Error: {error, message, code}
        - Pagination: {items, total, page, limit}
        """
        return {
            "success": {
                "data": {},
                "metadata": {
                    "request_id": "req_123",
                    "timestamp": "2025-01-01T00:00:00Z"
                }
            },
            "error": {
                "error": "ValidationError",
                "message": "Invalid input",
                "code": "VALIDATION_ERROR"
            },
            "pagination": {
                "items": [],
                "total": 100,
                "page": 1,
                "limit": 10
            }
        }


# Example usage
if __name__ == "__main__":
    import uvicorn
    
    print("API Design Best Practices")
    print("=" * 50)
    
    principles = APIDesignPrinciples()
    
    print("\n1. RESTful Endpoints:")
    for endpoint, description in principles.design_restful_endpoints().items():
        print(f"   {endpoint}: {description}")
    
    print("\n2. Response Formats:")
    formats = principles.design_response_formats()
    for format_type, example in formats.items():
        print(f"\n   {format_type.upper()}:")
        print(f"     {example}")
    
    print("\n\nStart server with: uvicorn api_design:app --reload")
    print("\nAPI Documentation:")
    print("  - Swagger UI: http://localhost:8000/docs")
    print("  - ReDoc: http://localhost:8000/redoc")
    print("  - OpenAPI Schema: http://localhost:8000/openapi.json")
    
    # uvicorn.run(app, host="0.0.0.0", port=8000)


