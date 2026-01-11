"""
Day 11: Production Error Handling

Mathematical Concepts:
- Error Rate: Errors / Total Requests
- Availability: Uptime / Total Time
- MTTR: Mean Time To Recovery
"""

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, ValidationError
from typing import Optional, Dict, Any
import traceback
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class APIError(BaseModel):
    """Standard API error response"""
    error: str
    message: str
    code: Optional[str] = None
    details: Optional[Dict[str, Any]] = None


class CustomHTTPException(HTTPException):
    """Custom HTTP exception with error code"""
    def __init__(
        self,
        status_code: int,
        error: str,
        message: str,
        code: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None
    ):
        super().__init__(status_code=status_code, detail=message)
        self.error = error
        self.code = code
        self.details = details


# Create FastAPI app
app = FastAPI(title="Error Handling Demo")


# Global exception handlers
@app.exception_handler(CustomHTTPException)
async def custom_exception_handler(request: Request, exc: CustomHTTPException):
    """
    Handle custom HTTP exceptions
    
    Mathematical: Error handling reduces user frustration
    - Clear error messages improve UX
    - Proper status codes enable client handling
    """
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.error,
            "message": exc.detail,
            "code": exc.code,
            "details": exc.details
        }
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """
    Handle Pydantic validation errors
    
    Mathematical: Input validation prevents downstream errors
    - Catch errors early (fail fast)
    - Reduce error rate in business logic
    """
    errors = []
    for error in exc.errors():
        errors.append({
            "field": ".".join(str(loc) for loc in error["loc"]),
            "message": error["msg"],
            "type": error["type"]
        })
    
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "error": "ValidationError",
            "message": "Request validation failed",
            "code": "VALIDATION_ERROR",
            "details": {"errors": errors}
        }
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """
    Handle unexpected exceptions
    
    Mathematical: Error logging enables debugging
    - Log full traceback for debugging
    - Return user-friendly message
    - Don't expose internal details
    """
    # Log full error for debugging
    logger.error(f"Unexpected error: {exc}", exc_info=True)
    
    # Return user-friendly error
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "InternalServerError",
            "message": "An unexpected error occurred. Please try again later.",
            "code": "INTERNAL_ERROR"
        }
    )


# Example endpoints with error handling
class EmbeddingRequest(BaseModel):
    text: str
    
    class Config:
        # Example: Custom validation
        pass


@app.post("/api/embeddings/generate")
async def generate_embedding(request: EmbeddingRequest):
    """
    Generate embedding with proper error handling
    
    Mathematical: Error handling improves reliability
    - Input validation: Catch errors early
    - Service errors: Handle gracefully
    - User feedback: Clear error messages
    """
    # Input validation (handled by Pydantic)
    if not request.text or len(request.text.strip()) == 0:
        raise CustomHTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            error="InvalidInput",
            message="Text cannot be empty",
            code="EMPTY_TEXT"
        )
    
    if len(request.text) > 10000:
        raise CustomHTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            error="InvalidInput",
            message="Text too long (max 10,000 characters)",
            code="TEXT_TOO_LONG"
        )
    
    # Simulate service error
    try:
        # Simulate embedding generation
        if "error" in request.text.lower():
            raise ValueError("Simulated service error")
        
        # Success response
        return {
            "embedding": [0.1] * 1536,
            "dimensions": 1536,
            "text_length": len(request.text)
        }
    
    except ValueError as e:
        # Service-specific error
        raise CustomHTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            error="ServiceError",
            message="Embedding service temporarily unavailable",
            code="SERVICE_ERROR",
            details={"reason": str(e)}
        )


@app.get("/api/health")
async def health_check():
    """
    Health check endpoint
    
    Mathematical: Monitoring enables reliability
    - Uptime monitoring
    - Error rate tracking
    - Performance metrics
    """
    return {
        "status": "healthy",
        "service": "PromptUI AI Engine",
        "version": "1.0.0"
    }


@app.get("/api/ready")
async def readiness_check():
    """
    Readiness check (for Kubernetes)
    
    Mathematical: Deployment reliability
    - Check dependencies
    - Verify service availability
    - Enable graceful deployments
    """
    # Check if services are ready
    # (In production, check database, external APIs, etc.)
    services_ready = True  # Simulate check
    
    if not services_ready:
        raise CustomHTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            error="NotReady",
            message="Service dependencies not ready",
            code="DEPENDENCIES_NOT_READY"
        )
    
    return {"status": "ready"}


# Example: Error rate calculation
class ErrorMetrics:
    """
    Track error metrics
    
    Mathematical Metrics:
    - Error Rate: errors / total_requests
    - Availability: (total - errors) / total
    """
    
    def __init__(self):
        self.total_requests = 0
        self.errors = 0
    
    def record_request(self, is_error: bool = False):
        """Record a request"""
        self.total_requests += 1
        if is_error:
            self.errors += 1
    
    def get_error_rate(self) -> float:
        """Calculate error rate"""
        if self.total_requests == 0:
            return 0.0
        return self.errors / self.total_requests
    
    def get_availability(self) -> float:
        """Calculate availability"""
        if self.total_requests == 0:
            return 1.0
        return (self.total_requests - self.errors) / self.total_requests


# Example usage
if __name__ == "__main__":
    import uvicorn
    
    print("Production Error Handling Demo")
    print("=" * 50)
    print("\nStart server with: uvicorn error_handling:app --reload")
    print("\nTest endpoints:")
    print("  POST /api/embeddings/generate")
    print("    - Valid: {'text': 'Hello world'}")
    print("    - Invalid: {'text': ''}")
    print("    - Error: {'text': 'error test'}")
    print("\n  GET /api/health")
    print("  GET /api/ready")
    
    # uvicorn.run(app, host="0.0.0.0", port=8000)


