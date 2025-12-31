# PromptUI AI Engine

Python FastAPI service providing AI-powered features for PromptUI:
- **Embedding-based example retrieval** (semantic search)
- **RAG system** (Retrieval-Augmented Generation)
- **Evaluation framework** (quality metrics)

## Setup

1. **Create virtual environment:**
```bash
python3 -m venv venv
source venv/bin/activate  # or `venv\Scripts\activate` on Windows
```

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **Set environment variables:**
```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

4. **Run the service:**
```bash
python -m app.main
# Or: uvicorn app.main:app --reload --port 8000
```

## API Endpoints

- `GET /health` - Health check
- `POST /api/embeddings/retrieve` - Semantic search for examples
- `POST /api/embeddings/generate` - Generate embedding vector
- `POST /api/rag/retrieve` - RAG-based context retrieval
- `POST /api/evaluation/evaluate` - Evaluate component quality

## Integration with TypeScript

The TypeScript Next.js app calls this Python service via HTTP:

```typescript
const response = await fetch('http://localhost:8000/api/rag/retrieve', {
  method: 'POST',
  body: JSON.stringify({ query, component_type: 'table', limit: 2 })
});
```

## Development

- **Port**: 8000 (default)
- **Hot reload**: `uvicorn app.main:app --reload`
- **API docs**: http://localhost:8000/docs (Swagger UI)

