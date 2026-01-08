# Integration Guide: Embedding-Based Retrieval

## 🎯 Goal
Replace keyword matching with embedding-based retrieval in PromptUI

## 📊 Current System vs New System

### Current: Keyword Matching
```typescript
// packages/core/src/ai/exampleRetrieval/table.ts
score = 15×tag_match + 8×intent_match + 12×query_match
```

**Location:** `packages/core/src/ai/exampleRetrieval/*.ts`

### New: Embedding-Based Retrieval
```python
# app/embeddings/retriever.py
similarity = cosine_similarity(query_embedding, example_embedding)
```

**Location:** `app/embeddings/retriever.py`

## 🔄 Integration Strategy

### Phase 1: Parallel Implementation (Recommended)
- Keep keyword matching as primary
- Add embedding retrieval as secondary
- Compare results
- Gradually shift to embeddings

### Phase 2: Hybrid Approach
- Use embeddings for semantic search
- Use keywords for exact matches
- Combine scores: `final_score = 0.7×embedding + 0.3×keyword`

### Phase 3: Full Migration
- Replace keyword matching with embeddings
- Keep keyword as fallback for edge cases

## 📝 Step-by-Step Integration

### Step 1: Generate Embeddings

```bash
cd /Users/unbxd/Documents/playground/workplace/promptui-ai-engine
python scripts/generate_embeddings.py
```

**What it does:**
- Loads all component examples
- Generates embeddings using OpenAI API
- Saves to `data/embeddings.json`

**Cost:** ~$0.0001 per example (1536-dim embeddings)

### Step 2: Add API Endpoint

**File:** `app/main.py`

```python
from app.embeddings.retriever import EmbeddingRetriever

@app.post("/api/embeddings/retrieve")
async def retrieve_examples(
    query: str,
    component_type: str,
    limit: int = 2
):
    retriever = EmbeddingRetriever(embeddings_path="data/embeddings.json")
    results = await retriever.find_relevant_examples(
        query, component_type, limit
    )
    return results
```

### Step 3: Update TypeScript Code

**File:** `packages/core/src/ai/exampleRetrieval/table.ts`

```typescript
// Option 1: Call Python API
async function findTableExamplesWithEmbeddings(
  query: string, 
  limit: number
): Promise<ComponentExample[]> {
  const response = await fetch('http://localhost:8000/api/embeddings/retrieve', {
    method: 'POST',
    body: JSON.stringify({ query, component_type: 'table', limit })
  });
  const results = await response.json();
  // Map embedding results to ComponentExample[]
  return results;
}

// Option 2: Hybrid (recommended)
async function findTableExamplesHybrid(
  query: string,
  limit: number
): Promise<ComponentExample[]> {
  // Get both results
  const [embeddingResults, keywordResults] = await Promise.all([
    findTableExamplesWithEmbeddings(query, limit),
    findTableExamples(query, limit)  // Current keyword method
  ]);
  
  // Combine and rank
  return combineResults(embeddingResults, keywordResults);
}
```

### Step 4: Test & Compare

**Test queries:**
- "create table" → Should match "table" examples
- "make data grid" → Should match "table" examples (semantic!)
- "sortable table" → Should prioritize sortable examples

**Compare:**
- Keyword: Exact matches only
- Embedding: Semantic matches (better!)

## 🧮 Mathematical Comparison

### Keyword Scoring
```
score = 15×tag_match + 8×intent_match + 12×query_match
```
- **Type:** Linear combination
- **Features:** Binary (0 or 1)
- **Weights:** Fixed (hand-tuned)

### Embedding Similarity
```
similarity = (Q·E) / (||Q|| × ||E||)
```
- **Type:** Cosine similarity
- **Features:** Continuous (0.0 to 1.0)
- **Weights:** Learned (from neural network)

## ✅ Benefits of Embeddings

1. **Semantic Understanding**
   - "table" ≈ "data grid" (automatically!)
   - No manual synonym lists needed

2. **Partial Matches**
   - Similarity: 0.92 (not just 0 or 1)
   - Better ranking

3. **Learned Representations**
   - Weights learned from data
   - Adapts to patterns

4. **Scalability**
   - Works for any text
   - No feature engineering needed

## 🚀 Next Steps

1. **Generate embeddings** for all examples
2. **Add API endpoint** for embedding retrieval
3. **Test** on sample queries
4. **Compare** with keyword matching
5. **Integrate** into existing code
6. **Monitor** performance and accuracy

## 📚 References

- **Embedding Retriever:** `app/embeddings/retriever.py`
- **Embedding Generator:** `app/embeddings/generator.py`
- **Demo:** `learning/day3-4/embedding_demo.py`
- **Comparison:** `learning/day3-4/comparison_demo.py`

