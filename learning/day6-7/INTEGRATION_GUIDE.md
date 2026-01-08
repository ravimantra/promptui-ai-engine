# RAG Integration Guide

## 🎯 Goal
Integrate RAG system into PromptUI for better example retrieval

## 📊 Current vs RAG System

### Current: Keyword Matching
```typescript
// packages/core/src/ai/exampleRetrieval/table.ts
score = 15×tag_match + 8×intent_match + 12×query_match
```

**Limitations:**
- Binary features (match/no match)
- No semantic understanding
- Fixed weights

### New: RAG with Embeddings
```python
# app/rag/system.py
query_embedding = generate_embedding(user_query)
similar_examples = faiss_index.search(query_embedding, k=3)
context = format_examples(similar_examples)
```

**Benefits:**
- Semantic understanding
- Continuous similarity scores
- Learned representations

## 🔄 Integration Strategy

### Phase 1: Parallel Implementation
- Keep keyword matching as primary
- Add RAG as secondary/experimental
- Compare results
- Gradually shift to RAG

### Phase 2: Hybrid Approach
- Use RAG for semantic search
- Use keywords for exact matches
- Combine: `final_score = 0.7×rag_similarity + 0.3×keyword_score`

### Phase 3: Full Migration
- Replace keyword matching with RAG
- Keep keywords as fallback

## 📝 Step-by-Step Integration

### Step 1: Build RAG Index

```python
# scripts/build_rag_index.py
from app.rag.system import ComponentRAG
from app.embeddings.generator import EmbeddingGenerator

# Load all examples
examples = load_all_examples()  # From your TypeScript examples

# Build RAG index
rag = ComponentRAG()
rag.build_index(examples)

# Save index
rag.save_index("data/rag_index.faiss")
```

### Step 2: Add API Endpoint

**File:** `app/main.py`

```python
from app.rag.system import ComponentRAG

rag_system = ComponentRAG()
rag_system.load_index("data/rag_index.faiss")

@app.post("/api/rag/retrieve")
async def retrieve_with_rag(
    query: str,
    component_type: str,
    k: int = 3
):
    results = await rag_system.retrieve_context(
        query, component_type, k
    )
    return results
```

### Step 3: Update TypeScript Code

**File:** `packages/core/src/ai/exampleRetrieval/table.ts`

```typescript
// Option 1: Call RAG API
async function findTableExamplesWithRAG(
  query: string, 
  limit: number
): Promise<ComponentExample[]> {
  const response = await fetch('http://localhost:8000/api/rag/retrieve', {
    method: 'POST',
    body: JSON.stringify({ 
      query, 
      component_type: 'table', 
      k: limit 
    })
  });
  const results = await response.json();
  // Map RAG results to ComponentExample[]
  return results.examples.map(r => r.metadata);
}

// Option 2: Hybrid (recommended)
async function findTableExamplesHybrid(
  query: string,
  limit: number
): Promise<ComponentExample[]> {
  const [ragResults, keywordResults] = await Promise.all([
    findTableExamplesWithRAG(query, limit),
    findTableExamples(query, limit)  // Current keyword method
  ]);
  
  // Combine and rank
  return combineResults(ragResults, keywordResults);
}
```

### Step 4: Update System Prompt

**File:** `packages/core/src/ai/prompts/index.ts`

```typescript
export const generateSystemPrompt = async (userMessage?: string): Promise<string> => {
  // ... existing code ...
  
  // Get RAG context if available
  let ragContext = '';
  if (userMessage) {
    try {
      const ragResults = await fetchRAGContext(userMessage);
      ragContext = formatRAGContext(ragResults);
    } catch (error) {
      // Fallback to keyword matching
      ragContext = formatExamplesForPrompt(findRelevantExamples(userMessage));
    }
  }
  
  return `${basePrompt}
  
${schemaDoc}

${ragContext}

Now, help the user create their component!`;
};
```

## 🧮 Mathematical Comparison

### Keyword Scoring
```
score = 15×tag_match + 8×intent_match + 12×query_match
```
- **Type:** Linear combination
- **Features:** Binary (0 or 1)
- **Complexity:** O(n) where n = number of examples

### RAG Retrieval
```
similarity = cosine_similarity(query_embedding, example_embedding)
```
- **Type:** Vector similarity
- **Features:** Continuous (0.0 to 1.0)
- **Complexity:** O(log n) with FAISS (approximate)

## ✅ Benefits of RAG

1. **Semantic Understanding**
   - "table" ≈ "data grid" (automatically!)
   - No manual synonym lists

2. **Better Ranking**
   - Continuous similarity scores
   - More nuanced matching

3. **Scalability**
   - Works for thousands of examples
   - Fast with FAISS

4. **Context-Aware**
   - Retrieves relevant examples
   - Improves generation quality

## 🚀 Next Steps

1. **Build RAG index** for all examples
2. **Add API endpoint** for RAG retrieval
3. **Test** on sample queries
4. **Compare** with keyword matching
5. **Integrate** into existing code
6. **Monitor** performance and accuracy

## 📚 References

- **RAG System:** `app/rag/system.py`
- **Chunker:** `app/rag/chunker.py`
- **Demo:** `learning/day6-7/rag_demo.py`
- **FAISS Demo:** `learning/day6-7/faiss_demo.py`

