# Days 3-4: Transformers & Embeddings

## 🎯 Goal
Understand embeddings, transformers, and build embedding-based example retrieval to replace keyword matching

## 📚 Learning Materials (In Order)

### 1. Illustrated Transformer (Start Here!)
**Why:** Visual explanation of attention mechanism
- Read: http://jalammar.github.io/illustrated-transformer/
- Focus: Attention mechanism, encoder-decoder architecture
- Time: 1-2 hours

### 2. Embeddings Explained
**Why:** Understand what embeddings are and how they work
- Read: https://platform.openai.com/docs/guides/embeddings
- Watch: https://www.youtube.com/watch?v=5MaWmXwxFNQ (Embeddings explained visually)
- Time: 1-2 hours

### 3. Sentence Embeddings (Practical)
**Why:** Hands-on with embedding models
- Read: https://www.sbert.net/docs/usage/semantic_textual_similarity.html
- Try: OpenAI embeddings API
- Time: 1-2 hours

### 4. Vector Similarity & Cosine Similarity
**Why:** Mathematical foundation for retrieval
- Read: https://en.wikipedia.org/wiki/Cosine_similarity
- Understand: Dot product, vector norms, cosine similarity formula
- Time: 1 hour

**Total Time: 4-7 hours (spread over 2 days)**

## 🧮 Mathematical Concepts to Master

### Vectors & Vector Spaces
- **Embedding Vector**: High-dimensional representation (1536 dims for OpenAI)
- **Vector Space**: Space where similar items are close together
- **Semantic Similarity**: "table" and "data grid" are close in vector space

### Cosine Similarity
```
cos(θ) = (A · B) / (||A|| × ||B||)
```
- **Dot Product**: `A · B = Σ(Aᵢ × Bᵢ)`
- **Vector Norm**: `||A|| = √(Σ(Aᵢ²))`
- **Range**: [-1, 1] (1 = identical, 0 = orthogonal, -1 = opposite)

### Attention Mechanism (Transformers)
```
Attention(Q, K, V) = softmax(QK^T / √d_k) V
```
- **Q (Query)**: What we're looking for
- **K (Key)**: What each position offers
- **V (Value)**: Actual content at each position
- **Softmax**: Normalizes attention weights

### Matrix Operations in Attention
- **QK^T**: Query-Key similarity matrix
- **Softmax**: Converts similarities to probabilities
- **× V**: Weighted sum of values

## 💻 Hands-On Project

Build: Embedding-Based Example Retrieval System

**What you'll build:**
1. Embedding generator (OpenAI API)
2. FAISS vector database
3. Cosine similarity search
4. Hybrid retrieval (embeddings + keyword fallback)

**Files:**
- `app/embeddings/retriever.py` - Main retrieval logic
- `app/embeddings/generator.py` - Embedding generation
- `learning/day3-4/embedding_demo.py` - Learning demo

## 🎨 Product Integration

**Current System:** Keyword matching (linear algebra)
```typescript
score = 15×tag_match + 8×intent_match + 12×query_match
```

**New System:** Embedding-based (vector similarity)
```python
similarity = cosine_similarity(query_embedding, example_embedding)
```

**Benefits:**
- ✅ Semantic understanding ("table" ≈ "data grid")
- ✅ Partial matches (0.92 similarity vs 0 or 1)
- ✅ Learned representations (no manual synonyms)
- ✅ Better accuracy for complex queries

## ✅ Day 3 Checklist

- [ ] Read Illustrated Transformer
- [ ] Understand attention mechanism
- [ ] Read OpenAI embeddings guide
- [ ] Understand cosine similarity math
- [ ] Generate first embedding

## ✅ Day 4 Checklist

- [ ] Build embedding retriever
- [ ] Set up FAISS vector database
- [ ] Implement cosine similarity search
- [ ] Test on example queries
- [ ] Compare with keyword matching

## 🚀 Next Steps

After Days 3-4, you'll understand:
- How embeddings work (vector representations)
- How transformers create embeddings (attention mechanism)
- How to build semantic search (cosine similarity)
- How to replace keyword matching (embedding-based retrieval)

Then move to Day 5: LLM Usage Patterns

