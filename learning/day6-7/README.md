# Days 6-7: RAG Fundamentals

## 🎯 Goal
Build a RAG (Retrieval-Augmented Generation) system for component examples using vector databases

## 📚 Learning Materials (In Order)

### 1. RAG Explained Clearly
**Why:** Understand the core concept
- Read: https://www.pinecone.io/learn/retrieval-augmented-generation/
- Watch: https://www.youtube.com/watch?v=T-D1OfcDW1M (RAG explained)
- Focus: How RAG combines retrieval + generation
- Time: 1-2 hours

### 2. Vector Databases: FAISS
**Why:** Fast similarity search
- Read: https://github.com/facebookresearch/faiss/wiki
- Understand: L2 distance, inner product, approximate search
- Time: 1-2 hours

### 3. LangChain RAG Docs
**Why:** Practical implementation
- Read: https://python.langchain.com/docs/use_cases/question_answering/
- Focus: Vector stores, retrieval, chains
- Time: 1-2 hours

### 4. Chunking Strategies
**Why:** Optimal text splitting for retrieval
- Read: https://www.pinecone.io/learn/chunking-strategies/
- Understand: Fixed-size, semantic, recursive chunking
- Time: 1 hour

**Total Time: 4-7 hours (spread over 2 days)**

## 🧮 Mathematical Concepts to Master

### Vector Retrieval
- **Cosine Similarity**: `cos(θ) = (A·B) / (||A|| × ||B||)`
- **Euclidean Distance**: `d = ||A - B|| = √(Σ(Aᵢ - Bᵢ)²)`
- **Inner Product**: `A·B = Σ(Aᵢ × Bᵢ)` (for normalized vectors = cosine)

### FAISS Index Types
- **IndexFlatL2**: Exact L2 distance search (O(n))
- **IndexFlatIP**: Exact inner product (cosine for normalized)
- **IndexIVFFlat**: Approximate search (faster, O(log n))
- **IndexHNSW**: Hierarchical Navigable Small World (very fast)

### Chunking Mathematics
- **Optimal Chunk Size**: Balance between context and precision
- **Overlap**: Prevent information loss at boundaries
- **Semantic Chunking**: Split at semantic boundaries (sentences, paragraphs)

### Retrieval Metrics
- **Precision**: Relevant results / Total results
- **Recall**: Relevant results found / Total relevant
- **F1 Score**: 2 × (Precision × Recall) / (Precision + Recall)

## 💻 Hands-On Project

**What you'll build:**
1. RAG system for component examples
2. FAISS vector database
3. Semantic search with embeddings
4. Chunking strategy for examples
5. Retrieval evaluation

**Files:**
- `app/rag/system.py` - Main RAG system
- `app/rag/chunker.py` - Text chunking strategies
- `learning/day6-7/rag_demo.py` - RAG demonstration
- `learning/day6-7/faiss_demo.py` - FAISS operations

## 🎨 Product Integration

**Current System:** Keyword matching
```typescript
// packages/core/src/ai/exampleRetrieval/table.ts
score = 15×tag_match + 8×intent_match + 12×query_match
```

**New System:** RAG with embeddings
```python
# app/rag/system.py
query_embedding = generate_embedding(user_query)
similar_examples = faiss_index.search(query_embedding, k=3)
context = format_examples(similar_examples)
enhanced_prompt = system_prompt + context + user_query
```

**Benefits:**
- ✅ Semantic understanding
- ✅ Context-aware retrieval
- ✅ Better example matching
- ✅ Scalable to thousands of examples

## ✅ Day 6 Checklist

- [ ] Read RAG fundamentals
- [ ] Understand vector databases (FAISS)
- [ ] Learn chunking strategies
- [ ] Build basic RAG system
- [ ] Test on sample queries

## ✅ Day 7 Checklist

- [ ] Implement FAISS index
- [ ] Add chunking for examples
- [ ] Build retrieval pipeline
- [ ] Evaluate retrieval quality
- [ ] Integrate with existing system

## 🚀 Next Steps

After Days 6-7, you'll understand:
- How RAG works (retrieval + generation)
- How to build vector databases (FAISS)
- How to optimize retrieval (chunking, indexing)
- How to evaluate RAG systems

Then move to Days 8-10: Core Project Build

