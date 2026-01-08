# Mathematical Foundation of Keyword Scoring System

## 📊 Current System Analysis

### What We Have (Keyword-Based Scoring)

**Location:** `packages/core/src/ai/exampleRetrieval/table.ts` (and similar files)

**Mathematical Form:**
```
score = 15×tag_match + 8×intent_match + 12×query_match + 25×feature_boost
```

### Mathematical Breakdown

#### 1. **Linear Combination (Weighted Sum)**

**Current Code:**
```typescript
score += 15;  // Tag match
score += 8;   // Intent match  
score += 12;  // User query match
score += 25;  // Feature boost
```

**Mathematical Representation:**
```
score = w₁×f₁ + w₂×f₂ + w₃×f₃ + w₄×f₄
```

Where:
- `w₁ = 15` (tag weight)
- `w₂ = 8` (intent weight)
- `w₃ = 12` (query weight)
- `w₄ = 25` (feature boost weight)
- `fᵢ ∈ {0, 1}` (binary features: match or no match)

**This is Linear Algebra!**
- Weight vector: `W = [15, 8, 12, 25]`
- Feature vector: `F = [tag_match, intent_match, query_match, feature_boost]`
- Score: `score = W · F` (dot product)

#### 2. **Vector Space Model**

**Current Approach:**
- Each example has features: `[tag_match, intent_match, query_match, feature_boost]`
- Query is expanded with synonyms: `expandQueryWithSynonyms(query)`
- Scoring is a **linear transformation** in feature space

**Mathematical:**
```
Example vector: E = [tag_match, intent_match, query_match, feature_boost]
Query vector:   Q = [tag_query, intent_query, query_query, feature_query]
Score:          S = W · E  (where W is learned/defined weights)
```

#### 3. **Why This Works**

**Advantages:**
- ✅ Fast (O(n) where n = number of features)
- ✅ Interpretable (can see why example scored high)
- ✅ Deterministic (same query → same score)

**Limitations:**
- ❌ Fixed weights (hand-tuned, not learned)
- ❌ Binary features (match/no match, no partial matches)
- ❌ No semantic understanding ("table" ≠ "data grid" without synonyms)
- ❌ Can't learn complex patterns (e.g., "if tag AND intent match, boost more")

### 4. **Connection to Neural Networks**

**Current System (Linear):**
```
score = W · F
```

**Neural Network (Non-linear):**
```
score = σ(W₂ · σ(W₁ · F + b₁) + b₂)
```

**Key Differences:**
- Current: Single linear layer
- Neural: Multiple layers with non-linear activation
- Current: Fixed weights
- Neural: Learned weights from data

## 🚀 How Embeddings Will Improve This

### Current: Keyword Matching
```
Query: "create table with sorting"
Example tags: ["table", "sortable"]
Match: "table" ✓, "sorting" → "sortable" ✓ (via synonyms)
Score: 15 + 25 = 40
```

### Future: Embedding-Based (Days 3-4)
```
Query embedding: [0.1, 0.3, -0.2, ..., 0.5]  (1536 dimensions)
Example embedding: [0.2, 0.25, -0.15, ..., 0.48]

Similarity = cosine_similarity(query_embedding, example_embedding)
           = (Q · E) / (||Q|| × ||E||)
           = 0.92  (high similarity!)
```

**Advantages:**
- ✅ Semantic understanding ("table" ≈ "data grid" automatically)
- ✅ Partial matches (0.92 similarity, not just 0 or 1)
- ✅ Learned representations (embeddings capture meaning)
- ✅ No manual synonym lists needed

## 📐 Mathematical Concepts Used

### 1. **Dot Product (Inner Product)**
```
A · B = Σ(Aᵢ × Bᵢ)
```
- Used in: Weighted scoring, cosine similarity

### 2. **Vector Norm (Magnitude)**
```
||A|| = √(Σ(Aᵢ²))
```
- Used in: Cosine similarity normalization

### 3. **Cosine Similarity**
```
cos(θ) = (A · B) / (||A|| × ||B||)
```
- Used in: Embedding-based retrieval (Days 3-4)

### 4. **Linear Transformation**
```
y = W · x + b
```
- Used in: Current scoring, neural network layers

## 🎯 Next Steps (Days 3-4)

1. **Learn Embeddings:**
   - What are embeddings? (vector representations)
   - How are they created? (neural networks)
   - How to use them? (cosine similarity)

2. **Build Embedding Retriever:**
   - Generate embeddings for all examples
   - Store in vector database (FAISS)
   - Query using cosine similarity

3. **Replace Keyword Matching:**
   - Keep keyword matching as fallback
   - Use embeddings as primary method
   - Hybrid approach: embeddings + keyword boost

## 📚 References

- **Current System:** `packages/core/src/ai/exampleRetrieval/*.ts`
- **Neural Network:** `learning/day1-2/ml_fundamentals.py`
- **Next:** `learning/day3-4/` (Transformers & Embeddings)

