"""
Days 6-7: FAISS Demo - Understanding Vector Database Operations

Mathematical Concepts:
- L2 distance (Euclidean)
- Inner product (cosine similarity for normalized vectors)
- Approximate nearest neighbor search
"""

import numpy as np
from typing import List, Tuple

# Try to import FAISS, but provide fallback if not available
try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    print("⚠️  FAISS not available. Install with: pip install faiss-cpu")
    print("   This demo will show the concepts without FAISS.")


def euclidean_distance(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """
    Euclidean (L2) distance
    
    Mathematical: d = ||A - B|| = √(Σ(Aᵢ - Bᵢ)²)
    """
    return float(np.linalg.norm(vec1 - vec2))


def inner_product(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """
    Inner product (dot product)
    
    Mathematical: A·B = Σ(Aᵢ × Bᵢ)
    For normalized vectors, inner product = cosine similarity
    """
    return float(np.dot(vec1, vec2))


def demonstrate_faiss_concepts():
    """
    Demonstrate FAISS concepts (even without FAISS installed)
    """
    print("=" * 60)
    print("FAISS Vector Database Concepts")
    print("=" * 60)
    print()
    
    # Create sample vectors (4-dimensional for demo, real = 1536)
    dimension = 4
    num_vectors = 5
    
    vectors = np.random.rand(num_vectors, dimension).astype('float32')
    vector_ids = [f"example-{i}" for i in range(num_vectors)]
    
    print("📊 Sample Vectors:")
    print("-" * 60)
    for i, vec in enumerate(vectors):
        print(f"{vector_ids[i]:15s}: {vec}")
    print()
    
    # Query vector
    query = np.random.rand(dimension).astype('float32')
    print(f"🔍 Query Vector: {query}")
    print()
    
    # Brute force search (what FAISS optimizes)
    print("🔎 Brute Force Search (O(n) - what FAISS optimizes):")
    print("-" * 60)
    
    # L2 distance search
    l2_distances = []
    for i, vec in enumerate(vectors):
        dist = euclidean_distance(query, vec)
        l2_distances.append((vector_ids[i], dist))
    
    l2_distances.sort(key=lambda x: x[1])
    print("\nL2 Distance Results (sorted):")
    for i, (vec_id, dist) in enumerate(l2_distances[:3], 1):
        print(f"  {i}. {vec_id:15s}: {dist:.4f}")
    
    # Inner product search (for normalized vectors = cosine similarity)
    print("\nInner Product Results (sorted, descending):")
    ip_results = []
    for i, vec in enumerate(vectors):
        # Normalize for cosine similarity
        vec_norm = vec / np.linalg.norm(vec)
        query_norm = query / np.linalg.norm(query)
        ip = inner_product(query_norm, vec_norm)
        ip_results.append((vector_ids[i], ip))
    
    ip_results.sort(key=lambda x: x[1], reverse=True)
    for i, (vec_id, ip) in enumerate(ip_results[:3], 1):
        print(f"  {i}. {vec_id:15s}: {ip:.4f} (cosine similarity)")
    
    print()
    
    # FAISS index types (conceptual)
    print("📚 FAISS Index Types:")
    print("-" * 60)
    print("1. IndexFlatL2: Exact L2 distance (O(n), slow but accurate)")
    print("2. IndexFlatIP: Exact inner product (O(n), for normalized = cosine)")
    print("3. IndexIVFFlat: Approximate search (O(log n), faster)")
    print("4. IndexHNSW: Hierarchical search (very fast, O(log n))")
    print()
    
    if FAISS_AVAILABLE:
        print("✅ FAISS Available - Building Index:")
        print("-" * 60)
        
        # Normalize vectors for cosine similarity
        faiss.normalize_L2(vectors)
        faiss.normalize_L2(query.reshape(1, -1))
        
        # Build index (Inner Product for cosine similarity)
        index = faiss.IndexFlatIP(dimension)
        index.add(vectors)
        
        print(f"Index size: {index.ntotal} vectors")
        
        # Search
        k = 3
        similarities, indices = index.search(query.reshape(1, -1), k)
        
        print(f"\nTop {k} Results (FAISS):")
        for i, (sim, idx) in enumerate(zip(similarities[0], indices[0]), 1):
            print(f"  {i}. {vector_ids[idx]:15s}: {sim:.4f}")
    else:
        print("⚠️  FAISS not installed - showing concepts only")
        print("   Install with: pip install faiss-cpu")
        print("   Then rerun to see actual FAISS operations")
    
    print()
    print("=" * 60)
    print("Key Takeaways:")
    print("=" * 60)
    print("1. FAISS = Fast vector similarity search")
    print("2. L2 distance = Euclidean distance")
    print("3. Inner Product (normalized) = Cosine similarity")
    print("4. Approximate search = Faster but slightly less accurate")
    print("5. Your RAG system will use FAISS for fast retrieval")
    print("=" * 60)


if __name__ == "__main__":
    demonstrate_faiss_concepts()

