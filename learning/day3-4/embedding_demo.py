"""
Days 3-4: Embeddings Demo - Understanding Vector Representations

Mathematical Concepts:
- Vectors: High-dimensional representations (1536 dims for OpenAI)
- Cosine Similarity: cos(θ) = (A·B) / (||A|| × ||B||)
- Dot Product: A·B = Σ(Aᵢ × Bᵢ)
- Vector Norm: ||A|| = √(Σ(Aᵢ²))
"""

import numpy as np
from typing import List, Tuple, Dict


def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """
    Compute cosine similarity between two vectors
    
    Mathematical Formula:
    cos(θ) = (A · B) / (||A|| × ||B||)
    
    Where:
    - A · B = dot product = Σ(Aᵢ × Bᵢ)
    - ||A|| = vector norm = √(Σ(Aᵢ²))
    - Result: [-1, 1] where 1 = identical, 0 = orthogonal, -1 = opposite
    
    Args:
        vec1: First vector (numpy array)
        vec2: Second vector (numpy array)
    
    Returns:
        Cosine similarity score (float between -1 and 1)
    """
    # Dot product: A · B = Σ(Aᵢ × Bᵢ)
    dot_product = np.dot(vec1, vec2)
    
    # Vector norms: ||A|| = √(Σ(Aᵢ²))
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    
    # Avoid division by zero
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    # Cosine similarity
    similarity = dot_product / (norm1 * norm2)
    return float(similarity)


def euclidean_distance(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """
    Compute Euclidean distance between two vectors
    
    Mathematical Formula:
    d = ||A - B|| = √(Σ(Aᵢ - Bᵢ)²)
    
    Why cosine similarity is better for embeddings:
    - Cosine: Measures angle (direction) - good for semantic similarity
    - Euclidean: Measures distance (magnitude) - affected by vector length
    
    Example:
    - "create table" embedding: [0.1, 0.2, ...]
    - "make table" embedding: [0.2, 0.4, ...] (2x magnitude, same direction)
    - Cosine similarity: 1.0 (identical direction)
    - Euclidean distance: large (different magnitudes)
    """
    return float(np.linalg.norm(vec1 - vec2))


def find_most_similar(
    query_embedding: np.ndarray,
    example_embeddings: Dict[str, np.ndarray],
    top_k: int = 5
) -> List[Tuple[str, float]]:
    """
    Find most similar examples using cosine similarity
    
    Mathematical Process:
    1. Compute cosine similarity for each example
    2. Sort by similarity (descending)
    3. Return top_k results
    
    This is the CORE of embedding-based retrieval!
    
    Args:
        query_embedding: Query vector
        example_embeddings: Dictionary of {example_id: embedding_vector}
        top_k: Number of results to return
    
    Returns:
        List of (example_id, similarity_score) tuples, sorted by similarity
    """
    similarities = []
    
    for example_id, example_embedding in example_embeddings.items():
        similarity = cosine_similarity(query_embedding, example_embedding)
        similarities.append((example_id, similarity))
    
    # Sort by similarity (descending)
    similarities.sort(key=lambda x: x[1], reverse=True)
    
    return similarities[:top_k]


def demonstrate_embeddings():
    """
    Demonstrate how embeddings work with simple examples
    """
    print("=" * 60)
    print("Embeddings Demo - Understanding Vector Representations")
    print("=" * 60)
    print()
    
    # Simulate embeddings (in reality, these come from OpenAI/transformer models)
    # For demo, we'll use simple 3D vectors (real embeddings are 1536D)
    
    print("📊 Example Embeddings (3D for visualization, real = 1536D)")
    print("-" * 60)
    
    # Similar queries should have similar embeddings
    embeddings = {
        "create table": np.array([0.8, 0.6, 0.4]),
        "make table": np.array([0.75, 0.65, 0.45]),  # Similar to "create table"
        "data grid": np.array([0.7, 0.7, 0.5]),      # Similar (semantic)
        "build dashboard": np.array([0.3, 0.2, 0.9]), # Different (different intent)
        "table with sorting": np.array([0.85, 0.5, 0.3]), # Related to "create table"
    }
    
    for query, embedding in embeddings.items():
        print(f"{query:20s}: {embedding}")
    print()
    
    # Test similarity
    print("🔍 Similarity Analysis")
    print("-" * 60)
    
    query = "create table"
    query_embedding = embeddings[query]
    
    print(f"Query: '{query}'")
    print(f"Embedding: {query_embedding}")
    print()
    
    print("Similarity Scores (Cosine Similarity):")
    print("-" * 60)
    
    for example_id, example_embedding in embeddings.items():
        if example_id == query:
            continue
        
        sim = cosine_similarity(query_embedding, example_embedding)
        print(f"  {query:20s} vs {example_id:20s}: {sim:.4f}")
    
    print()
    
    # Find most similar
    print("🎯 Top 3 Most Similar Examples:")
    print("-" * 60)
    
    most_similar = find_most_similar(query_embedding, embeddings, top_k=3)
    
    for i, (example_id, similarity) in enumerate(most_similar, 1):
        print(f"{i}. {example_id:20s}: {similarity:.4f}")
    
    print()
    
    # Demonstrate why cosine > euclidean for embeddings
    print("📐 Cosine Similarity vs Euclidean Distance")
    print("-" * 60)
    
    vec1 = np.array([0.8, 0.6, 0.4])
    vec2 = np.array([1.6, 1.2, 0.8])  # 2x magnitude, same direction
    
    cos_sim = cosine_similarity(vec1, vec2)
    euc_dist = euclidean_distance(vec1, vec2)
    
    print(f"Vector 1: {vec1}")
    print(f"Vector 2: {vec2} (2x magnitude, same direction)")
    print()
    print(f"Cosine Similarity: {cos_sim:.4f} (≈ 1.0 = identical direction)")
    print(f"Euclidean Distance: {euc_dist:.4f} (large = different magnitudes)")
    print()
    print("✅ Cosine similarity is better for embeddings because")
    print("   it measures semantic similarity (direction), not magnitude!")
    
    print()
    print("=" * 60)
    print("Key Takeaways:")
    print("=" * 60)
    print("1. Embeddings = vectors in high-dimensional space (1536D)")
    print("2. Similar meaning → Similar vectors → High cosine similarity")
    print("3. Cosine similarity measures direction (semantic), not magnitude")
    print("4. This is how semantic search works!")
    print("=" * 60)


if __name__ == "__main__":
    demonstrate_embeddings()

