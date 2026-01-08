"""
Days 3-4: Comparison Demo - Keyword vs Embedding Retrieval

This demonstrates the difference between:
1. Keyword matching (current system)
2. Embedding-based retrieval (new system)
"""

import numpy as np
from typing import List, Dict


def keyword_scoring(query: str, example: Dict) -> float:
    """
    Current keyword-based scoring system
    
    Mathematical: Linear combination
    score = 15×tag_match + 8×intent_match + 12×query_match
    
    Limitations:
    - Binary features (match/no match)
    - Fixed weights (hand-tuned)
    - No semantic understanding
    """
    score = 0.0
    query_lower = query.lower()
    
    # Tag matches (weight: 15)
    for tag in example.get("tags", []):
        if tag.lower() in query_lower:
            score += 15
    
    # Intent matches (weight: 8)
    intent = example.get("intent", "").lower()
    intent_words = [w for w in intent.split() if len(w) > 3]
    for word in intent_words:
        if word in query_lower:
            score += 8
    
    # User query matches (weight: 12)
    user_query = example.get("userQuery", "").lower()
    query_words = [w for w in user_query.split() if len(w) > 2]
    for word in query_words:
        if word in query_lower:
            score += 12
    
    return score


def embedding_similarity(query_embedding: np.ndarray, example_embedding: np.ndarray) -> float:
    """
    Embedding-based similarity
    
    Mathematical: Cosine similarity
    cos(θ) = (A·B) / (||A|| × ||B||)
    
    Advantages:
    - Semantic understanding
    - Partial matches (0.92 similarity, not just 0 or 1)
    - Learned representations
    """
    # Dot product
    dot_product = np.dot(query_embedding, example_embedding)
    
    # Norms
    norm1 = np.linalg.norm(query_embedding)
    norm2 = np.linalg.norm(example_embedding)
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    # Cosine similarity
    return dot_product / (norm1 * norm2)


def demonstrate_comparison():
    """
    Compare keyword matching vs embedding retrieval
    """
    print("=" * 60)
    print("Keyword Matching vs Embedding Retrieval")
    print("=" * 60)
    print()
    
    # Example data
    examples = [
        {
            "id": "table-1",
            "tags": ["table", "sortable"],
            "intent": "Create a sortable data table",
            "userQuery": "create table with sorting",
            "explanation": "A table with sortable columns"
        },
        {
            "id": "table-2",
            "tags": ["table", "basic"],
            "intent": "Create a simple data table",
            "userQuery": "create table",
            "explanation": "A basic table component"
        },
        {
            "id": "grid-1",
            "tags": ["data-grid", "sortable"],
            "intent": "Create a sortable data grid",
            "userQuery": "create data grid with sorting",
            "explanation": "A data grid with sortable columns"
        }
    ]
    
    # Test queries
    test_queries = [
        "create table with sorting",
        "make sortable data grid",
        "table that can be sorted"
    ]
    
    # Simulated embeddings (in reality, from OpenAI)
    # Similar queries should have similar embeddings
    embeddings = {
        "create table with sorting": np.array([0.8, 0.6, 0.4, 0.3]),
        "make sortable data grid": np.array([0.75, 0.65, 0.45, 0.35]),  # Similar
        "table that can be sorted": np.array([0.82, 0.58, 0.42, 0.28]),  # Similar
        "table-1": np.array([0.85, 0.55, 0.35, 0.25]),  # Best match
        "table-2": np.array([0.5, 0.3, 0.2, 0.1]),      # Less similar
        "grid-1": np.array([0.78, 0.62, 0.38, 0.32]),    # Good match
    }
    
    for query in test_queries:
        print(f"🔍 Query: '{query}'")
        print("-" * 60)
        
        # Keyword matching
        print("\n📊 Keyword Matching Results:")
        keyword_scores = []
        for example in examples:
            score = keyword_scoring(query, example)
            keyword_scores.append((example["id"], score))
        
        keyword_scores.sort(key=lambda x: x[1], reverse=True)
        for i, (example_id, score) in enumerate(keyword_scores[:3], 1):
            print(f"  {i}. {example_id:15s}: {score:.1f}")
        
        # Embedding retrieval
        print("\n🧠 Embedding Retrieval Results:")
        if query in embeddings:
            query_emb = embeddings[query]
            embedding_scores = []
            
            for example in examples:
                example_id = example["id"]
                if example_id in embeddings:
                    example_emb = embeddings[example_id]
                    similarity = embedding_similarity(query_emb, example_emb)
                    embedding_scores.append((example_id, similarity))
            
            embedding_scores.sort(key=lambda x: x[1], reverse=True)
            for i, (example_id, similarity) in enumerate(embedding_scores[:3], 1):
                print(f"  {i}. {example_id:15s}: {similarity:.4f}")
        
        print()
        print("Key Differences:")
        print("  • Keyword: Binary matches (0 or score)")
        print("  • Embedding: Continuous similarity (0.0 to 1.0)")
        print("  • Keyword: 'data grid' ≠ 'table' (no match)")
        print("  • Embedding: 'data grid' ≈ 'table' (semantic similarity)")
        print()
        print("=" * 60)
        print()


if __name__ == "__main__":
    demonstrate_comparison()

