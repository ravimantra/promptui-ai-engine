"""
Days 6-7: RAG Demo - Understanding Retrieval-Augmented Generation

Mathematical Concepts:
- Vector retrieval (cosine similarity)
- Context augmentation
- RAG pipeline: Retrieve → Augment → Generate
"""

import numpy as np
from typing import List, Dict, Tuple


def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """
    Compute cosine similarity
    
    Mathematical: cos(θ) = (A·B) / (||A|| × ||B||)
    """
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    return dot_product / (norm1 * norm2)


def retrieve_relevant_context(
    query_embedding: np.ndarray,
    example_embeddings: Dict[str, np.ndarray],
    k: int = 3
) -> List[Tuple[str, float]]:
    """
    Retrieve k most relevant examples using vector similarity
    
    Mathematical Process:
    1. Compute cosine similarity for each example
    2. Sort by similarity (descending)
    3. Return top k
    
    Args:
        query_embedding: Query vector
        example_embeddings: Dictionary of {example_id: embedding}
        k: Number of results
    
    Returns:
        List of (example_id, similarity_score) tuples
    """
    similarities = []
    
    for example_id, example_embedding in example_embeddings.items():
        similarity = cosine_similarity(query_embedding, example_embedding)
        similarities.append((example_id, similarity))
    
    # Sort by similarity (descending)
    similarities.sort(key=lambda x: x[1], reverse=True)
    
    return similarities[:k]


def augment_prompt_with_context(
    base_prompt: str,
    retrieved_examples: List[Tuple[str, float]],
    example_data: Dict[str, Dict]
) -> str:
    """
    Augment prompt with retrieved context
    
    RAG Process:
    1. Retrieve relevant examples (vector search)
    2. Format examples as context
    3. Add context to prompt
    4. Generate with enhanced context
    
    Args:
        base_prompt: Original system prompt
        retrieved_examples: Retrieved examples with similarity scores
        example_data: Full example data (for formatting)
    
    Returns:
        Augmented prompt with context
    """
    context_section = "\n\n## Relevant Examples (Retrieved via RAG):\n\n"
    
    for i, (example_id, similarity) in enumerate(retrieved_examples, 1):
        example = example_data.get(example_id, {})
        
        context_section += f"### Example {i} (Similarity: {similarity:.2%})\n"
        context_section += f"**Tags**: {', '.join(example.get('tags', []))}\n"
        context_section += f"**Intent**: {example.get('intent', '')}\n"
        context_section += f"**Query**: {example.get('userQuery', '')}\n"
        context_section += f"**Config**: {str(example.get('config', {}))[:200]}...\n\n"
    
    return base_prompt + context_section


def demonstrate_rag():
    """
    Demonstrate RAG pipeline
    """
    print("=" * 60)
    print("RAG (Retrieval-Augmented Generation) Demo")
    print("=" * 60)
    print()
    
    # Simulated embeddings (in reality, from OpenAI)
    embeddings = {
        "table-1": np.array([0.8, 0.6, 0.4, 0.3]),
        "table-2": np.array([0.7, 0.5, 0.3, 0.2]),
        "table-3": np.array([0.6, 0.4, 0.2, 0.1]),
        "modal-1": np.array([0.3, 0.2, 0.9, 0.8]),
        "input-1": np.array([0.2, 0.1, 0.8, 0.7]),
    }
    
    # Example data
    example_data = {
        "table-1": {
            "tags": ["table", "sortable", "server-side"],
            "intent": "Create a sortable data table with server-side pagination",
            "userQuery": "create table with sorting and server-side pagination",
            "config": {"component": "table", "props": {"sortable": True, "serverSide": True}}
        },
        "table-2": {
            "tags": ["table", "basic"],
            "intent": "Create a simple data table",
            "userQuery": "create table",
            "config": {"component": "table", "props": {}}
        },
        "table-3": {
            "tags": ["table", "filterable"],
            "intent": "Create a table with filtering",
            "userQuery": "create table with filters",
            "config": {"component": "table", "props": {"filterable": True}}
        },
        "modal-1": {
            "tags": ["modal", "confirmation"],
            "intent": "Create a confirmation modal",
            "userQuery": "create confirmation modal",
            "config": {"component": "modal", "props": {"type": "confirmation"}}
        },
        "input-1": {
            "tags": ["input", "email"],
            "intent": "Create an email input field",
            "userQuery": "create email input",
            "config": {"component": "input", "props": {"type": "email"}}
        },
    }
    
    # Base system prompt
    base_prompt = """
You are PromptUI, an AI assistant that generates UI component configurations.

## Instructions:
- Generate valid JSON configurations
- Follow best practices
- Use examples as reference
"""
    
    # Test queries
    test_queries = [
        ("create sortable table", np.array([0.85, 0.55, 0.35, 0.25])),
        ("make a table", np.array([0.75, 0.5, 0.3, 0.2])),
    ]
    
    for query_text, query_embedding in test_queries:
        print(f"🔍 Query: '{query_text}'")
        print("-" * 60)
        
        # Step 1: Retrieve relevant examples (RAG retrieval)
        print("\n📊 Step 1: Retrieve Relevant Examples")
        retrieved = retrieve_relevant_context(query_embedding, embeddings, k=3)
        
        print("Top 3 Retrieved Examples:")
        for i, (example_id, similarity) in enumerate(retrieved, 1):
            example = example_data[example_id]
            print(f"  {i}. {example_id} (Similarity: {similarity:.2%})")
            print(f"     Tags: {', '.join(example['tags'])}")
            print(f"     Intent: {example['intent']}")
        
        # Step 2: Augment prompt with context
        print("\n📝 Step 2: Augment Prompt with Context")
        augmented_prompt = augment_prompt_with_context(
            base_prompt,
            retrieved,
            example_data
        )
        
        print("Augmented Prompt Length:", len(augmented_prompt), "characters")
        print("\nAugmented Prompt Preview:")
        print(augmented_prompt[:300] + "...")
        
        # Step 3: Generate (simulated)
        print("\n🤖 Step 3: Generate with Enhanced Context")
        print("(In real system, this would call LLM with augmented prompt)")
        print("✅ Better results because:")
        print("   - Relevant examples provide context")
        print("   - Similar patterns guide generation")
        print("   - Higher quality output")
        
        print()
        print("=" * 60)
        print()
    
    print("Key Takeaways:")
    print("=" * 60)
    print("1. RAG = Retrieve (vector search) + Augment (add context) + Generate (LLM)")
    print("2. Vector similarity finds semantically similar examples")
    print("3. Context augmentation improves generation quality")
    print("4. Better than keyword matching (semantic understanding)")
    print("=" * 60)


if __name__ == "__main__":
    demonstrate_rag()

