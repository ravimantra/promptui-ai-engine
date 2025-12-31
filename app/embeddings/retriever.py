"""
Embedding-Based Example Retrieval
Replaces keyword matching with semantic search using vector similarity

Mathematical Foundation:
- Embeddings = vectors in 1536-dimensional space (OpenAI)
- Similarity = cosine similarity = dot product of normalized vectors
- cos(θ) = (A·B) / (||A|| ||B||)
"""

import numpy as np
from openai import OpenAI
from typing import List, Dict, Optional
import os
from dotenv import load_dotenv

load_dotenv()


class EmbeddingRetriever:
    """
    Retrieves relevant examples using embedding-based semantic search
    
    Mathematical Operations:
    - Vector embedding generation (1536 dimensions)
    - Cosine similarity calculation
    - Vector space search
    """
    
    def __init__(self):
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.example_embeddings = {}  # Pre-computed embeddings cache
        self.embedding_model = "text-embedding-3-small"  # 1536 dimensions
    
    def cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """
        Mathematical: Cosine similarity
        cos(θ) = (A·B) / (||A|| ||B||)
        
        Args:
            vec1: First vector (1536-dim)
            vec2: Second vector (1536-dim)
        
        Returns:
            Cosine similarity score (0 to 1)
        """
        # Dot product: A·B = Σ(Ai × Bi)
        dot_product = np.dot(vec1, vec2)
        
        # Vector norms: ||A|| = √(Σ(Ai²))
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        # Avoid division by zero
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        # Cosine similarity
        return dot_product / (norm1 * norm2)
    
    async def _get_embedding(self, text: str) -> List[float]:
        """
        Generate embedding vector for text using OpenAI
        
        Returns:
            1536-dimensional vector
        """
        response = self.client.embeddings.create(
            model=self.embedding_model,
            input=text
        )
        return response.data[0].embedding
    
    async def find_relevant_examples(
        self, 
        user_query: str, 
        component_type: str,
        limit: int = 2
    ) -> List[Dict]:
        """
        Find relevant examples using embedding-based semantic search
        
        Mathematical Process:
        1. Generate query embedding (1536-dim vector)
        2. Compare with all example embeddings (cosine similarity)
        3. Rank by similarity score
        4. Return top N most similar
        
        Args:
            user_query: User's natural language query
            component_type: Type of component (table, modal, etc.)
            limit: Number of examples to return
        
        Returns:
            List of relevant example IDs with similarity scores
        """
        # 1. Generate query embedding (vector)
        query_embedding = await self._get_embedding(user_query)
        query_vec = np.array(query_embedding)
        
        # 2. Load example embeddings for this component type
        # TODO: Load from pre-computed embeddings database
        if component_type not in self.example_embeddings:
            # For now, return empty (will be populated later)
            return []
        
        # 3. Compare with all example embeddings (vector similarity)
        similarities = []
        for example_id, example_vec in self.example_embeddings[component_type].items():
            example_array = np.array(example_vec)
            similarity = self.cosine_similarity(query_vec, example_array)
            similarities.append({
                "example_id": example_id,
                "similarity": float(similarity),
                "score": similarity
            })
        
        # 4. Sort by similarity (mathematical ranking)
        similarities.sort(key=lambda x: x["similarity"], reverse=True)
        
        # 5. Return top N
        return similarities[:limit]

