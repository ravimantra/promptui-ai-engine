"""
RAG (Retrieval-Augmented Generation) System
For component example retrieval with context

Mathematical Foundation:
- Vector space: Each example = point in 1536-dim space
- Similarity search: Find nearest neighbors (L2 or cosine)
- FAISS: Approximate Nearest Neighbor (ANN) algorithm
"""

import faiss
import numpy as np
from typing import List, Dict, Optional
import os
from dotenv import load_dotenv

# LangChain imports (may need adjustment based on version)
try:
    from langchain_openai import OpenAIEmbeddings
except ImportError:
    try:
        from langchain.embeddings import OpenAIEmbeddings
    except ImportError:
        OpenAIEmbeddings = None

load_dotenv()


class ComponentRAG:
    """
    RAG system for retrieving relevant component examples with context
    
    Mathematical Operations:
    - Vector index building (FAISS)
    - Nearest neighbor search (L2 distance or cosine similarity)
    - Context retrieval and ranking
    """
    
    def __init__(self):
        if not OpenAIEmbeddings:
            raise ImportError("OpenAIEmbeddings not available. Install langchain-openai")
        
        self.embeddings = OpenAIEmbeddings(
            openai_api_key=os.getenv("OPENAI_API_KEY")
        )
        # FAISS Index: Mathematical structure for fast vector search
        # L2 distance (Euclidean) or Inner Product (cosine)
        self.index = None  # Will be initialized when examples are loaded
        self.example_texts = []  # Store example texts for retrieval
        self.example_metadata = []  # Store example metadata
    
    def build_index(self, examples: List[Dict]):
        """
        Build FAISS vector index from examples
        
        Mathematical Process:
        1. Generate embeddings for all examples → N×1536 matrix
        2. Store in FAISS index for O(log n) search
        
        Args:
            examples: List of example dictionaries with 'text' and 'metadata'
        """
        if not examples:
            return
        
        # Extract texts
        texts = [ex['text'] for ex in examples]
        self.example_texts = texts
        self.example_metadata = [ex.get('metadata', {}) for ex in examples]
        
        # Generate embeddings (batch processing)
        embedding_vectors = self.embeddings.embed_documents(texts)
        
        # Convert to numpy array (matrix: N×1536)
        vectors_matrix = np.array(embedding_vectors).astype('float32')
        
        # Create FAISS index
        dimension = vectors_matrix.shape[1]  # 1536
        self.index = faiss.IndexFlatL2(dimension)  # L2 distance (Euclidean)
        # Alternative: faiss.IndexFlatIP(dimension) for inner product (cosine)
        
        # Add vectors to index
        self.index.add(vectors_matrix)
    
    async def retrieve_context(
        self, 
        user_query: str,
        component_type: str,
        k: int = 3
    ) -> Dict:
        """
        Retrieve relevant context using RAG
        
        Mathematical Process:
        1. Query → embedding vector (1536-dim)
        2. Search FAISS index for k nearest neighbors
        3. Return examples with similarity scores
        
        Args:
            user_query: User's query
            component_type: Component type
            k: Number of examples to retrieve
        
        Returns:
            Dictionary with examples and similarity scores
        """
        if self.index is None or self.index.ntotal == 0:
            return {
                "examples": [],
                "similarities": [],
                "message": "Index not built yet. Please build index first."
            }
        
        # 1. Generate query embedding
        query_embedding = self.embeddings.embed_query(user_query)
        query_vec = np.array([query_embedding]).astype('float32')
        
        # 2. Search FAISS index (mathematical: nearest neighbor search)
        # Returns: distances (L2) and indices
        distances, indices = self.index.search(query_vec, k)
        
        # 3. Retrieve examples
        results = []
        for i, idx in enumerate(indices[0]):
            if idx < len(self.example_texts):
                # Convert L2 distance to similarity (inverse relationship)
                # Lower distance = higher similarity
                similarity = 1 / (1 + distances[0][i])  # Normalize to 0-1
                
                results.append({
                    "text": self.example_texts[idx],
                    "metadata": self.example_metadata[idx],
                    "similarity": float(similarity),
                    "distance": float(distances[0][i])
                })
        
        return {
            "examples": results,
            "query": user_query,
            "component_type": component_type,
            "k": k
        }

