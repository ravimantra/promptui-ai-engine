"""
Day 8: FAISS Index Optimization

Mathematical Concepts:
- Index Types: IndexFlatL2 (exact) vs IndexIVFFlat (approximate)
- Search Complexity: O(n) vs O(log n)
- Memory vs Speed Trade-off
"""

import faiss
import numpy as np
from typing import List, Dict
import time


class OptimizedRAGIndex:
    """
    Optimized FAISS index for faster retrieval
    
    Mathematical Trade-offs:
    - IndexFlatL2: Exact search, O(n) time, O(n) memory
    - IndexIVFFlat: Approximate, O(log n) time, requires training
    - IndexHNSW: Very fast, O(log n) time, higher memory
    """
    
    def __init__(self, index_type: str = "ivf"):
        """
        Initialize optimized index
        
        Args:
            index_type: "flat" (exact), "ivf" (approximate), "hnsw" (very fast)
        """
        self.index_type = index_type
        self.index = None
        self.dimension = 1536  # OpenAI embedding dimension
        self.example_texts = []
        self.example_metadata = []
    
    def build_index(
        self, 
        embeddings: np.ndarray,
        texts: List[str],
        metadata: List[Dict],
        n_clusters: int = 100
    ):
        """
        Build optimized FAISS index
        
        Mathematical Process:
        1. For IVF: Cluster vectors into n_clusters (K-means)
        2. For HNSW: Build hierarchical graph structure
        3. Add vectors to index
        
        Args:
            embeddings: N×1536 numpy array
            texts: List of text strings
            metadata: List of metadata dicts
            n_clusters: Number of clusters for IVF (default: 100)
        """
        if embeddings.shape[0] == 0:
            return
        
        self.example_texts = texts
        self.example_metadata = metadata
        self.dimension = embeddings.shape[1]
        
        if self.index_type == "flat":
            # Exact search: O(n) time
            self.index = faiss.IndexFlatL2(self.dimension)
            self.index.add(embeddings)
            
        elif self.index_type == "ivf":
            # Approximate search: O(log n) time
            # Requires training on sample data
            quantizer = faiss.IndexFlatL2(self.dimension)
            n_clusters = min(n_clusters, embeddings.shape[0] // 10)  # At least 10 vectors per cluster
            
            self.index = faiss.IndexIVFFlat(quantizer, self.dimension, n_clusters)
            
            # Train index on sample data
            print(f"Training IVF index with {n_clusters} clusters...")
            self.index.train(embeddings)
            
            # Add vectors
            self.index.add(embeddings)
            self.index.nprobe = 10  # Search in 10 nearest clusters
            
        elif self.index_type == "hnsw":
            # Hierarchical Navigable Small World: Very fast
            # M: number of connections per node
            # ef_construction: size of candidate list during construction
            M = 32
            self.index = faiss.IndexHNSWFlat(self.dimension, M)
            self.index.hnsw.efConstruction = 200
            self.index.add(embeddings)
            self.index.hnsw.efSearch = 50  # Search parameter
        
        else:
            raise ValueError(f"Unknown index type: {self.index_type}")
    
    def search(
        self, 
        query_embedding: np.ndarray, 
        k: int = 5
    ) -> Dict:
        """
        Search for similar vectors
        
        Mathematical Process:
        1. Query vector: 1×1536
        2. Search index for k nearest neighbors
        3. Return results with distances
        
        Args:
            query_embedding: 1×1536 numpy array
            k: Number of results to return
        
        Returns:
            Dictionary with results and metadata
        """
        if self.index is None or self.index.ntotal == 0:
            return {"results": [], "message": "Index not built"}
        
        # Ensure query is correct shape
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        
        query_embedding = query_embedding.astype('float32')
        
        # Search
        start_time = time.time()
        distances, indices = self.index.search(query_embedding, k)
        search_time = time.time() - start_time
        
        # Format results
        results = []
        for i, idx in enumerate(indices[0]):
            if idx < len(self.example_texts):
                # Convert distance to similarity
                similarity = 1 / (1 + distances[0][i])
                
                results.append({
                    "text": self.example_texts[idx],
                    "metadata": self.example_metadata[idx],
                    "similarity": float(similarity),
                    "distance": float(distances[0][i])
                })
        
        return {
            "results": results,
            "search_time_ms": search_time * 1000,
            "k": k
        }


# Example usage and comparison
if __name__ == "__main__":
    # Generate sample embeddings
    np.random.seed(42)
    n_examples = 1000
    embeddings = np.random.rand(n_examples, 1536).astype('float32')
    texts = [f"Example {i}" for i in range(n_examples)]
    metadata = [{"id": i} for i in range(n_examples)]
    
    # Test query
    query = np.random.rand(1, 1536).astype('float32')
    
    print("=== Index Performance Comparison ===\n")
    
    # Test Flat Index (exact)
    print("1. IndexFlatL2 (Exact Search):")
    flat_index = OptimizedRAGIndex("flat")
    flat_index.build_index(embeddings, texts, metadata)
    flat_results = flat_index.search(query, k=5)
    print(f"   Search time: {flat_results['search_time_ms']:.2f} ms")
    print(f"   Results: {len(flat_results['results'])}")
    
    # Test IVF Index (approximate)
    print("\n2. IndexIVFFlat (Approximate Search):")
    ivf_index = OptimizedRAGIndex("ivf")
    ivf_index.build_index(embeddings, texts, metadata, n_clusters=50)
    ivf_results = ivf_index.search(query, k=5)
    print(f"   Search time: {ivf_results['search_time_ms']:.2f} ms")
    print(f"   Results: {len(ivf_results['results'])}")
    print(f"   Speedup: {flat_results['search_time_ms'] / ivf_results['search_time_ms']:.1f}x")
    
    # Test HNSW Index (very fast)
    print("\n3. IndexHNSW (Very Fast):")
    hnsw_index = OptimizedRAGIndex("hnsw")
    hnsw_index.build_index(embeddings, texts, metadata)
    hnsw_results = hnsw_index.search(query, k=5)
    print(f"   Search time: {hnsw_results['search_time_ms']:.2f} ms")
    print(f"   Results: {len(hnsw_results['results'])}")
    print(f"   Speedup: {flat_results['search_time_ms'] / hnsw_results['search_time_ms']:.1f}x")
    
    print("\n=== Recommendation ===")
    print("For production with 1000+ examples:")
    print("- Use IndexIVFFlat for good balance of speed and accuracy")
    print("- Use IndexHNSW for maximum speed (100x faster than Flat)")






