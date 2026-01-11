"""
Day 10: Async Python Patterns for FastAPI

Mathematical Concepts:
- Concurrency: Multiple operations in parallel
- Throughput: Requests/second = 1 / average_latency
- Event Loop: Single-threaded concurrency model
"""

import asyncio
import time
from typing import List
import aiohttp


class AsyncEmbeddingService:
    """
    Async service for embedding generation
    
    Mathematical Benefits:
    - Sequential: N requests × latency = total_time
    - Async: max(latencies) ≈ total_time (for I/O-bound operations)
    - Speedup: N× for I/O-bound, 1× for CPU-bound
    """
    
    async def generate_embedding(self, text: str) -> List[float]:
        """
        Simulate async embedding generation
        
        Mathematical: I/O-bound operation (API call)
        - Sequential: 100ms × 10 = 1000ms
        - Async: ~100ms (all in parallel)
        """
        # Simulate API call latency
        await asyncio.sleep(0.1)  # 100ms latency
        
        # Return mock embedding
        return [0.1] * 1536
    
    async def generate_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for multiple texts concurrently
        
        Mathematical Process:
        - Create N coroutines (one per text)
        - Execute concurrently using asyncio.gather
        - Total time ≈ max(latency) instead of sum(latencies)
        
        Args:
            texts: List of texts to embed
        
        Returns:
            List of embedding vectors
        """
        # Create coroutines for all texts
        tasks = [self.generate_embedding(text) for text in texts]
        
        # Execute concurrently
        embeddings = await asyncio.gather(*tasks)
        
        return embeddings


async def demonstrate_async_benefits():
    """
    Demonstrate the performance benefits of async operations
    """
    service = AsyncEmbeddingService()
    texts = [f"Example text {i}" for i in range(10)]
    
    print("=== Async vs Sequential Performance ===\n")
    
    # Sequential (synchronous) approach
    print("1. Sequential Processing:")
    start = time.time()
    sequential_results = []
    for text in texts:
        # Simulate sync call
        await asyncio.sleep(0.1)
        sequential_results.append([0.1] * 1536)
    sequential_time = time.time() - start
    print(f"   Time: {sequential_time:.2f} seconds")
    print(f"   Throughput: {len(texts) / sequential_time:.2f} requests/second")
    
    # Async (concurrent) approach
    print("\n2. Async Processing:")
    start = time.time()
    async_results = await service.generate_embeddings_batch(texts)
    async_time = time.time() - start
    print(f"   Time: {async_time:.2f} seconds")
    print(f"   Throughput: {len(texts) / async_time:.2f} requests/second")
    
    # Calculate speedup
    speedup = sequential_time / async_time
    print(f"\n   Speedup: {speedup:.1f}x faster")
    print(f"   Efficiency: {speedup / len(texts) * 100:.1f}% of theoretical max")


class AsyncRAGService:
    """
    Async RAG service with concurrent operations
    
    Mathematical Operations:
    - Parallel embedding generation
    - Concurrent vector search
    - Async LLM calls
    """
    
    async def retrieve_context_async(
        self,
        queries: List[str],
        k: int = 3
    ) -> List[dict]:
        """
        Retrieve context for multiple queries concurrently
        
        Mathematical: Parallel processing
        - Process N queries concurrently
        - Total time ≈ single query time (for I/O-bound)
        
        Args:
            queries: List of user queries
            k: Number of results per query
        
        Returns:
            List of retrieval results
        """
        # Simulate concurrent retrieval
        async def retrieve_one(query: str):
            # Simulate embedding + search
            await asyncio.sleep(0.05)  # 50ms
            return {
                "query": query,
                "results": [f"Result {i}" for i in range(k)],
                "similarity": 0.95
            }
        
        # Execute all retrievals concurrently
        tasks = [retrieve_one(query) for query in queries]
        results = await asyncio.gather(*tasks)
        
        return results


async def demonstrate_concurrent_operations():
    """
    Show how async enables concurrent operations
    """
    rag_service = AsyncRAGService()
    queries = [
        "Create a table with user data",
        "Build a modal dialog",
        "Design a form with validation"
    ]
    
    print("\n=== Concurrent RAG Retrieval ===\n")
    
    start = time.time()
    results = await rag_service.retrieve_context_async(queries, k=3)
    elapsed = time.time() - start
    
    print(f"Processed {len(queries)} queries in {elapsed:.2f} seconds")
    print(f"Average: {elapsed / len(queries) * 1000:.2f} ms per query")
    
    for result in results:
        print(f"\nQuery: {result['query']}")
        print(f"  Results: {len(result['results'])}")
        print(f"  Similarity: {result['similarity']:.2f}")


# Example usage
if __name__ == "__main__":
    print("Async Python Patterns for FastAPI\n")
    print("=" * 50)
    
    # Run async demonstrations
    asyncio.run(demonstrate_async_benefits())
    asyncio.run(demonstrate_concurrent_operations())
    
    print("\n=== Key Takeaways ===")
    print("1. Async is 10-100x faster for I/O-bound operations")
    print("2. Use asyncio.gather() for concurrent operations")
    print("3. FastAPI automatically handles async endpoints")
    print("4. Throughput = requests / time (higher is better)")


