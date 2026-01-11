"""
Day 8: Embedding Pipeline with Batch Processing

Mathematical Concepts:
- Batch Processing: Process N texts → N×1536 matrix efficiently
- Cost Optimization: Batch requests reduce API calls
- Memory Management: Balance batch size vs memory usage
"""

import numpy as np
from typing import List, Dict
import os
from dotenv import load_dotenv

# OpenAI embeddings
try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

load_dotenv()


class EmbeddingPipeline:
    """
    Efficient batch processing for embeddings
    
    Mathematical Operations:
    - Batch embedding generation: N texts → N×1536 matrix
    - Cost calculation: tokens / 1000 × price
    - Memory optimization: Process in chunks
    """
    
    def __init__(self, batch_size: int = 100):
        """
        Initialize pipeline
        
        Args:
            batch_size: Number of texts to process in one batch
                       (balance speed vs memory)
        """
        if not OpenAI:
            raise ImportError("OpenAI not available. Install openai package")
        
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.batch_size = batch_size
        self.embedding_model = "text-embedding-3-small"  # 1536 dimensions
    
    def generate_embeddings_batch(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings for multiple texts in batches
        
        Mathematical Process:
        1. Split texts into batches of size N
        2. For each batch: Generate embeddings → N×1536 matrix
        3. Concatenate all batches → Total×1536 matrix
        
        Args:
            texts: List of text strings to embed
        
        Returns:
            Numpy array of shape (len(texts), 1536)
        """
        if not texts:
            return np.array([])
        
        all_embeddings = []
        
        # Process in batches
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            
            # Generate embeddings for batch
            # OpenAI API handles batching internally
            response = self.client.embeddings.create(
                model=self.embedding_model,
                input=batch
            )
            
            # Extract embeddings from response
            batch_embeddings = [item.embedding for item in response.data]
            all_embeddings.extend(batch_embeddings)
        
        # Convert to numpy matrix: (N, 1536)
        return np.array(all_embeddings).astype('float32')
    
    def estimate_cost(self, texts: List[str], price_per_1k: float = 0.00002) -> float:
        """
        Estimate cost for embedding generation
        
        Mathematical Formula:
        cost = (total_tokens / 1000) × price_per_1k
        
        Args:
            texts: List of texts to embed
            price_per_1k: Price per 1000 tokens (default: text-embedding-3-small)
        
        Returns:
            Estimated cost in USD
        """
        # Rough estimate: ~1 token per 4 characters
        total_chars = sum(len(text) for text in texts)
        estimated_tokens = total_chars / 4
        
        cost = (estimated_tokens / 1000) * price_per_1k
        return cost
    
    def generate_with_metadata(
        self, 
        examples: List[Dict]
    ) -> tuple[np.ndarray, List[Dict]]:
        """
        Generate embeddings with metadata preservation
        
        Args:
            examples: List of dicts with 'text' and 'metadata' keys
        
        Returns:
            Tuple of (embeddings_matrix, metadata_list)
        """
        texts = [ex['text'] for ex in examples]
        metadata = [ex.get('metadata', {}) for ex in examples]
        
        embeddings = self.generate_embeddings_batch(texts)
        
        return embeddings, metadata


# Example usage
if __name__ == "__main__":
    # Initialize pipeline
    pipeline = EmbeddingPipeline(batch_size=50)
    
    # Sample component examples
    examples = [
        {
            "text": "Create a table with user data, columns: name, email, role",
            "metadata": {"component_type": "table", "tags": ["user", "data"]}
        },
        {
            "text": "Build a modal dialog for confirming user deletion",
            "metadata": {"component_type": "modal", "tags": ["confirmation", "delete"]}
        },
        {
            "text": "Design a form with name, email, and password fields",
            "metadata": {"component_type": "form", "tags": ["input", "validation"]}
        }
    ]
    
    # Generate embeddings
    print("Generating embeddings...")
    embeddings, metadata = pipeline.generate_with_metadata(examples)
    
    print(f"Generated {len(embeddings)} embeddings")
    print(f"Embedding shape: {embeddings.shape}")  # Should be (3, 1536)
    print(f"Estimated cost: ${pipeline.estimate_cost([ex['text'] for ex in examples]):.6f}")
    
    # Demonstrate batch processing efficiency
    print("\n--- Batch Processing Efficiency ---")
    many_texts = [f"Example text {i}" for i in range(200)]
    
    import time
    start = time.time()
    batch_embeddings = pipeline.generate_embeddings_batch(many_texts)
    batch_time = time.time() - start
    
    print(f"Processed {len(many_texts)} texts in {batch_time:.2f} seconds")
    print(f"Average: {batch_time / len(many_texts) * 1000:.2f} ms per text")






