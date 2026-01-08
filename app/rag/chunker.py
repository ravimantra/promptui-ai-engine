"""
Text Chunking Strategies for RAG

Mathematical Concepts:
- Optimal chunk size: Balance context vs precision
- Overlap: Prevent information loss at boundaries
- Semantic chunking: Split at natural boundaries
"""

from typing import List, Dict
import re


class TextChunker:
    """
    Chunk text for RAG retrieval
    
    Strategies:
    1. Fixed-size chunking (simple, fast)
    2. Semantic chunking (split at sentences/paragraphs)
    3. Recursive chunking (try different sizes)
    """
    
    def __init__(self, chunk_size: int = 500, overlap: int = 50):
        """
        Initialize chunker
        
        Args:
            chunk_size: Target chunk size in characters
            overlap: Overlap between chunks (prevents information loss)
        """
        self.chunk_size = chunk_size
        self.overlap = overlap
    
    def fixed_size_chunk(self, text: str) -> List[str]:
        """
        Fixed-size chunking
        
        Mathematical:
        - Split text into chunks of size chunk_size
        - Overlap chunks by overlap characters
        - Number of chunks: ceil(len(text) / (chunk_size - overlap))
        
        Args:
            text: Text to chunk
        
        Returns:
            List of text chunks
        """
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + self.chunk_size
            chunk = text[start:end]
            chunks.append(chunk)
            
            # Move start position with overlap
            start = end - self.overlap
        
        return chunks
    
    def semantic_chunk(self, text: str) -> List[str]:
        """
        Semantic chunking (split at sentence/paragraph boundaries)
        
        Mathematical:
        - Split at natural boundaries (sentences, paragraphs)
        - Prefer chunks close to chunk_size
        - Overlap at boundaries
        
        Args:
            text: Text to chunk
        
        Returns:
            List of text chunks
        """
        # Split by paragraphs first
        paragraphs = text.split('\n\n')
        
        chunks = []
        current_chunk = ""
        
        for paragraph in paragraphs:
            # If adding this paragraph exceeds chunk size, save current chunk
            if len(current_chunk) + len(paragraph) > self.chunk_size and current_chunk:
                chunks.append(current_chunk.strip())
                # Start new chunk with overlap
                # Take last overlap characters from previous chunk
                overlap_text = current_chunk[-self.overlap:] if len(current_chunk) > self.overlap else ""
                current_chunk = overlap_text + paragraph
            else:
                current_chunk += "\n\n" + paragraph if current_chunk else paragraph
        
        # Add remaining chunk
        if current_chunk.strip():
            chunks.append(current_chunk.strip())
        
        return chunks
    
    def recursive_chunk(self, text: str, min_size: int = 100) -> List[str]:
        """
        Recursive chunking (try different strategies)
        
        Mathematical:
        1. Try semantic chunking first
        2. If chunks too large, split further
        3. If chunks too small, merge
        
        Args:
            text: Text to chunk
            min_size: Minimum chunk size
        
        Returns:
            List of text chunks
        """
        # First, try semantic chunking
        chunks = self.semantic_chunk(text)
        
        # If any chunk is too large, split it further
        final_chunks = []
        for chunk in chunks:
            if len(chunk) > self.chunk_size * 1.5:
                # Split large chunk by sentences
                sentences = re.split(r'[.!?]+\s+', chunk)
                current = ""
                for sentence in sentences:
                    if len(current) + len(sentence) > self.chunk_size and current:
                        final_chunks.append(current.strip())
                        current = sentence
                    else:
                        current += " " + sentence if current else sentence
                if current.strip():
                    final_chunks.append(current.strip())
            elif len(chunk) < min_size and final_chunks:
                # Merge small chunk with previous
                final_chunks[-1] += " " + chunk
            else:
                final_chunks.append(chunk)
        
        return final_chunks
    
    def chunk_example(self, example: Dict) -> List[Dict]:
        """
        Chunk a component example
        
        Args:
            example: Example dictionary with 'text' and 'metadata'
        
        Returns:
            List of chunked examples with metadata
        """
        text = example.get('text', '')
        metadata = example.get('metadata', {})
        
        # Use semantic chunking for examples (preserve structure)
        chunks = self.semantic_chunk(text)
        
        chunked_examples = []
        for i, chunk in enumerate(chunks):
            chunked_examples.append({
                'text': chunk,
                'metadata': {
                    **metadata,
                    'chunk_index': i,
                    'total_chunks': len(chunks),
                    'original_id': metadata.get('id', 'unknown')
                }
            })
        
        return chunked_examples


def demonstrate_chunking():
    """
    Demonstrate different chunking strategies
    """
    print("=" * 60)
    print("Text Chunking Strategies for RAG")
    print("=" * 60)
    print()
    
    # Sample text (component example description)
    sample_text = """
    Create a sortable data table with server-side pagination.
    
    This table component supports sorting by clicking column headers.
    The data is fetched from a server API endpoint.
    Pagination is handled server-side for better performance.
    
    Features include:
    - Column sorting (ascending/descending)
    - Server-side pagination
    - Loading states
    - Error handling
    - Empty state display
    
    The table uses React hooks for state management.
    """
    
    chunker = TextChunker(chunk_size=100, overlap=20)
    
    print("📝 Original Text:")
    print("-" * 60)
    print(sample_text)
    print()
    
    # Fixed-size chunking
    print("📊 Fixed-Size Chunking:")
    print("-" * 60)
    fixed_chunks = chunker.fixed_size_chunk(sample_text)
    for i, chunk in enumerate(fixed_chunks, 1):
        print(f"\nChunk {i} ({len(chunk)} chars):")
        print(chunk[:80] + "..." if len(chunk) > 80 else chunk)
    print()
    
    # Semantic chunking
    print("🧠 Semantic Chunking:")
    print("-" * 60)
    semantic_chunks = chunker.semantic_chunk(sample_text)
    for i, chunk in enumerate(semantic_chunks, 1):
        print(f"\nChunk {i} ({len(chunk)} chars):")
        print(chunk[:80] + "..." if len(chunk) > 80 else chunk)
    print()
    
    # Recursive chunking
    print("🔄 Recursive Chunking:")
    print("-" * 60)
    recursive_chunks = chunker.recursive_chunk(sample_text)
    for i, chunk in enumerate(recursive_chunks, 1):
        print(f"\nChunk {i} ({len(chunk)} chars):")
        print(chunk[:80] + "..." if len(chunk) > 80 else chunk)
    print()
    
    print("=" * 60)
    print("Key Takeaways:")
    print("=" * 60)
    print("1. Fixed-size: Simple, fast, but may split sentences")
    print("2. Semantic: Preserves structure, better for RAG")
    print("3. Recursive: Adaptive, handles edge cases")
    print("4. Overlap: Prevents information loss at boundaries")
    print("5. Optimal chunk size: Balance context vs precision")
    print("=" * 60)


if __name__ == "__main__":
    demonstrate_chunking()

