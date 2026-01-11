"""
Day 9: Optimal Chunking Strategies

Mathematical Concepts:
- Chunk Size: Balance context (larger) vs precision (smaller)
- Overlap: Prevent information loss at boundaries
- Semantic Boundaries: Split at sentences/paragraphs
"""

from typing import List, Dict
import re


class OptimalChunker:
    """
    Optimal text chunking for RAG
    
    Mathematical Considerations:
    - Chunk size: ~500-1000 tokens (balance context and precision)
    - Overlap: ~10-20% (prevent boundary information loss)
    - Semantic boundaries: Split at sentences/paragraphs
    """
    
    def __init__(
        self, 
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        separators: List[str] = None
    ):
        """
        Initialize chunker
        
        Args:
            chunk_size: Target chunk size in characters
            chunk_overlap: Overlap between chunks in characters
            separators: List of separators to split on (priority order)
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # Default separators (in priority order)
        if separators is None:
            self.separators = [
                "\n\n",  # Paragraphs
                "\n",   # Lines
                ". ",   # Sentences
                " ",    # Words
                ""      # Characters (fallback)
            ]
        else:
            self.separators = separators
    
    def chunk_text(self, text: str) -> List[Dict]:
        """
        Split text into optimal chunks
        
        Mathematical Process:
        1. Try to split at semantic boundaries (paragraphs, sentences)
        2. If chunk too large, split at next boundary
        3. Add overlap between chunks to prevent information loss
        
        Args:
            text: Text to chunk
        
        Returns:
            List of chunk dictionaries with 'text' and 'metadata'
        """
        if len(text) <= self.chunk_size:
            return [{
                'text': text,
                'metadata': {
                    'chunk_index': 0,
                    'start_char': 0,
                    'end_char': len(text)
                }
            }]
        
        chunks = []
        start = 0
        chunk_index = 0
        
        while start < len(text):
            # Calculate end position
            end = start + self.chunk_size
            
            # If we're near the end, take remaining text
            if end >= len(text):
                chunks.append({
                    'text': text[start:],
                    'metadata': {
                        'chunk_index': chunk_index,
                        'start_char': start,
                        'end_char': len(text)
                    }
                })
                break
            
            # Try to find a good split point (semantic boundary)
            chunk_text = text[start:end]
            split_pos = self._find_split_point(chunk_text)
            
            # Adjust end position
            actual_end = start + split_pos
            
            # Extract chunk
            chunk = text[start:actual_end].strip()
            
            if chunk:  # Only add non-empty chunks
                chunks.append({
                    'text': chunk,
                    'metadata': {
                        'chunk_index': chunk_index,
                        'start_char': start,
                        'end_char': actual_end
                    }
                })
            
            # Move start position with overlap
            start = actual_end - self.chunk_overlap
            chunk_index += 1
        
        return chunks
    
    def _find_split_point(self, text: str) -> int:
        """
        Find the best split point in text
        
        Mathematical Approach:
        - Try separators in priority order
        - Find last occurrence of separator before chunk_size
        - Prefer semantic boundaries (paragraphs > sentences > words)
        
        Args:
            text: Text to find split point in
        
        Returns:
            Position to split at
        """
        # Try each separator in priority order
        for separator in self.separators:
            if separator == "":
                # Fallback: split at chunk_size
                return len(text)
            
            # Find last occurrence of separator
            last_pos = text.rfind(separator)
            
            if last_pos != -1 and last_pos > self.chunk_size * 0.5:
                # Found a good split point (at least 50% through chunk)
                return last_pos + len(separator)
        
        # No good split point found, split at end
        return len(text)
    
    def chunk_examples(self, examples: List[Dict]) -> List[Dict]:
        """
        Chunk component examples for RAG
        
        Args:
            examples: List of example dictionaries with 'text' and 'metadata'
        
        Returns:
            List of chunked examples with preserved metadata
        """
        chunked_examples = []
        
        for example in examples:
            text = example.get('text', '')
            metadata = example.get('metadata', {})
            
            # Chunk the text
            chunks = self.chunk_text(text)
            
            # Add metadata to each chunk
            for chunk in chunks:
                chunked_examples.append({
                    'text': chunk['text'],
                    'metadata': {
                        **metadata,  # Preserve original metadata
                        **chunk['metadata']  # Add chunk metadata
                    }
                })
        
        return chunked_examples


# Example usage
if __name__ == "__main__":
    # Initialize chunker
    chunker = OptimalChunker(
        chunk_size=500,  # ~500 characters per chunk
        chunk_overlap=50  # 50 character overlap
    )
    
    # Sample long component example
    long_example = """
    Create a comprehensive user management table with the following features:
    
    Columns:
    - User ID (unique identifier)
    - Full Name (first and last name)
    - Email Address (must be valid email format)
    - Role (Admin, User, Guest)
    - Status (Active, Inactive, Suspended)
    - Created Date (when account was created)
    - Last Login (timestamp of last login)
    
    Features:
    - Sorting by any column (ascending/descending)
    - Filtering by role and status
    - Search across name and email
    - Pagination (10, 25, 50, 100 items per page)
    - Row selection with checkboxes
    - Bulk actions (delete, activate, deactivate)
    - Export to CSV functionality
    - Responsive design for mobile devices
    
    Styling:
    - Clean, modern design
    - Hover effects on rows
    - Loading states during data fetch
    - Empty state when no data
    - Error state for failed requests
    """
    
    print("=== Chunking Example ===\n")
    print(f"Original text length: {len(long_example)} characters\n")
    
    # Chunk the text
    chunks = chunker.chunk_text(long_example)
    
    print(f"Number of chunks: {len(chunks)}\n")
    
    for i, chunk in enumerate(chunks, 1):
        print(f"Chunk {i} (chars {chunk['metadata']['start_char']}-{chunk['metadata']['end_char']}):")
        print(f"  Length: {len(chunk['text'])} characters")
        print(f"  Preview: {chunk['text'][:100]}...")
        print()
    
    # Demonstrate chunking multiple examples
    print("\n=== Chunking Multiple Examples ===\n")
    
    examples = [
        {
            'text': "Create a table with user data",
            'metadata': {'component_type': 'table', 'tags': ['user']}
        },
        {
            'text': long_example,
            'metadata': {'component_type': 'table', 'tags': ['user', 'management']}
        }
    ]
    
    chunked = chunker.chunk_examples(examples)
    print(f"Original examples: {len(examples)}")
    print(f"Chunked examples: {len(chunked)}")
    print(f"Average chunks per example: {len(chunked) / len(examples):.1f}")






