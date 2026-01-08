"""
Generate Embeddings for All Component Examples

This script:
1. Loads all component examples from TypeScript files
2. Generates embeddings for each example
3. Saves embeddings to JSON file for use in retrieval

Run this once to pre-compute all embeddings (saves API calls during retrieval)
"""

import asyncio
import json
import os
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from app.embeddings.generator import EmbeddingGenerator

# Example data structure (you'll need to load from your TypeScript examples)
# For now, this is a template - you'll need to adapt it to your actual data structure

EXAMPLE_DATA = {
    "table": [
        {
            "id": "basic-table",
            "tags": ["table", "basic"],
            "intent": "Create a simple data table",
            "userQuery": "create table",
            "explanation": "A basic table component with columns and rows"
        },
        # Add more examples...
    ],
    "modal": [
        {
            "id": "basic-modal",
            "tags": ["modal", "dialog"],
            "intent": "Create a modal dialog",
            "userQuery": "create modal",
            "explanation": "A basic modal component"
        },
        # Add more examples...
    ],
    # Add more component types...
}


async def generate_all_embeddings():
    """
    Generate embeddings for all component examples
    """
    generator = EmbeddingGenerator()
    
    all_embeddings = {}
    
    for component_type, examples in EXAMPLE_DATA.items():
        print(f"\n📦 Processing {component_type}...")
        print(f"   Found {len(examples)} examples")
        
        # Generate embeddings
        embeddings = await generator.generate_example_embeddings(examples)
        all_embeddings[component_type] = embeddings
        
        print(f"   ✅ Generated {len(embeddings)} embeddings")
    
    # Save to file
    output_path = "data/embeddings.json"
    os.makedirs("data", exist_ok=True)
    
    generator.save_embeddings(all_embeddings, output_path)
    
    print(f"\n✅ All embeddings generated and saved to {output_path}")
    return all_embeddings


if __name__ == "__main__":
    print("=" * 60)
    print("Generate Embeddings for Component Examples")
    print("=" * 60)
    print()
    print("⚠️  Note: This requires OpenAI API key in .env file")
    print("⚠️  Note: This will make API calls (costs money)")
    print()
    
    # Check for API key
    from dotenv import load_dotenv
    load_dotenv()
    
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ Error: OPENAI_API_KEY not found in .env file")
        sys.exit(1)
    
    # Run async function
    embeddings = asyncio.run(generate_all_embeddings())
    
    print("\n" + "=" * 60)
    print("✅ Complete!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Use embeddings in EmbeddingRetriever")
    print("2. Compare with keyword matching")
    print("3. Integrate into API endpoints")

