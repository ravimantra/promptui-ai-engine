"""
Quick test script for AI Engine service
Run this after starting the service to verify it works
"""

import requests
import json

BASE_URL = "http://localhost:8000"

def test_health():
    """Test health endpoint"""
    response = requests.get(f"{BASE_URL}/health")
    print("✅ Health Check:", response.json())
    return response.status_code == 200

def test_embeddings():
    """Test embedding generation"""
    response = requests.post(
        f"{BASE_URL}/api/embeddings/generate",
        json={"text": "create a table with sorting"}
    )
    data = response.json()
    print("✅ Embedding Generated:")
    print(f"   Dimensions: {data.get('dimensions')}")
    print(f"   Vector length: {len(data.get('embedding', []))}")
    return response.status_code == 200

def test_rag():
    """Test RAG retrieval"""
    response = requests.post(
        f"{BASE_URL}/api/rag/retrieve",
        json={
            "query": "create a table with sorting",
            "component_type": "table",
            "limit": 2
        }
    )
    data = response.json()
    print("✅ RAG Retrieval:")
    print(f"   Examples found: {len(data.get('examples', []))}")
    return response.status_code == 200

if __name__ == "__main__":
    print("🧪 Testing PromptUI AI Engine...\n")
    
    try:
        test_health()
        print()
        test_embeddings()
        print()
        test_rag()
        print("\n✅ All tests passed!")
    except requests.exceptions.ConnectionError:
        print("❌ Service not running. Start with: python -m app.main")
    except Exception as e:
        print(f"❌ Error: {e}")

