#!/usr/bin/env python3
"""
Test script to check if all imports work
"""

try:
    import chromadb
    print("✅ chromadb imported successfully")
    
    # Test creating a client
    client = chromadb.Client()
    print("✅ ChromaDB client created successfully")
    
    # Test creating a collection
    collection = client.create_collection(name="test_collection")
    print("✅ ChromaDB collection created successfully")
    
    # Test basic operations
    collection.add(
        ids=["test1"],
        embeddings=[[0.1] * 768],
        documents=["test document"],
        metadatas=[{"test": True}]
    )
    print("✅ ChromaDB add operation successful")
    
    # Test search
    results = collection.query(
        query_embeddings=[[0.1] * 768],
        n_results=1
    )
    print(f"✅ ChromaDB search successful: {len(results['documents'][0])} results")
    
    # Clean up
    client.delete_collection(name="test_collection")
    print("✅ ChromaDB cleanup successful")
    
except ImportError as e:
    print(f"❌ chromadb import failed: {e}")
except Exception as e:
    print(f"❌ chromadb operation failed: {e}")
    import traceback
    traceback.print_exc()

try:
    import pandas as pd
    print("✅ pandas imported successfully")
except ImportError as e:
    print(f"❌ pandas import failed: {e}")

try:
    import streamlit as st
    print("✅ streamlit imported successfully")
except ImportError as e:
    print(f"❌ streamlit import failed: {e}")

try:
    from sentence_transformers import SentenceTransformer
    print("✅ sentence-transformers imported successfully")
except ImportError as e:
    print(f"❌ sentence-transformers import failed: {e}")

try:
    import ollama
    print("✅ ollama imported successfully")
except ImportError as e:
    print(f"❌ ollama import failed: {e}")

try:
    import litellm
    print("✅ litellm imported successfully")
except ImportError as e:
    print(f"❌ litellm import failed: {e}")

print("\n🔍 Python path:")
import sys
for path in sys.path:
    print(f"  {path}")