#!/usr/bin/env python3
"""
Test script for ChromaDB integration
"""

import chromadb
import numpy as np

def test_chromadb():
    print("🔍 Testing ChromaDB integration...")
    
    try:
        # Create ChromaDB client
        client = chromadb.Client()
        print("✅ Created ChromaDB client")
        
        # Create collection
        collection = client.create_collection(
            name="test_collection",
            metadata={"hnsw:space": "cosine"}
        )
        print("✅ Created ChromaDB collection")
        
        # Add test documents
        test_embeddings = [
            np.random.rand(768).tolist(),
            np.random.rand(768).tolist(),
            np.random.rand(768).tolist()
        ]
        
        collection.add(
            ids=["doc1", "doc2", "doc3"],
            embeddings=test_embeddings,
            documents=["Document 1 text", "Document 2 text", "Document 3 text"],
            metadatas=[
                {"question": "What is AI?", "answer": "AI is artificial intelligence"},
                {"question": "What is ML?", "answer": "ML is machine learning"},
                {"question": "What is DL?", "answer": "DL is deep learning"}
            ]
        )
        print("✅ Added test documents to ChromaDB")
        
        # Test search
        query_embedding = np.random.rand(768).tolist()
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=2
        )
        print(f"✅ Search returned {len(results['documents'][0])} results")
        
        # Print results structure
        print(f"📊 Results structure:")
        print(f"   Documents: {results['documents'][0]}")
        print(f"   Metadatas: {results['metadatas'][0]}")
        print(f"   Distances: {results['distances'][0]}")
        
        # Clean up
        client.delete_collection(name="test_collection")
        print("✅ Cleaned up test collection")
        
    except Exception as e:
        print(f"❌ ChromaDB test failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_chromadb()