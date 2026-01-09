import ollama
from typing import List


class OllamaEmbeddingClient:
    def __init__(self, base_url: str = "http://localhost:11434"):
        self.client = ollama.Client(host=base_url)

    def generate_embedding(self, text: str, model: str = "nomic-embed-text") -> List[float]:
        """Generate embedding using Ollama"""
        response = self.client.embeddings(model=model, prompt=text)
        return response['embedding']

    def generate_embeddings_batch(self, texts: List[str], model: str = "nomic-embed-text") -> List[List[float]]:
        """Generate embeddings for multiple texts"""
        embeddings = []
        for text in texts:
            embedding = self.generate_embedding(text, model)
            embeddings.append(embedding)
        return embeddings
