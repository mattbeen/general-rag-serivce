import pandas as pd
from typing import List, Optional, Dict, Any
import os
import chromadb
from sentence_transformers import SentenceTransformer
from llm.unified_llm_connector import LLMConnector
from vector_embedding.ollama_embedding import OllamaEmbeddingClient


class RagOrchestor:
    def __init__(self, filename: str, model_str: str):
        self.filename = filename
        self.llm_str = model_str
        self.rerank_engine = "all-MiniLM-L6-v2"
        self.embedding_client = OllamaEmbeddingClient()

        # Initialize ChromaDB
        self.chroma_client = chromadb.Client()
        self.collection_name = "rag_collection"
        self.collection = None
        self._initialize_collection()

        self.documents = []  # Store document metadata

    def _initialize_collection(self):
        """Initialize or get ChromaDB collection"""
        try:
            # Try to get existing collection
            self.collection = self.chroma_client.get_collection(
                name=self.collection_name)
        except:
            # Create new collection if it doesn't exist
            self.collection = self.chroma_client.create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}  # Use cosine similarity
            )

    def load_file_to_vectordb(self):
        """Load data from file and index into ChromaDB"""
        if not self.collection:
            raise ValueError("ChromaDB collection not initialized.")

        if not self.embedding_client:
            raise ValueError("Embedding client not set.")

        # Load data
        if self.filename.endswith('.csv'):
            df = pd.read_csv(self.filename)
        elif self.filename.endswith('.json'):
            df = pd.read_json(self.filename)
        else:
            return 'Unsupported file format. Use CSV or JSON.'

        # Validate format
        if 'question' not in df.columns or 'answer' not in df.columns:
            return 'File must contain question and answer fields'

        # Combine question and answer for embedding
        texts = (df['question'] + " ; " + df['answer']).to_list()

        # Generate embeddings and index
        try:
            self.documents = []  # Reset documents

            # Prepare data for ChromaDB batch insert
            ids = []
            embeddings = []
            documents = []
            metadatas = []

            for idx, text in enumerate(texts):
                # Generate embedding
                embedding = self.embedding_client.generate_embedding(text)

                # Prepare data for ChromaDB
                doc_id = f"doc_{idx}"
                ids.append(doc_id)
                embeddings.append(embedding)
                documents.append(text)
                metadatas.append({
                    'question': df.iloc[idx]['question'],
                    'answer': df.iloc[idx]['answer'],
                    'index': idx
                })

                # Store document metadata for reference
                self.documents.append({
                    'text': text,
                    'question': df.iloc[idx]['question'],
                    'answer': df.iloc[idx]['answer'],
                    'index': idx
                })

            # Add all documents to ChromaDB at once
            self.collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas
            )

            print(f"Successfully indexed {len(texts)} documents")
            return f"Indexed {len(texts)} documents successfully"

        except Exception as e:
            print(f"Error during indexing: {e}")
            return f"Error during indexing: {e}"

    def search_similar(self, query: str, top_k: int = 5) -> List[dict]:
        """Search for similar documents using ChromaDB"""
        if not self.collection or not self.embedding_client:
            raise ValueError(
                "ChromaDB collection or embedding client not initialized")

        if not self.documents:
            raise ValueError(
                "No documents loaded. Call load_file_to_vectordb() first.")

        # Generate embedding for query
        query_embedding = self.embedding_client.generate_embedding(query)

        # Search in ChromaDB
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, len(self.documents))
        )

        # Format results to match expected structure
        formatted_results = []
        if results and 'documents' in results and len(results['documents']) > 0:
            documents = results['documents'][0]  # First query results
            metadatas = results.get('metadatas', [[]])[0]
            distances = results.get('distances', [[]])[0]

            for i, (doc, metadata, distance) in enumerate(zip(documents, metadatas, distances)):
                # Convert distance to similarity score (ChromaDB returns distances)
                similarity_score = 1.0 / \
                    (1.0 + distance) if distance is not None else 0.0

                formatted_results.append({
                    'text': doc,
                    'score': similarity_score,
                    'metadata': metadata
                })

        return formatted_results

    def rerank_similarity(self, query: str, question: str) -> float:
        """Calculate similarity score between query and question using sentence transformers"""
        model = SentenceTransformer(self.rerank_engine)
        query_embedding = model.encode(query)
        question_embedding = model.encode(question)
        similarity = model.similarity(query_embedding, question_embedding)
        # Convert tensor to float and get the scalar value
        return float(similarity[0][0]) if hasattr(similarity, 'shape') else float(similarity)

    def get_best_reranked_result(self, query: str, results: List[dict]) -> dict:
        """Get the question and answer with highest rerank similarity score"""

        best_result = None
        best_score = -1

        for result in results:
            rerank_score = self.rerank_similarity(
                query=query, question=result['text'])

            if rerank_score > best_score:
                best_score = rerank_score
                best_result = {
                    'question': result['metadata']['question'],
                    'answer': result['metadata']['answer'],
                    'score': rerank_score,
                    'original_score': result.get('score', 0)
                }

        return best_result

    def rephrase_answer(self, answer: str) -> str:
        default_prompt = """
        You are a helpful assistant designed to rephrase and polish sentences that provided in context concisely.
        Context:
        {answer}

        Guideline:
        - Do not affect any contextual meaning of the context.
        - Do not add any and enrich external information to the context.
        - Only focus on rephrasing and polish the context provided.
        """
        formatted_prompt = default_prompt.format(answer=answer)
        messages = [{'role': 'user', 'content': formatted_prompt}]
        llm = LLMConnector(model_str=self.llm_str)
        rephrased_answer = llm.chat_completion(messages=messages)
        return rephrased_answer

    def rag_workflow(self, query: str) -> Dict[str, Any]:
        """Complete RAG workflow: search, rerank, and generate response"""
        try:
            # Search Query similarity
            # Stage 1 - with vector similarity
            results = self.search_similar(query=query, top_k=5)

            if not results:
                return {
                    'success': False,
                    'answer': "I couldn't find any relevant information in the knowledge base.",
                    'context': None,
                    'score': 0
                }

            # Stage 2 - rerank by context
            rerank_results = self.get_best_reranked_result(
                query=query, results=results)

            if not rerank_results:
                return {
                    'success': False,
                    'answer': "No suitable answer found after reranking.",
                    'context': None,
                    'score': 0
                }

            # Create context for LLM
            context = f"Question: {rerank_results['question']}\nAnswer: {rerank_results['answer']}"

            # Generate contextual response using LLM
            messages = [
                {
                    "role": "system",
                    "content": "You are a helpful assistant. Use the provided context to answer the user's question accurately and concisely. If the context doesn't contain relevant information, say so clearly."
                },
                {
                    "role": "user",
                    "content": f"Context: {context}\n\nQuestion: {query}\n\nPlease provide the exact answer based on the context."
                }
            ]

            llm = LLMConnector(model_str=self.llm_str)
            final_answer = llm.chat_completion(messages=messages)

            return {
                'success': True,
                'answer': final_answer,
                'context': context,
                'score': float(rerank_results['score']),
                'original_question': rerank_results['question'],
                'original_answer': rerank_results['answer']
            }

        except Exception as e:
            return {
                'success': False,
                'answer': f"Error in RAG workflow: {str(e)}",
                'context': None,
                'score': 0
            }

    def initialize_and_load_data(self) -> Dict[str, Any]:
        """Initialize the system and load data - call this once after creating the orchestrator"""
        try:
            result = self.load_file_to_vectordb()
            if "successfully" in result.lower():
                return {
                    'success': True,
                    'message': result,
                    'total_documents': len(self.documents)
                }
            else:
                return {
                    'success': False,
                    'message': result,
                    'total_documents': 0
                }
        except Exception as e:
            return {
                'success': False,
                'message': f"Error initializing data: {str(e)}",
                'total_documents': 0
            }

    def clear_database(self):
        """Clear the ChromaDB collection"""
        try:
            # Delete the existing collection
            self.chroma_client.delete_collection(name=self.collection_name)

            # Recreate the collection
            self._initialize_collection()

            # Clear documents list
            self.documents = []
            return True
        except Exception as e:
            print(f"Error clearing database: {e}")
            return False
