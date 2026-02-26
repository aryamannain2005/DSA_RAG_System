"""
Auto-Retrieval Module
Automatically fetches the most relevant snippets for any user query.
Combines vector search with GPT generation in a RAG pipeline.
"""

import os
from typing import List, Optional, Dict, Any
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from .document_loader import DocumentLoader
from .vector_store import VectorStoreManager
from .llm_handler import LLMHandler


class RAGRetriever:
    """
    Main RAG pipeline that combines document retrieval with LLM generation.
    Provides an end-to-end solution for DSA question answering.
    """
    
    def __init__(
        self,
        persist_directory: str = "./data/chroma_db",
        embedding_type: str = "huggingface",
        model_name: str = "llama-3.3-70b-versatile",
        num_results: int = 4,
        provider: str = "groq"
    ):
        """
        Initialize the RAG Retriever.
        
        Args:
            persist_directory: Directory for vector store persistence
            embedding_type: Type of embeddings to use
            model_name: Model name
            num_results: Number of documents to retrieve
            provider: LLM provider ('groq' or 'openai')
        """
        self.persist_directory = persist_directory
        self.embedding_type = embedding_type
        self.model_name = model_name
        self.num_results = num_results
        self.provider = provider
        
        # Initialize components
        self.document_loader = DocumentLoader()
        self.vector_store = VectorStoreManager(
            persist_directory=persist_directory,
            embedding_type=embedding_type
        )
        self.llm_handler = LLMHandler(model_name=model_name, provider=provider)
        
        # Track if vector store is initialized
        self.is_initialized = False
    
    def ingest_documents(self, file_paths: List[str]) -> int:
        """
        Ingest documents into the vector store.
        
        Args:
            file_paths: List of file paths to ingest
            
        Returns:
            Number of chunks created
        """
        all_chunks = []
        
        for file_path in file_paths:
            try:
                chunks = self.document_loader.process_file(file_path)
                all_chunks.extend(chunks)
                print(f"Processed {file_path}: {len(chunks)} chunks")
            except Exception as e:
                print(f"Error processing {file_path}: {str(e)}")
        
        if all_chunks:
            self.vector_store.create_vector_store(all_chunks)
            self.is_initialized = True
            print(f"Total chunks ingested: {len(all_chunks)}")
        
        return len(all_chunks)
    
    def add_documents(self, file_paths: List[str]) -> int:
        """
        Add more documents to an existing vector store.
        
        Args:
            file_paths: List of file paths to add
            
        Returns:
            Number of new chunks added
        """
        if not self.is_initialized:
            # Try to load existing store
            if not self.vector_store.load_vector_store():
                # No existing store, create new
                return self.ingest_documents(file_paths)
            self.is_initialized = True
        
        all_chunks = []
        
        for file_path in file_paths:
            try:
                chunks = self.document_loader.process_file(file_path)
                all_chunks.extend(chunks)
            except Exception as e:
                print(f"Error processing {file_path}: {str(e)}")
        
        if all_chunks:
            self.vector_store.add_documents(all_chunks)
        
        return len(all_chunks)
    
    def load_existing_store(self) -> bool:
        """
        Load an existing vector store.
        
        Returns:
            True if loaded successfully
        """
        success = self.vector_store.load_vector_store()
        self.is_initialized = success
        return success
    
    def retrieve(self, query: str, k: Optional[int] = None) -> List[Document]:
        """
        Retrieve relevant documents for a query.
        
        Args:
            query: User's query string
            k: Number of documents to retrieve (optional)
            
        Returns:
            List of relevant Document objects
        """
        if not self.is_initialized:
            raise ValueError("Vector store not initialized. Ingest documents first.")
        
        k = k or self.num_results
        documents = self.vector_store.similarity_search(query, k=k)
        return documents
    
    def retrieve_with_scores(self, query: str, k: Optional[int] = None) -> List[tuple]:
        """
        Retrieve documents with similarity scores.
        
        Args:
            query: User's query string
            k: Number of documents to retrieve
            
        Returns:
            List of (Document, score) tuples
        """
        if not self.is_initialized:
            raise ValueError("Vector store not initialized. Ingest documents first.")
        
        k = k or self.num_results
        results = self.vector_store.similarity_search_with_score(query, k=k)
        return results
    
    def query(self, question: str, k: Optional[int] = None) -> Dict[str, Any]:
        """
        Full RAG pipeline: retrieve documents and generate answer.
        
        Args:
            question: User's question
            k: Number of documents to retrieve
            
        Returns:
            Dictionary with answer, sources, and metadata
        """
        if not self.is_initialized:
            raise ValueError("Vector store not initialized. Ingest documents first.")
        
        # Retrieve relevant documents
        k = k or self.num_results
        documents = self.retrieve(question, k=k)
        
        if not documents:
            return {
                "answer": "I couldn't find relevant information in the uploaded documents to answer your question.",
                "sources": [],
                "query_type": "qa"
            }
        
        # Generate answer with sources
        result = self.llm_handler.generate_with_sources(question, documents)
        
        return result
    
    def query_with_context(self, question: str, additional_context: str = "") -> Dict[str, Any]:
        """
        Query with additional user-provided context.
        
        Args:
            question: User's question
            additional_context: Extra context to include
            
        Returns:
            Dictionary with answer and sources
        """
        # Retrieve documents
        documents = self.retrieve(question)
        
        # Combine retrieved context with additional context
        retrieved_context = "\n\n".join([doc.page_content for doc in documents])
        full_context = f"{retrieved_context}\n\nAdditional Context:\n{additional_context}"
        
        # Detect query type and generate
        query_type = self.llm_handler._detect_query_type(question)
        answer = self.llm_handler.generate_answer(question, full_context, query_type)
        
        return {
            "answer": answer,
            "sources": [doc.metadata for doc in documents],
            "query_type": query_type
        }
    
    def get_similar_topics(self, topic: str, k: int = 5) -> List[str]:
        """
        Find similar topics in the document store.
        
        Args:
            topic: Topic to search for
            k: Number of similar topics to return
            
        Returns:
            List of similar topic snippets
        """
        documents = self.retrieve(topic, k=k)
        topics = []
        
        for doc in documents:
            # Extract first sentence or heading
            content = doc.page_content.strip()
            first_line = content.split('\n')[0][:100]
            topics.append(first_line)
        
        return topics
    
    def clear_store(self) -> None:
        """
        Clear the vector store.
        """
        self.vector_store.delete_collection()
        self.is_initialized = False
        print("Vector store cleared")
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the RAG system.
        
        Returns:
            Dictionary with system statistics
        """
        stats = {
            "is_initialized": self.is_initialized,
            "embedding_type": self.embedding_type,
            "model_name": self.model_name,
            "num_results": self.num_results
        }
        
        if self.is_initialized:
            stats.update(self.vector_store.get_collection_stats())
        
        return stats


if __name__ == "__main__":
    # Example usage
    rag = RAGRetriever(
        persist_directory="./data/chroma_db",
        embedding_type="huggingface"
    )
    
    # Ingest documents
    # rag.ingest_documents(["dsa_notes.pdf"])
    
    # Query
    # result = rag.query("Explain binary search tree insertion")
    # print(result["answer"])
