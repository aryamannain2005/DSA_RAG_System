"""
Vector Database Module
Stores technical content as high-dimensional embeddings for similarity search.
Supports ChromaDB and FAISS backends.
"""

import os
from typing import List, Optional, Dict, Any
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma, FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_community.embeddings import HuggingFaceEmbeddings
import chromadb
from chromadb.config import Settings


class VectorStoreManager:
    """
    Manages vector storage and retrieval for the RAG pipeline.
    Supports ChromaDB and FAISS backends.
    """
    
    def __init__(
        self,
        persist_directory: str = "./data/chroma_db",
        collection_name: str = "dsa_documents",
        embedding_type: str = "openai",
        backend: str = "chroma"
    ):
        """
        Initialize the VectorStoreManager.
        
        Args:
            persist_directory: Directory to persist the vector store
            collection_name: Name of the collection
            embedding_type: Type of embeddings ('openai' or 'huggingface')
            backend: Vector store backend ('chroma' or 'faiss')
        """
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.embedding_type = embedding_type
        self.backend = backend
        
        # Initialize embeddings
        self.embeddings = self._initialize_embeddings()
        
        # Initialize vector store
        self.vector_store = None
        
    def _initialize_embeddings(self):
        """
        Initialize the embedding model.
        
        Returns:
            Embedding model instance
        """
        if self.embedding_type == "openai":
            return OpenAIEmbeddings(
                model="text-embedding-ada-002"
            )
        elif self.embedding_type == "huggingface":
            return HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_kwargs={'device': 'cpu'},
                encode_kwargs={'normalize_embeddings': True}
            )
        else:
            raise ValueError(f"Unsupported embedding type: {self.embedding_type}")
    
    def create_vector_store(self, documents: List[Document]) -> None:
        """
        Create a new vector store from documents.
        
        Args:
            documents: List of Document objects to store
        """
        if not documents:
            raise ValueError("No documents provided")
        
        # Ensure persist directory exists
        os.makedirs(self.persist_directory, exist_ok=True)
        
        if self.backend == "chroma":
            self.vector_store = Chroma.from_documents(
                documents=documents,
                embedding=self.embeddings,
                persist_directory=self.persist_directory,
                collection_name=self.collection_name
            )
        elif self.backend == "faiss":
            self.vector_store = FAISS.from_documents(
                documents=documents,
                embedding=self.embeddings
            )
            # Save FAISS index
            self.vector_store.save_local(
                os.path.join(self.persist_directory, "faiss_index")
            )
        else:
            raise ValueError(f"Unsupported backend: {self.backend}")
        
        print(f"Vector store created with {len(documents)} documents")
    
    def load_vector_store(self) -> bool:
        """
        Load an existing vector store from disk.
        
        Returns:
            True if loaded successfully, False otherwise
        """
        try:
            if self.backend == "chroma":
                self.vector_store = Chroma(
                    persist_directory=self.persist_directory,
                    embedding_function=self.embeddings,
                    collection_name=self.collection_name
                )
            elif self.backend == "faiss":
                faiss_path = os.path.join(self.persist_directory, "faiss_index")
                self.vector_store = FAISS.load_local(
                    faiss_path,
                    self.embeddings,
                    allow_dangerous_deserialization=True
                )
            
            print("Vector store loaded successfully")
            return True
        except Exception as e:
            print(f"Error loading vector store: {str(e)}")
            return False
    
    def add_documents(self, documents: List[Document]) -> None:
        """
        Add new documents to an existing vector store.
        
        Args:
            documents: List of Document objects to add
        """
        if self.vector_store is None:
            raise ValueError("Vector store not initialized. Create or load first.")
        
        self.vector_store.add_documents(documents)
        
        # Persist changes
        if self.backend == "faiss":
            self.vector_store.save_local(
                os.path.join(self.persist_directory, "faiss_index")
            )
        
        print(f"Added {len(documents)} documents to vector store")
    
    def similarity_search(
        self,
        query: str,
        k: int = 4,
        filter_dict: Optional[Dict[str, Any]] = None
    ) -> List[Document]:
        """
        Perform similarity search on the vector store.
        
        Args:
            query: Search query string
            k: Number of results to return
            filter_dict: Optional metadata filter
            
        Returns:
            List of most similar Document objects
        """
        if self.vector_store is None:
            raise ValueError("Vector store not initialized. Create or load first.")
        
        if filter_dict and self.backend == "chroma":
            results = self.vector_store.similarity_search(
                query,
                k=k,
                filter=filter_dict
            )
        else:
            results = self.vector_store.similarity_search(query, k=k)
        
        return results
    
    def similarity_search_with_score(
        self,
        query: str,
        k: int = 4
    ) -> List[tuple]:
        """
        Perform similarity search and return scores.
        
        Args:
            query: Search query string
            k: Number of results to return
            
        Returns:
            List of (Document, score) tuples
        """
        if self.vector_store is None:
            raise ValueError("Vector store not initialized. Create or load first.")
        
        results = self.vector_store.similarity_search_with_score(query, k=k)
        return results
    
    def get_retriever(self, search_kwargs: Optional[Dict] = None):
        """
        Get a retriever interface for the vector store.
        
        Args:
            search_kwargs: Optional search parameters
            
        Returns:
            Retriever object
        """
        if self.vector_store is None:
            raise ValueError("Vector store not initialized. Create or load first.")
        
        search_kwargs = search_kwargs or {"k": 4}
        return self.vector_store.as_retriever(search_kwargs=search_kwargs)
    
    def delete_collection(self) -> None:
        """
        Delete the entire collection/index.
        """
        if self.backend == "chroma":
            client = chromadb.PersistentClient(path=self.persist_directory)
            client.delete_collection(self.collection_name)
            print(f"Collection '{self.collection_name}' deleted")
        elif self.backend == "faiss":
            faiss_path = os.path.join(self.persist_directory, "faiss_index")
            if os.path.exists(faiss_path):
                import shutil
                shutil.rmtree(faiss_path)
                print("FAISS index deleted")
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the vector store.
        
        Returns:
            Dictionary with collection statistics
        """
        stats = {
            "backend": self.backend,
            "embedding_type": self.embedding_type,
            "persist_directory": self.persist_directory
        }
        
        if self.backend == "chroma" and self.vector_store:
            try:
                collection = self.vector_store._collection
                stats["document_count"] = collection.count()
            except:
                stats["document_count"] = "Unknown"
        
        return stats


if __name__ == "__main__":
    # Example usage
    from document_loader import DocumentLoader
    
    # Initialize
    loader = DocumentLoader()
    vector_manager = VectorStoreManager(
        persist_directory="./data/chroma_db",
        embedding_type="huggingface"  # Use HuggingFace for free embeddings
    )
    
    # Example: Create vector store from documents
    # documents = loader.process_file("sample.pdf")
    # vector_manager.create_vector_store(documents)
    
    # Example: Search
    # results = vector_manager.similarity_search("binary search tree")
    # for doc in results:
    #     print(doc.page_content[:200])
