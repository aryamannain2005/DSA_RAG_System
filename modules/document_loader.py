"""
Document Ingestion & Parsing Module
Handles loading and chunking of DSA PDF/Text notes for processing.
"""

import os
from typing import List, Optional
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    DirectoryLoader,
    UnstructuredWordDocumentLoader
)
from langchain_core.documents import Document


class DocumentLoader:
    """
    Handles document loading and text chunking for the RAG pipeline.
    Supports PDF, TXT, and DOCX files.
    """
    
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        separators: Optional[List[str]] = None
    ):
        """
        Initialize the DocumentLoader.
        
        Args:
            chunk_size: Maximum size of each text chunk
            chunk_overlap: Overlap between consecutive chunks
            separators: Custom separators for text splitting
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or [
            "\n\n",  # Paragraph breaks
            "\n",    # Line breaks
            ". ",    # Sentence endings
            ", ",    # Clause breaks
            " ",     # Word breaks
            ""       # Character level
        ]
        
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=self.separators,
            length_function=len
        )
    
    def load_pdf(self, file_path: str) -> List[Document]:
        """
        Load a PDF file and return documents.
        
        Args:
            file_path: Path to the PDF file
            
        Returns:
            List of Document objects
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"PDF file not found: {file_path}")
        
        loader = PyPDFLoader(file_path)
        documents = loader.load()
        return documents
    
    def load_text(self, file_path: str) -> List[Document]:
        """
        Load a text file and return documents.
        
        Args:
            file_path: Path to the text file
            
        Returns:
            List of Document objects
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Text file not found: {file_path}")
        
        loader = TextLoader(file_path, encoding='utf-8')
        documents = loader.load()
        return documents
    
    def load_docx(self, file_path: str) -> List[Document]:
        """
        Load a Word document and return documents.
        
        Args:
            file_path: Path to the DOCX file
            
        Returns:
            List of Document objects
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"DOCX file not found: {file_path}")
        
        loader = UnstructuredWordDocumentLoader(file_path)
        documents = loader.load()
        return documents
    
    def load_directory(self, directory_path: str, glob_pattern: str = "**/*.pdf") -> List[Document]:
        """
        Load all matching files from a directory.
        
        Args:
            directory_path: Path to the directory
            glob_pattern: Pattern to match files
            
        Returns:
            List of Document objects
        """
        if not os.path.exists(directory_path):
            raise FileNotFoundError(f"Directory not found: {directory_path}")
        
        loader = DirectoryLoader(
            directory_path,
            glob=glob_pattern,
            loader_cls=PyPDFLoader
        )
        documents = loader.load()
        return documents
    
    def load_file(self, file_path: str) -> List[Document]:
        """
        Load a file based on its extension.
        
        Args:
            file_path: Path to the file
            
        Returns:
            List of Document objects
        """
        ext = os.path.splitext(file_path)[1].lower()
        
        if ext == '.pdf':
            return self.load_pdf(file_path)
        elif ext == '.txt':
            return self.load_text(file_path)
        elif ext in ['.docx', '.doc']:
            return self.load_docx(file_path)
        else:
            raise ValueError(f"Unsupported file format: {ext}")
    
    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """
        Split documents into smaller chunks.
        
        Args:
            documents: List of Document objects
            
        Returns:
            List of chunked Document objects
        """
        chunks = self.text_splitter.split_documents(documents)
        
        # Add chunk metadata
        for i, chunk in enumerate(chunks):
            chunk.metadata['chunk_id'] = i
            chunk.metadata['chunk_size'] = len(chunk.page_content)
        
        return chunks
    
    def process_file(self, file_path: str) -> List[Document]:
        """
        Load and chunk a file in one step.
        
        Args:
            file_path: Path to the file
            
        Returns:
            List of chunked Document objects
        """
        documents = self.load_file(file_path)
        chunks = self.chunk_documents(documents)
        return chunks
    
    def process_multiple_files(self, file_paths: List[str]) -> List[Document]:
        """
        Process multiple files and return all chunks.
        
        Args:
            file_paths: List of file paths
            
        Returns:
            List of all chunked Document objects
        """
        all_chunks = []
        
        for file_path in file_paths:
            try:
                chunks = self.process_file(file_path)
                all_chunks.extend(chunks)
            except Exception as e:
                print(f"Error processing {file_path}: {str(e)}")
        
        return all_chunks


if __name__ == "__main__":
    # Example usage
    loader = DocumentLoader(chunk_size=1000, chunk_overlap=200)
    
    # Test with a sample file
    # chunks = loader.process_file("sample.pdf")
    # print(f"Created {len(chunks)} chunks")
