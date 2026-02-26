"""
Prompt Engineering & GPT Integration Module
Crafts context-aware prompts to generate accurate DSA solutions.
Includes solution validation and formatting.
"""

import os
import re
from typing import List, Optional, Dict, Any
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
# Removed deprecated imports - using LCEL instead


class LLMHandler:
    """
    Handles GPT API integration with specialized prompts for DSA queries.
    Includes code validation and formatting capabilities.
    """
    
    def __init__(
        self,
        model_name: str = "llama-3.3-70b-versatile",
        temperature: float = 0.1,
        max_tokens: int = 2000,
        provider: str = "groq"
    ):
        """
        Initialize the LLM Handler.
        
        Args:
            model_name: Model to use
            temperature: Sampling temperature (lower = more deterministic)
            max_tokens: Maximum tokens in response
            provider: LLM provider ('groq' or 'openai')
        """
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.provider = provider
        
        # Initialize the LLM based on provider
        if provider == "groq":
            self.llm = ChatGroq(
                model_name=self.model_name,
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )
        else:
            self.llm = ChatOpenAI(
                model_name=self.model_name,
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )
        
        # Initialize prompt templates
        self._setup_prompts()
    
    def _setup_prompts(self):
        """
        Set up specialized prompt templates for DSA queries.
        """
        # Main DSA Q&A prompt
        self.dsa_qa_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an expert Data Structures and Algorithms (DSA) tutor and programmer.
Your role is to provide clear, accurate, and educational answers about DSA concepts.

When answering questions:
1. Use the provided context from the study materials as your primary source
2. Explain concepts clearly with examples when helpful
3. If providing code, include comments and explain the logic
4. Always mention time and space complexity when relevant
5. If the context doesn't contain enough information, say so clearly

Context from study materials:
{context}
"""),
            ("human", "{question}")
        ])
        
        # Code generation prompt
        self.code_generation_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an expert programmer specializing in Data Structures and Algorithms.
Generate clean, efficient, and well-documented code based on the user's request.

Guidelines:
1. Write code in the requested language (default: Python)
2. Include detailed comments explaining the logic
3. Add time complexity: O(?) and space complexity: O(?)
4. Handle edge cases appropriately
5. Follow best coding practices and naming conventions

Reference context:
{context}
"""),
            ("human", "{question}")
        ])
        
        # Complexity analysis prompt
        self.complexity_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an expert in algorithm analysis.
Analyze the time and space complexity of algorithms and code snippets.

Provide:
1. Time Complexity with Big-O notation
2. Space Complexity with Big-O notation
3. Best, Average, and Worst case scenarios if applicable
4. Clear explanation of how you derived the complexity

Context:
{context}
"""),
            ("human", "{question}")
        ])
        
        # Comparison prompt
        self.comparison_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a DSA expert who excels at comparing different approaches.
Compare algorithms, data structures, or solutions objectively.

Include:
1. Time and space complexity comparison
2. Use cases for each approach
3. Pros and cons
4. When to use which approach

Context:
{context}
"""),
            ("human", "{question}")
        ])
    
    def generate_answer(
        self,
        question: str,
        context: str,
        prompt_type: str = "qa"
    ) -> str:
        """
        Generate an answer using the appropriate prompt template.
        
        Args:
            question: User's question
            context: Retrieved context from documents
            prompt_type: Type of prompt ('qa', 'code', 'complexity', 'comparison')
            
        Returns:
            Generated answer string
        """
        # Select appropriate prompt
        prompt_map = {
            "qa": self.dsa_qa_prompt,
            "code": self.code_generation_prompt,
            "complexity": self.complexity_prompt,
            "comparison": self.comparison_prompt
        }
        
        prompt = prompt_map.get(prompt_type, self.dsa_qa_prompt)
        
        # Create the chain and invoke
        chain = prompt | self.llm
        response = chain.invoke({
            "context": context,
            "question": question
        })
        
        return response.content
    
    def generate_with_sources(
        self,
        question: str,
        documents: List[Document]
    ) -> Dict[str, Any]:
        """
        Generate an answer and include source information.
        
        Args:
            question: User's question
            documents: List of retrieved documents
            
        Returns:
            Dictionary with answer and sources
        """
        # Combine document contents
        context = "\n\n---\n\n".join([
            f"Source {i+1} (Page {doc.metadata.get('page', 'N/A')}):\n{doc.page_content}"
            for i, doc in enumerate(documents)
        ])
        
        # Detect query type
        prompt_type = self._detect_query_type(question)
        
        # Generate answer
        answer = self.generate_answer(question, context, prompt_type)
        
        # Format sources
        sources = [
            {
                "content": doc.page_content[:200] + "...",
                "metadata": doc.metadata
            }
            for doc in documents
        ]
        
        return {
            "answer": answer,
            "sources": sources,
            "query_type": prompt_type
        }
    
    def _detect_query_type(self, question: str) -> str:
        """
        Detect the type of query to select appropriate prompt.
        
        Args:
            question: User's question
            
        Returns:
            Query type string
        """
        question_lower = question.lower()
        
        # Code generation keywords
        code_keywords = [
            "write code", "implement", "code for", "program",
            "function to", "algorithm for", "write a", "create a function"
        ]
        
        # Complexity keywords
        complexity_keywords = [
            "complexity", "big o", "time complexity", "space complexity",
            "analyze", "efficiency", "performance"
        ]
        
        # Comparison keywords
        comparison_keywords = [
            "compare", "difference between", "vs", "versus",
            "better", "which is", "pros and cons"
        ]
        
        if any(kw in question_lower for kw in code_keywords):
            return "code"
        elif any(kw in question_lower for kw in complexity_keywords):
            return "complexity"
        elif any(kw in question_lower for kw in comparison_keywords):
            return "comparison"
        else:
            return "qa"
    
    def validate_code(self, code: str, language: str = "python") -> Dict[str, Any]:
        """
        Validate code syntax and provide feedback.
        
        Args:
            code: Code string to validate
            language: Programming language
            
        Returns:
            Validation result dictionary
        """
        result = {
            "is_valid": True,
            "errors": [],
            "warnings": []
        }
        
        if language.lower() == "python":
            try:
                compile(code, "<string>", "exec")
            except SyntaxError as e:
                result["is_valid"] = False
                result["errors"].append(f"Syntax error at line {e.lineno}: {e.msg}")
        
        # Check for common issues
        if "import" not in code and any(lib in code for lib in ["numpy", "pandas", "collections"]):
            result["warnings"].append("Missing import statements")
        
        return result
    
    def format_code_response(self, response: str) -> str:
        """
        Format code blocks in the response for better display.
        
        Args:
            response: Raw response string
            
        Returns:
            Formatted response string
        """
        # Ensure code blocks are properly formatted
        # Add language hints if missing
        formatted = re.sub(
            r'```\n',
            '```python\n',
            response
        )
        
        return formatted
    
    def extract_complexity(self, response: str) -> Dict[str, str]:
        """
        Extract complexity information from a response.
        
        Args:
            response: Response string containing complexity info
            
        Returns:
            Dictionary with time and space complexity
        """
        complexity = {
            "time": "Not specified",
            "space": "Not specified"
        }
        
        # Pattern matching for complexity
        time_pattern = r'[Tt]ime [Cc]omplexity[:\s]*O\([^)]+\)'
        space_pattern = r'[Ss]pace [Cc]omplexity[:\s]*O\([^)]+\)'
        
        time_match = re.search(time_pattern, response)
        space_match = re.search(space_pattern, response)
        
        if time_match:
            complexity["time"] = time_match.group()
        if space_match:
            complexity["space"] = space_match.group()
        
        return complexity


if __name__ == "__main__":
    # Example usage
    handler = LLMHandler()
    
    # Test query type detection
    test_queries = [
        "What is a binary search tree?",
        "Write code for merge sort",
        "What is the time complexity of quicksort?",
        "Compare arrays vs linked lists"
    ]
    
    for query in test_queries:
        query_type = handler._detect_query_type(query)
        print(f"Query: {query}")
        print(f"Type: {query_type}\n")
