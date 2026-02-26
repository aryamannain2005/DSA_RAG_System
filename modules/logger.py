"""
Result Analytics & Logging Module
Maintains a history of questions and generated responses.
Provides analytics on query patterns and system usage.
"""

import os
import json
from datetime import datetime
from typing import List, Dict, Any, Optional
import pandas as pd
from loguru import logger


class QueryLogger:
    """
    Handles logging of queries, responses, and system analytics.
    Stores data in JSON format for easy analysis.
    """
    
    def __init__(
        self,
        log_directory: str = "./logs",
        log_file: str = "query_history.json",
        enable_file_logging: bool = True
    ):
        """
        Initialize the QueryLogger.
        
        Args:
            log_directory: Directory to store logs
            log_file: Name of the query history file
            enable_file_logging: Whether to enable file logging
        """
        self.log_directory = log_directory
        self.log_file = log_file
        self.history_path = os.path.join(log_directory, log_file)
        self.enable_file_logging = enable_file_logging
        
        # Ensure log directory exists
        os.makedirs(log_directory, exist_ok=True)
        
        # Initialize query history
        self.query_history: List[Dict[str, Any]] = []
        
        # Load existing history if available
        self._load_history()
        
        # Setup loguru for system logging
        if enable_file_logging:
            self._setup_loguru()
    
    def _setup_loguru(self):
        """
        Configure loguru for system logging.
        """
        log_path = os.path.join(self.log_directory, "system.log")
        logger.add(
            log_path,
            rotation="10 MB",
            retention="30 days",
            level="INFO",
            format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}"
        )
    
    def _load_history(self):
        """
        Load existing query history from file.
        """
        if os.path.exists(self.history_path):
            try:
                with open(self.history_path, 'r') as f:
                    self.query_history = json.load(f)
                logger.info(f"Loaded {len(self.query_history)} historical queries")
            except Exception as e:
                logger.error(f"Error loading history: {str(e)}")
                self.query_history = []
    
    def _save_history(self):
        """
        Save query history to file.
        """
        try:
            with open(self.history_path, 'w') as f:
                json.dump(self.query_history, f, indent=2, default=str)
        except Exception as e:
            logger.error(f"Error saving history: {str(e)}")
    
    def log_query(
        self,
        question: str,
        answer: str,
        sources: List[Dict[str, Any]],
        query_type: str,
        response_time: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Log a query and its response.
        
        Args:
            question: User's question
            answer: Generated answer
            sources: List of source documents used
            query_type: Type of query (qa, code, complexity, comparison)
            response_time: Time taken to generate response (seconds)
            metadata: Additional metadata
            
        Returns:
            Query ID
        """
        query_id = f"q_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{len(self.query_history)}"
        
        log_entry = {
            "query_id": query_id,
            "timestamp": datetime.now().isoformat(),
            "question": question,
            "answer": answer,
            "sources": sources,
            "query_type": query_type,
            "response_time": response_time,
            "metadata": metadata or {},
            "feedback": None
        }
        
        self.query_history.append(log_entry)
        self._save_history()
        
        logger.info(f"Query logged: {query_id} - Type: {query_type}")
        
        return query_id
    
    def add_feedback(
        self,
        query_id: str,
        rating: int,
        comment: Optional[str] = None
    ) -> bool:
        """
        Add user feedback to a query.
        
        Args:
            query_id: ID of the query
            rating: Rating (1-5)
            comment: Optional feedback comment
            
        Returns:
            True if feedback added successfully
        """
        for entry in self.query_history:
            if entry["query_id"] == query_id:
                entry["feedback"] = {
                    "rating": rating,
                    "comment": comment,
                    "timestamp": datetime.now().isoformat()
                }
                self._save_history()
                logger.info(f"Feedback added for query: {query_id}")
                return True
        
        logger.warning(f"Query not found: {query_id}")
        return False
    
    def get_query_history(
        self,
        limit: Optional[int] = None,
        query_type: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Get query history with optional filtering.
        
        Args:
            limit: Maximum number of entries to return
            query_type: Filter by query type
            
        Returns:
            List of query entries
        """
        history = self.query_history
        
        if query_type:
            history = [q for q in history if q["query_type"] == query_type]
        
        if limit:
            history = history[-limit:]
        
        return history
    
    def get_analytics(self) -> Dict[str, Any]:
        """
        Get analytics summary of all queries.
        
        Returns:
            Dictionary with analytics data
        """
        if not self.query_history:
            return {
                "total_queries": 0,
                "message": "No queries logged yet"
            }
        
        # Convert to DataFrame for analysis
        df = pd.DataFrame(self.query_history)
        
        # Query type distribution
        type_counts = df["query_type"].value_counts().to_dict()
        
        # Time-based analytics
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["date"] = df["timestamp"].dt.date
        daily_counts = df.groupby("date").size().to_dict()
        daily_counts = {str(k): v for k, v in daily_counts.items()}
        
        # Response time analytics
        response_times = df["response_time"].dropna()
        avg_response_time = response_times.mean() if len(response_times) > 0 else None
        
        # Feedback analytics
        feedback_entries = [q for q in self.query_history if q.get("feedback")]
        avg_rating = None
        if feedback_entries:
            ratings = [q["feedback"]["rating"] for q in feedback_entries]
            avg_rating = sum(ratings) / len(ratings)
        
        analytics = {
            "total_queries": len(self.query_history),
            "query_type_distribution": type_counts,
            "daily_query_counts": daily_counts,
            "average_response_time": avg_response_time,
            "total_feedback": len(feedback_entries),
            "average_rating": avg_rating,
            "first_query_date": df["timestamp"].min().isoformat() if len(df) > 0 else None,
            "last_query_date": df["timestamp"].max().isoformat() if len(df) > 0 else None
        }
        
        return analytics
    
    def get_popular_topics(self, top_n: int = 10) -> List[Dict[str, Any]]:
        """
        Get most frequently asked topics/keywords.
        
        Args:
            top_n: Number of top topics to return
            
        Returns:
            List of popular topics with counts
        """
        from collections import Counter
        import re
        
        # Extract keywords from questions
        all_words = []
        stop_words = {'what', 'is', 'the', 'a', 'an', 'how', 'to', 'in', 'of', 'for', 'and', 'or', 'can', 'you', 'explain', 'me', 'write'}
        
        for entry in self.query_history:
            words = re.findall(r'\b\w+\b', entry["question"].lower())
            words = [w for w in words if w not in stop_words and len(w) > 2]
            all_words.extend(words)
        
        word_counts = Counter(all_words).most_common(top_n)
        
        return [{"topic": word, "count": count} for word, count in word_counts]
    
    def export_to_csv(self, output_path: Optional[str] = None) -> str:
        """
        Export query history to CSV.
        
        Args:
            output_path: Path for the CSV file
            
        Returns:
            Path to the exported file
        """
        if not output_path:
            output_path = os.path.join(self.log_directory, "query_history.csv")
        
        df = pd.DataFrame(self.query_history)
        df.to_csv(output_path, index=False)
        
        logger.info(f"History exported to: {output_path}")
        return output_path
    
    def clear_history(self) -> None:
        """
        Clear all query history.
        """
        self.query_history = []
        self._save_history()
        logger.info("Query history cleared")
    
    def search_history(
        self,
        search_term: str,
        search_in: str = "question"
    ) -> List[Dict[str, Any]]:
        """
        Search through query history.
        
        Args:
            search_term: Term to search for
            search_in: Field to search in ('question' or 'answer')
            
        Returns:
            List of matching entries
        """
        search_term = search_term.lower()
        results = []
        
        for entry in self.query_history:
            if search_term in entry.get(search_in, "").lower():
                results.append(entry)
        
        return results


if __name__ == "__main__":
    # Example usage
    query_logger = QueryLogger(log_directory="./logs")
    
    # Log a sample query
    query_id = query_logger.log_query(
        question="What is a binary search tree?",
        answer="A binary search tree is a data structure...",
        sources=[{"page": 1, "file": "dsa_notes.pdf"}],
        query_type="qa",
        response_time=1.5
    )
    
    print(f"Logged query: {query_id}")
    
    # Get analytics
    analytics = query_logger.get_analytics()
    print(f"Analytics: {analytics}")
