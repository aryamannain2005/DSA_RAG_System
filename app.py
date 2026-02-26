"""
DSA RAG System - Streamlit Web Application
Automated RAG-Based Data Structures & Algorithms Q&A System
"""

import os
import sys
import time
import streamlit as st
from dotenv import load_dotenv

# Add modules to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from modules.retriever import RAGRetriever
from modules.logger import QueryLogger

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="DSA Q&A Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #1E88E5;
        color: white;
    }
    .source-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .metric-card {
        background-color: #ffffff;
        padding: 1rem;
        border-radius: 0.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)


def initialize_session_state():
    """Initialize session state variables."""
    if 'rag_system' not in st.session_state:
        st.session_state.rag_system = None
    if 'logger' not in st.session_state:
        st.session_state.logger = QueryLogger(log_directory="./logs")
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    if 'documents_loaded' not in st.session_state:
        st.session_state.documents_loaded = False


def init_rag_system(embedding_type: str = "huggingface", provider: str = "groq", model_name: str = "llama-3.3-70b-versatile"):
    """Initialize the RAG system."""
    # Reinitialize if provider or model changed
    if (st.session_state.rag_system is None or 
        getattr(st.session_state, 'current_provider', None) != provider or
        getattr(st.session_state, 'current_model', None) != model_name):
        
        st.session_state.rag_system = RAGRetriever(
            persist_directory="./data/chroma_db",
            embedding_type=embedding_type,
            model_name=model_name,
            provider=provider
        )
        st.session_state.current_provider = provider
        st.session_state.current_model = model_name
        
        # Try to load existing vector store
        if st.session_state.rag_system.load_existing_store():
            st.session_state.documents_loaded = True


def render_sidebar():
    """Render the sidebar with configuration and file upload."""
    with st.sidebar:
        st.markdown("## ⚙️ Configuration")
        
        # LLM Provider selection
        llm_provider = st.selectbox(
            "LLM Provider",
            ["groq", "openai"],
            index=0,
            help="Select your LLM provider"
        )
        
        # API Key input based on provider
        if llm_provider == "groq":
            api_key = st.text_input(
                "Groq API Key",
                type="password",
                value=os.getenv("GROQ_API_KEY", ""),
                help="Enter your Groq API key (get it from console.groq.com)"
            )
            if api_key:
                os.environ["GROQ_API_KEY"] = api_key
            
            # Groq model selection
            model_name = st.selectbox(
                "Groq Model",
                ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "mixtral-8x7b-32768", "gemma2-9b-it"],
                index=0,
                help="Select Groq model"
            )
        else:
            api_key = st.text_input(
                "OpenAI API Key",
                type="password",
                value=os.getenv("OPENAI_API_KEY", ""),
                help="Enter your OpenAI API key"
            )
            if api_key:
                os.environ["OPENAI_API_KEY"] = api_key
            
            model_name = st.selectbox(
                "OpenAI Model",
                ["gpt-3.5-turbo", "gpt-4", "gpt-4-turbo"],
                index=0,
                help="Select OpenAI model"
            )
        
        st.markdown("---")
        
        # Embedding selection
        embedding_type = st.selectbox(
            "Embedding Model",
            ["huggingface", "openai"],
            index=0,
            help="HuggingFace is free, OpenAI requires API key"
        )
        
        # Store provider and model in session state
        st.session_state.llm_provider = llm_provider
        st.session_state.model_name = model_name
        
        # Initialize RAG system
        init_rag_system(embedding_type, llm_provider, model_name)
        
        st.markdown("---")
        st.markdown("## 📁 Document Upload")
        
        # File uploader
        uploaded_files = st.file_uploader(
            "Upload DSA Notes",
            type=["pdf", "txt", "docx"],
            accept_multiple_files=True,
            help="Upload your DSA study materials"
        )
        
        if uploaded_files:
            if st.button("📥 Process Documents", use_container_width=True):
                process_uploaded_files(uploaded_files)
        
        # Show document status
        if st.session_state.documents_loaded:
            st.success("✅ Documents loaded and ready!")
            stats = st.session_state.rag_system.get_stats()
            if "document_count" in stats:
                st.info(f"📊 {stats['document_count']} chunks indexed")
        else:
            st.warning("⚠️ No documents loaded yet")
        
        st.markdown("---")
        
        # Clear data button
        if st.button("🗑️ Clear All Data", use_container_width=True):
            if st.session_state.rag_system:
                st.session_state.rag_system.clear_store()
                st.session_state.documents_loaded = False
                st.session_state.chat_history = []
                st.rerun()


def process_uploaded_files(uploaded_files):
    """Process uploaded files and add to vector store."""
    with st.spinner("Processing documents..."):
        # Save uploaded files temporarily
        temp_dir = "./uploads"
        os.makedirs(temp_dir, exist_ok=True)
        
        file_paths = []
        for uploaded_file in uploaded_files:
            file_path = os.path.join(temp_dir, uploaded_file.name)
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            file_paths.append(file_path)
        
        # Ingest documents
        try:
            num_chunks = st.session_state.rag_system.ingest_documents(file_paths)
            st.session_state.documents_loaded = True
            st.success(f"✅ Processed {len(file_paths)} files into {num_chunks} chunks!")
        except Exception as e:
            st.error(f"Error processing documents: {str(e)}")


def render_chat_interface():
    """Render the main chat interface."""
    st.markdown('<p class="main-header">🧠 DSA Q&A Assistant</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Ask questions about Data Structures & Algorithms</p>', unsafe_allow_html=True)
    
    # Query type selector
    col1, col2 = st.columns([3, 1])
    with col2:
        query_type = st.selectbox(
            "Query Type",
            ["Auto-detect", "General Q&A", "Code Generation", "Complexity Analysis", "Comparison"],
            help="Select the type of question or let the system auto-detect"
        )
    
    # Chat input
    user_question = st.chat_input("Ask a DSA question...")
    
    # Display chat history
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and "sources" in message:
                with st.expander("📚 View Sources"):
                    for i, source in enumerate(message["sources"], 1):
                        st.markdown(f"**Source {i}:**")
                        st.markdown(f"```\n{source.get('content', 'N/A')}\n```")
    
    # Process new question
    if user_question:
        # Add user message to history
        st.session_state.chat_history.append({
            "role": "user",
            "content": user_question
        })
        
        with st.chat_message("user"):
            st.markdown(user_question)
        
        # Generate response
        with st.chat_message("assistant"):
            if not st.session_state.documents_loaded:
                response = "⚠️ Please upload some DSA documents first before asking questions."
                st.markdown(response)
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": response
                })
            elif (st.session_state.get('llm_provider') == 'groq' and not os.getenv("GROQ_API_KEY")) or \
                 (st.session_state.get('llm_provider') == 'openai' and not os.getenv("OPENAI_API_KEY")):
                provider = st.session_state.get('llm_provider', 'groq').upper()
                response = f"⚠️ Please enter your {provider} API key in the sidebar to enable Q&A."
                st.markdown(response)
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": response
                })
            else:
                with st.spinner("Thinking..."):
                    start_time = time.time()
                    
                    try:
                        # Get response from RAG system
                        result = st.session_state.rag_system.query(user_question)
                        response_time = time.time() - start_time
                        
                        # Display answer
                        st.markdown(result["answer"])
                        
                        # Display sources
                        if result.get("sources"):
                            with st.expander("📚 View Sources"):
                                for i, source in enumerate(result["sources"], 1):
                                    st.markdown(f"**Source {i}:**")
                                    st.markdown(f"```\n{source.get('content', 'N/A')}\n```")
                        
                        # Log the query
                        query_id = st.session_state.logger.log_query(
                            question=user_question,
                            answer=result["answer"],
                            sources=result.get("sources", []),
                            query_type=result.get("query_type", "qa"),
                            response_time=response_time
                        )
                        
                        # Add to chat history
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": result["answer"],
                            "sources": result.get("sources", []),
                            "query_id": query_id
                        })
                        
                        # Show response time
                        st.caption(f"⏱️ Response time: {response_time:.2f}s")
                        
                    except Exception as e:
                        error_msg = f"❌ Error: {str(e)}"
                        st.error(error_msg)
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": error_msg
                        })


def render_analytics_tab():
    """Render the analytics dashboard."""
    st.markdown("## 📊 Analytics Dashboard")
    
    analytics = st.session_state.logger.get_analytics()
    
    if analytics.get("total_queries", 0) == 0:
        st.info("No queries logged yet. Start asking questions to see analytics!")
        return
    
    # Metrics row
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Queries", analytics.get("total_queries", 0))
    
    with col2:
        avg_time = analytics.get("average_response_time")
        st.metric("Avg Response Time", f"{avg_time:.2f}s" if avg_time else "N/A")
    
    with col3:
        st.metric("Total Feedback", analytics.get("total_feedback", 0))
    
    with col4:
        avg_rating = analytics.get("average_rating")
        st.metric("Avg Rating", f"{avg_rating:.1f}/5" if avg_rating else "N/A")
    
    st.markdown("---")
    
    # Query type distribution
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### Query Type Distribution")
        type_dist = analytics.get("query_type_distribution", {})
        if type_dist:
            import pandas as pd
            df = pd.DataFrame(list(type_dist.items()), columns=["Type", "Count"])
            st.bar_chart(df.set_index("Type"))
    
    with col2:
        st.markdown("### Popular Topics")
        topics = st.session_state.logger.get_popular_topics(top_n=10)
        if topics:
            for topic in topics:
                st.write(f"• **{topic['topic']}**: {topic['count']} queries")
    
    st.markdown("---")
    
    # Recent queries
    st.markdown("### Recent Queries")
    history = st.session_state.logger.get_query_history(limit=10)
    
    for entry in reversed(history):
        with st.expander(f"📝 {entry['question'][:50]}..."):
            st.markdown(f"**Question:** {entry['question']}")
            st.markdown(f"**Type:** {entry['query_type']}")
            st.markdown(f"**Time:** {entry['timestamp']}")
            if entry.get('response_time'):
                st.markdown(f"**Response Time:** {entry['response_time']:.2f}s")


def render_history_tab():
    """Render the query history tab."""
    st.markdown("## 📜 Query History")
    
    # Search functionality
    search_term = st.text_input("🔍 Search queries", placeholder="Enter search term...")
    
    if search_term:
        history = st.session_state.logger.search_history(search_term)
    else:
        history = st.session_state.logger.get_query_history()
    
    if not history:
        st.info("No queries in history yet.")
        return
    
    st.markdown(f"**Total queries:** {len(history)}")
    
    # Display history
    for entry in reversed(history):
        with st.expander(f"📝 {entry['question'][:60]}..."):
            col1, col2 = st.columns([3, 1])
            
            with col1:
                st.markdown(f"**Question:**\n{entry['question']}")
                st.markdown(f"**Answer:**\n{entry['answer'][:500]}..." if len(entry['answer']) > 500 else f"**Answer:**\n{entry['answer']}")
            
            with col2:
                st.markdown(f"**Type:** {entry['query_type']}")
                st.markdown(f"**Time:** {entry['timestamp'][:19]}")
                
                # Feedback buttons
                if not entry.get('feedback'):
                    st.markdown("**Rate this answer:**")
                    rating = st.slider(
                        "Rating",
                        1, 5, 3,
                        key=f"rating_{entry['query_id']}",
                        label_visibility="collapsed"
                    )
                    if st.button("Submit", key=f"submit_{entry['query_id']}"):
                        st.session_state.logger.add_feedback(entry['query_id'], rating)
                        st.success("Feedback submitted!")
                        st.rerun()
                else:
                    st.markdown(f"**Rating:** {'⭐' * entry['feedback']['rating']}")
    
    # Export button
    st.markdown("---")
    if st.button("📥 Export to CSV"):
        csv_path = st.session_state.logger.export_to_csv()
        st.success(f"Exported to: {csv_path}")


def main():
    """Main application entry point."""
    initialize_session_state()
    render_sidebar()
    
    # Main content tabs
    tab1, tab2, tab3 = st.tabs(["💬 Chat", "📊 Analytics", "📜 History"])
    
    with tab1:
        render_chat_interface()
    
    with tab2:
        render_analytics_tab()
    
    with tab3:
        render_history_tab()


if __name__ == "__main__":
    main()
