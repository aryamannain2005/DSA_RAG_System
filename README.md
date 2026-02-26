# 🧠 DSA RAG System

**Automated RAG-Based Data Structures & Algorithms Q&A System**

An intelligent question-answering system that uses Retrieval-Augmented Generation (RAG) to help students learn Data Structures and Algorithms by dynamically retrieving relevant content from uploaded study materials and generating accurate, context-aware answers.

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.31+-red.svg)
![LangChain](https://img.shields.io/badge/LangChain-0.1+-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

## 📋 Table of Contents

- [Features](#-features)
- [System Architecture](#-system-architecture)
- [Installation](#-installation)
- [Usage](#-usage)
- [Project Structure](#-project-structure)
- [Modules](#-modules)
- [Technology Stack](#-technology-stack)
- [Screenshots](#-screenshots)
- [Contributing](#-contributing)
- [License](#-license)

## ✨ Features

- **📄 Document Ingestion**: Upload PDF, TXT, or DOCX files containing DSA notes
- **🔍 Intelligent Retrieval**: Vector-based similarity search for relevant content
- **🤖 AI-Powered Answers**: GPT-generated responses with context from your materials
- **💻 Code Generation**: Get Python/C++ implementations with complexity analysis
- **📊 Analytics Dashboard**: Track queries, response times, and popular topics
- **📝 Query History**: Review past questions and answers with feedback system
- **🎯 Multiple Query Types**: Auto-detects Q&A, code generation, complexity analysis, and comparisons

## 🏗 System Architecture

```
User Question → Document Ingestion → Vector Search → GPT API → Generate Answer → Store Result
```

### Pipeline Flow:

1. **Document Ingestion**: PDF/Text files are loaded and chunked
2. **Embedding Generation**: Text chunks are converted to vector embeddings
3. **Vector Storage**: Embeddings stored in ChromaDB for fast retrieval
4. **Query Processing**: User questions are embedded and matched against stored vectors
5. **Context Retrieval**: Most relevant chunks are retrieved
6. **Answer Generation**: GPT generates answers using retrieved context
7. **Logging**: Queries and responses are logged for analytics

## 🚀 Installation

### Prerequisites

- Python 3.9 or higher
- OpenAI API key (for GPT integration)

### Step 1: Clone the Repository

```bash
git clone https://github.com/yourusername/DSA_RAG_System.git
cd DSA_RAG_System
```

### Step 2: Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Configure Environment

```bash
cp .env.template .env
# Edit .env and add your OpenAI API key
```

### Step 5: Run the Application

```bash
streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`

## 📖 Usage

### 1. Upload Documents

- Click on "Document Upload" in the sidebar
- Upload your DSA notes (PDF, TXT, or DOCX)
- Click "Process Documents" to ingest them

### 2. Ask Questions

- Type your question in the chat input
- The system will automatically detect the query type
- View the generated answer along with source references

### 3. Example Queries

```
"What is a binary search tree?"
"Write code for merge sort in Python"
"What is the time complexity of quicksort?"
"Compare arrays vs linked lists"
"Explain Dijkstra's algorithm with an example"
```

### 4. View Analytics

- Navigate to the "Analytics" tab
- View query statistics, popular topics, and response times

## 📁 Project Structure

```
DSA_RAG_System/
├── app.py                 # Main Streamlit application
├── requirements.txt       # Python dependencies
├── .env.template         # Environment variables template
├── README.md             # Project documentation
├── modules/
│   ├── __init__.py       # Module exports
│   ├── document_loader.py # Document ingestion & parsing
│   ├── vector_store.py   # Vector database management
│   ├── llm_handler.py    # GPT API integration
│   ├── retriever.py      # RAG pipeline orchestration
│   └── logger.py         # Query logging & analytics
├── data/
│   ├── chroma_db/        # Vector store persistence
│   └── sample_dsa_notes.txt # Sample DSA notes
├── logs/
│   ├── query_history.json # Query logs
│   └── system.log        # System logs
└── uploads/              # Uploaded documents
```

## 🔧 Modules

### 1. Document Loader (`document_loader.py`)
- Loads PDF, TXT, and DOCX files
- Chunks documents with configurable size and overlap
- Supports directory-level ingestion

### 2. Vector Store (`vector_store.py`)
- Manages ChromaDB/FAISS vector databases
- Supports OpenAI and HuggingFace embeddings
- Provides similarity search with scores

### 3. LLM Handler (`llm_handler.py`)
- Integrates with OpenAI GPT API
- Specialized prompts for DSA queries
- Code validation and formatting
- Complexity extraction

### 4. RAG Retriever (`retriever.py`)
- Orchestrates the full RAG pipeline
- Combines retrieval with generation
- Handles document ingestion workflow

### 5. Query Logger (`logger.py`)
- Logs all queries and responses
- Provides analytics and statistics
- Supports feedback collection
- Export to CSV functionality

## 🛠 Technology Stack

| Component | Technology |
|-----------|------------|
| Language | Python 3.9+ |
| Orchestration | LangChain |
| AI Model | OpenAI GPT-3.5/4 |
| Vector Store | ChromaDB / FAISS |
| Embeddings | OpenAI / HuggingFace |
| Web Framework | Streamlit |
| Document Parsing | PyPDF, python-docx |
| Logging | Loguru |

## 📸 Screenshots

### Chat Interface
![Chat Interface](screenshots/chat.png)

### Analytics Dashboard
![Analytics](screenshots/analytics.png)

### Query History
![History](screenshots/history.png)

## 🔮 Future Enhancements

- [ ] Support for more file formats (Markdown, HTML)
- [ ] Multi-language code generation (Java, C++, JavaScript)
- [ ] Voice input for questions
- [ ] Export answers to PDF
- [ ] Collaborative features for study groups
- [ ] Integration with LeetCode/HackerRank problems

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👨‍💻 Author

**Aryaman Nain**

## 🙏 Acknowledgments

- OpenAI for GPT API
- LangChain for the RAG framework
- Streamlit for the web interface
- ChromaDB for vector storage

---

⭐ Star this repository if you found it helpful!
