# Multilingual RAG System for Bengali Literature

A sophisticated Retrieval-Augmented Generation (RAG) system that processes Bengali literature (HSC Bangla 1st Paper) and provides accurate answers to questions in both English and Bengali languages.

## 🎯 Core Features

- **Multilingual Support**: Seamless handling of English and Bengali queries
- **Intelligent Document Processing**: Advanced PDF text extraction with Bengali text optimization
- **Smart Chunking**: Context-aware chunking strategy preserving semantic meaning
- **Hybrid Vector Search**: Optimized retrieval with similarity scoring and result diversification
- **Memory Management**: Short-term conversation history and long-term document corpus
- **RAG Evaluation**: Comprehensive evaluation metrics (groundedness, relevance, accuracy)
- **REST API**: Production-ready FastAPI with CORS support
- **Web Interface**: User-friendly Streamlit application

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- GitHub AI token (for LLM access)

### Setup Guide

1. **Clone Repository**
   ```bash
   git clone https://github.com/Tanvir-Shakil-Joy/AI-Engineer-Level-1-Technical-Assessment.git
   cd AI-Engineer-Level-1-Technical-Assessment
   ```

2. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Environment Configuration**
   Create `.env` file in project root:
   ```env
   GITHUB_TOKEN=your_github_token_here
   GITHUB_ENDPOINT=https://models.github.ai/inference
   LLM_MODEL=openai/gpt-4.1-nano
   EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
   SITE_URL=http://localhost:8501
   SITE_NAME=Multilingual RAG System
   ```

4. **Run Application**

   **Option A: Web Interface**
   ```bash
   python run_streamlit.py
   # Access: http://localhost:8501
   ```

   **Option B: REST API**
   ```bash
   python run_api.py
   # API: http://localhost:8000
   # Docs: http://localhost:8000/docs
   ```

   **Option C: Complete System with Evaluation**
   ```bash
   python main.py
   ```

   **Option D: Test Sample Cases**
   ```bash
   python test_requirements.py
   ```

## 🛠️ Tools, Libraries & Packages

### Core Dependencies
- **FastAPI**: Modern web framework for building APIs
- **Streamlit**: Web application framework for ML/AI projects
- **LangChain**: Framework for developing LLM applications
- **FAISS**: Facebook AI Similarity Search for vector storage
- **Sentence Transformers**: State-of-the-art sentence embeddings
- **PyPDF2**: PDF text extraction library
- **OpenAI**: LLM integration via GitHub AI
- **Uvicorn**: ASGI server for FastAPI

### Specialized Libraries
- **langchain-huggingface**: HuggingFace integration for embeddings
- **langchain-community**: Community integrations for LangChain
- **langchain-openai**: OpenAI/GitHub AI integration
- **python-dotenv**: Environment variable management
- **pydantic**: Data validation and settings management
- **numpy**: Numerical computing support

## 📋 API Documentation

### Base URL
```
http://localhost:8000
```

### Endpoints

#### 1. Health Check
```http
GET /health
```
**Response:**
```json
{
  "status": "healthy",
  "timestamp": "2024-01-01T12:00:00Z"
}
```

#### 2. Process Query
```http
POST /query
```
**Request Body:**
```json
{
  "query": "অনুপমের ভাষায় সুপুরুষ কাকে বলা হয়েছে?",
  "include_evaluation": true
}
```
**Response:**
```json
{
  "query": "অনুপমের ভাষায় সুপুরুষ কাকে বলা হয়েছে?",
  "answer": "শুম্ভুনাথ",
  "sources": ["Page 15: অনুপমের ভাষায়..."],
  "evaluation": {
    "groundedness": 0.95,
    "relevance": 0.92,
    "answer_accuracy": 0.88
  }
}
```

#### 3. Clear Memory
```http
POST /clear-memory
```

#### 4. Document Statistics
```http
GET /stats
```

## 🧪 Sample Queries and Outputs

### Bengali Queries

**Query 1:**
- **Input**: অনুপমের ভাষায় সুপুরুষ কাকে বলা হয়েছে?
- **Output**: শুম্ভুনাথ
- **Evaluation**: Groundedness: 0.95, Relevance: 0.92

**Query 2:**
- **Input**: কাকে অনুপমের ভাগ্য দেবতা বলে উল্লেখ করা হয়েছে?
- **Output**: মামাকে
- **Evaluation**: Groundedness: 0.93, Relevance: 0.90

**Query 3:**
- **Input**: বিয়ের সময় কল্যাণীর প্রকৃত বয়স কত ছিল?
- **Output**: ১৫ বছর
- **Evaluation**: Groundedness: 0.91, Relevance: 0.89

### English Queries

**Query 1:**
- **Input**: Who is described as a handsome man in Anupam's language?
- **Output**: Shumbhunath
- **Evaluation**: Groundedness: 0.94, Relevance: 0.91

**Query 2:**
- **Input**: What was Kalyani's actual age at the time of marriage?
- **Output**: 15 years
- **Evaluation**: Groundedness: 0.90, Relevance: 0.88

## 📁 Project Structure

```
├── README.md                 # This comprehensive documentation
├── requirements.txt          # Python dependencies
├── config.py                # Configuration management
├── main.py                  # Main application entry point
├── run_api.py               # FastAPI server launcher
├── run_streamlit.py         # Streamlit app launcher
├── test_requirements.py     # Test cases and validation
├── HSC26-Bangla1st-Paper.pdf # Source document
├── .env                     # Environment variables (create this)
├── src/
│   ├── __init__.py
│   ├── document_processor.py # PDF processing and chunking
│   ├── vector_store.py      # FAISS integration
│   ├── memory_manager.py    # Conversation memory
│   ├── rag_pipeline.py      # Core RAG implementation
│   ├── evaluation.py        # Evaluation metrics
│   └── api.py              # FastAPI endpoints
└── vector_db/              # FAISS storage (auto-created)
```

## 🚀 Usage Examples

### Python API
```python
from main import initialize_rag_system

# Initialize system
rag_pipeline = initialize_rag_system()

# Query in Bengali
response = rag_pipeline.process_query("অনুপমের ভাষায় সুপুরুষ কাকে বলা হয়েছে?")
print(f"Answer: {response['answer']}")

# Query in English
response = rag_pipeline.process_query("Who is Anupam's fortune god?")
print(f"Answer: {response['answer']}")
```

### cURL Examples
```bash
# Bengali query
curl -X POST "http://localhost:8000/query" \
     -H "Content-Type: application/json" \
     -d '{"query": "কল্যাণীর বয়স কত ছিল?", "include_evaluation": true}'

# English query
curl -X POST "http://localhost:8000/query" \
     -H "Content-Type: application/json" \
     -d '{"query": "What was Kalyani age?", "include_evaluation": true}'
```

## 🔍 Performance Optimization

- **Intelligent Chunking**: Context-aware splitting preserves semantic meaning
- **Hybrid Search**: Combines vector similarity with keyword matching
- **Caching**: Efficient embedding caching for repeated queries
- **Batch Processing**: Optimized document processing pipeline
- **Memory Management**: Efficient conversation history handling

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/improvement`)
3. Commit changes (`git commit -am 'Add improvement'`)
4. Push to branch (`git push origin feature/improvement`)
5. Create Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- HSC Board Bangladesh for the source material
- LangChain community for the excellent framework
- Sentence Transformers team for multilingual embeddings
- Facebook AI for FAISS vector search
- GitHub AI for LLM API access

---

**Note**: This system is designed for educational purposes and demonstrates advanced RAG implementation techniques for multilingual content processing.