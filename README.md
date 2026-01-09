# General RAG Service

A comprehensive Retrieval-Augmented Generation (RAG) service with a user-friendly Streamlit interface. This service enables you to upload question-answer datasets, index them in a vector database, and interact with them through an intelligent chat interface powered by multiple LLM providers.

## 🚀 Features

- **Multi-Provider LLM Support**: Works with Azure OpenAI, Google Vertex AI, and Ollama
- **Vector Search**: Uses ChromaDB for efficient similarity search
- **Embedding Generation**: Leverages Ollama for generating document embeddings
- **Reranking**: Employs sentence transformers to improve search relevance
- **Interactive UI**: Beautiful Streamlit-based chat interface
- **File Format Support**: Accepts CSV and JSON files with question-answer pairs
- **Real-time Chat**: Interactive Q&A interface with detailed response metadata

## 📋 Prerequisites

- Python 3.12 or higher
- Ollama installed and running (for embeddings)
  - Default endpoint: `http://localhost:11434`
  - Required model: `nomic-embed-text` (for embeddings)

## 🛠️ Installation

1. **Clone the repository**:

   ```bash
   git clone <repository-url>
   cd general-rag-service
   ```

2. **Install dependencies**:

   Using `uv` (recommended):

   ```bash
   uv sync
   ```

   Or using `pip`:

   ```bash
   pip install -r requirements.txt
   ```

3. **Set up environment variables**:

   Create a `.env` file in the project root with the following variables based on your LLM provider:

   **For Azure OpenAI**:

   ```env
   AZURE_KEY=your_azure_api_key
   AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
   ```

   **For Google Vertex AI**:

   ```env
   GOOGLE_VERTEX_CREDENTIAL=path/to/vertex_credentials.json
   GOOGLE_VERTEX_PROJECT=your-project-id
   GOOGLE_VERTEX_LOCATION=us-central1
   ```

   **For Ollama** (optional, if using custom endpoint):

   ```env
   LLM_BASE_URL=http://localhost:11434
   ```

4. **Set up Google Vertex credentials** (if using Google):

   - Place your `vertex_credentials.json` file in `resources/credentials/`
   - Update the `GOOGLE_VERTEX_CREDENTIAL` path in `.env` if needed

5. **Start Ollama** (required for embeddings):

   ```bash
   ollama serve
   ```

   Ensure the `nomic-embed-text` model is available:

   ```bash
   ollama pull nomic-embed-text
   ```

## 🎯 Usage

### Starting the Application

Run the launcher script:

```bash
python run_ui.py
```

The application will start on `http://localhost:8600`. Open this URL in your browser to access the interface.

### Using the Interface

1. **Select a Model**: Choose from available LLM providers in the sidebar:

   - `azure;gpt-5`
   - `azure;grok-4`
   - `google;gemini-2.5-pro`
   - `google;gemini-2.5-flash`
   - `ollama;qwen3:0.6b`

2. **Upload Your Data**:

   - Upload a CSV or JSON file containing question-answer pairs
   - Required columns/fields: `question` and `answer`
   - Example CSV format:
     ```csv
     question,answer
     "What is AI?","Artificial Intelligence is..."
     "How does ML work?","Machine Learning works by..."
     ```

3. **Start Chatting**: Once your data is indexed, ask questions in the chat interface. The system will:
   - Search for similar documents using vector similarity
   - Rerank results for better relevance
   - Generate contextual responses using your selected LLM

## 📁 Project Structure

```
general-rag-service/
├── src/
│   ├── llm/
│   │   └── unified_llm_connector.py    # LLM provider connector (LiteLLM)
│   ├── processor/
│   │   └── orchestor.py                # RAG orchestration logic
│   ├── streamlit/
│   │   └── ui_interface.py             # Streamlit UI
│   └── vector_embedding/
│       └── ollama_embedding.py         # Ollama embedding client
├── resources/
│   ├── credentials/                    # Credential files (gitignored)
│   └── dataset/                         # Sample datasets
├── test/                                # Test files
├── run_ui.py                           # Application launcher
├── requirements.txt                    # Python dependencies
├── pyproject.toml                      # Project configuration
└── README.md                           # This file
```

## 🔧 How It Works

The RAG workflow consists of three main stages:

1. **Vector Search**:

   - Documents are embedded using Ollama's `nomic-embed-text` model
   - Embeddings are stored in ChromaDB with cosine similarity
   - User queries are embedded and searched against the vector database

2. **Reranking**:

   - Top-k results from vector search are reranked using sentence transformers
   - Uses `all-MiniLM-L6-v2` model for semantic similarity scoring
   - Selects the most relevant question-answer pair

3. **LLM Generation**:
   - The selected context is passed to the chosen LLM provider
   - LLM generates a contextual response based on the retrieved information
   - Response includes metadata (similarity scores, source questions/answers)

## 🧪 Testing

Run the test scripts to verify your setup:

```bash
# Test ChromaDB integration
python test/test_chromadb.py

# Test imports
python test/test_imports.py
```

## 📦 Dependencies

Key dependencies include:

- **chromadb**: Vector database for similarity search
- **litellm**: Unified interface for multiple LLM providers
- **ollama**: Embedding generation
- **sentence-transformers**: Reranking and semantic similarity
- **streamlit**: Web interface
- **pandas**: Data processing
- **python-dotenv**: Environment variable management

See `requirements.txt` for the complete list.

## 🔐 Security Notes

- Never commit `.env` files or credential files
- Keep `resources/credentials/` directory secure
- Use environment variables for sensitive information
- The `.gitignore` file excludes sensitive files by default

## 🐛 Troubleshooting

**Issue**: Ollama connection errors

- **Solution**: Ensure Ollama is running (`ollama serve`) and the `nomic-embed-text` model is installed

**Issue**: LLM provider authentication fails

- **Solution**: Verify your `.env` file has correct credentials and paths

**Issue**: ChromaDB errors

- **Solution**: Ensure ChromaDB dependencies are properly installed. Try clearing the database from the UI.

**Issue**: Import errors

- **Solution**: Ensure all dependencies are installed and Python path is correct
