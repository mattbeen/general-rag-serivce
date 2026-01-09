import streamlit as st
import pandas as pd
import os
import tempfile
import sys

# Add the src directory to Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.dirname(current_dir)
project_root = os.path.dirname(src_dir)
sys.path.insert(0, src_dir)
sys.path.insert(0, project_root)

from processor.orchestor import RagOrchestor


# Page configuration
st.set_page_config(
    page_title="RAG Chat Interface",
    page_icon="ðŸ¤–",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "orchestrator" not in st.session_state:
    st.session_state.orchestrator = None
if "data_loaded" not in st.session_state:
    st.session_state.data_loaded = False
if "current_file" not in st.session_state:
    st.session_state.current_file = None


def clear_vectordb():
    """Clear vector database storage"""
    if st.session_state.orchestrator:
        success = st.session_state.orchestrator.clear_database()
        if success:
            st.success("Vector database cleared successfully!")
        else:
            st.error("Failed to clear vector database")

    # Reset state
    st.session_state.orchestrator = None
    st.session_state.data_loaded = False
    st.session_state.messages = []


def validate_file_format(df: pd.DataFrame) -> bool:
    """Validate if the uploaded file has required columns"""
    required_columns = ['question', 'answer']
    return all(col in df.columns for col in required_columns)


def load_and_process_file(uploaded_file, selected_model: str):
    """Load and process the uploaded file using RagOrchestor"""
    try:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}") as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_file_path = tmp_file.name

        # Validate file format
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(tmp_file_path)
        elif uploaded_file.name.endswith('.json'):
            df = pd.read_json(tmp_file_path)
        else:
            st.error("Unsupported file format. Please upload CSV or JSON files.")
            return False

        if not validate_file_format(df):
            st.error("âŒ File must contain 'question' and 'answer' columns!")
            return False

        # Initialize RagOrchestor with all components
        with st.spinner("Initializing RAG system..."):
            st.session_state.orchestrator = RagOrchestor(
                filename=tmp_file_path,
                model_str=selected_model
            )

            # Initialize and load data
            result = st.session_state.orchestrator.initialize_and_load_data()

            if result['success']:
                st.session_state.data_loaded = True
                st.session_state.current_file = uploaded_file.name
                st.success(f"âœ… {result['message']}")
                st.info(
                    f"ðŸ“Š Database Info: {result['total_documents']} documents indexed")
                return True
            else:
                st.error(f"âŒ {result['message']}")
                return False

    except Exception as e:
        st.error(f"Error processing file: {str(e)}")
        return False
    finally:
        # Clean up temporary file
        if 'tmp_file_path' in locals() and os.path.exists(tmp_file_path):
            os.unlink(tmp_file_path)


def generate_rag_response(query: str) -> dict:
    """Generate response using RagOrchestor workflow"""
    try:
        # Use the complete RAG workflow from orchestrator
        result = st.session_state.orchestrator.rag_workflow(query)
        return result
    except Exception as e:
        return {
            'success': False,
            'answer': f"Error generating response: {str(e)}",
            'context': None,
            'score': 0
        }


# Main UI Layout
st.title("ðŸ¤– RAG Chat Interface")

# Sidebar for file upload and model selection
with st.sidebar:
    st.header("ðŸ“ Data Upload")

    # Model selection
    st.subheader("ðŸ”§ Model Selection")
    model_options = [
        'azure;gpt-5',
        'azure;grok-4',
        'google;gemini-2.5-pro',
        'google;gemini-2.5-flash',
        'ollama;qwen3:0.6b'
    ]
    selected_model = st.selectbox(
        "Select Model:",
        model_options,
        index=0
    )

    st.subheader("ðŸ“„ File Upload")
    st.info("ðŸ“‹ **Requirements:**\n- File must be CSV or JSON format\n- Must contain 'question' and 'answer' columns")

    uploaded_file = st.file_uploader(
        "Choose a file",
        type=['csv', 'json'],
        help="Upload a CSV or JSON file containing question and answer pairs"
    )

    # Handle file upload
    if uploaded_file is not None:
        # Check if this is a new file
        if st.session_state.current_file != uploaded_file.name:
            if st.session_state.data_loaded:
                st.warning(
                    "âš ï¸ Uploading a new file will clear the current vector database.")
                if st.button("ðŸ—‘ï¸ Clear Database & Upload New File"):
                    clear_vectordb()
                    load_and_process_file(uploaded_file, selected_model)
            else:
                load_and_process_file(uploaded_file, selected_model)

    # Clear database button
    if st.session_state.data_loaded:
        st.subheader("ðŸ—‘ï¸ Database Management")
        if st.button("Clear Vector Database"):
            clear_vectordb()

        # Show current file info
        st.success(f"ðŸ“ Current file: {st.session_state.current_file}")

# Main chat interface
if st.session_state.data_loaded:
    st.header("ðŸ’¬ Chat Interface")

    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            # Show additional info for assistant messages
            if message["role"] == "assistant" and "metadata" in message:
                with st.expander("ðŸ“Š Response Details"):
                    metadata = message["metadata"]
                    st.write(
                        f"**Similarity Score:** {metadata.get('score', 'N/A'):.3f}")
                    st.write(
                        f"**Source Question:** {metadata.get('original_question', 'N/A')}")
                    st.write(
                        f"**Source Answer:** {metadata.get('original_answer', 'N/A')}")

    # Chat input
    if prompt := st.chat_input("Ask a question about your data...", disabled=st.session_state.get("generating", False)):
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate assistant response
        with st.chat_message("assistant"):
            with st.spinner("ðŸ¤” Processing your question..."):
                st.session_state.generating = True

                # Use RagOrchestor workflow
                rag_result = generate_rag_response(prompt)

                st.session_state.generating = False

                if rag_result['success']:
                    st.markdown(rag_result['answer'])

                    # Add assistant response with metadata to chat history
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": rag_result['answer'],
                        "metadata": {
                            'score': rag_result['score'],
                            'original_question': rag_result.get('original_question', ''),
                            'original_answer': rag_result.get('original_answer', ''),
                            'context': rag_result.get('context', '')
                        }
                    })
                else:
                    error_message = rag_result['answer']
                    st.error(error_message)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": error_message
                    })

        # Rerun to update the disabled state
        st.rerun()

else:
    # Welcome message when no data is loaded
    st.header("ðŸ‘‹ Welcome to RAG Chat Interface")
    st.markdown("""
    ### Getting Started:
    1. **Select a model** from the sidebar dropdown
    2. **Upload your data file** (CSV or JSON) with 'question' and 'answer' columns
    3. **Start chatting** once your data is processed!
    
    ### Supported File Formats:
    - **CSV**: Comma-separated values with question,answer columns
    - **JSON**: JSON format with question and answer fields
    
    ### Example CSV Format:
    ```
    question,answer
    "What is AI?","Artificial Intelligence is..."
    "How does ML work?","Machine Learning works by..."
    ```
    
    ### RAG Workflow:
    The system uses a sophisticated RAG (Retrieval-Augmented Generation) workflow:
    1. **Vector Search**: Find similar documents using embeddings
    2. **Reranking**: Improve relevance using sentence transformers
    3. **LLM Generation**: Generate contextual responses using your selected model
    """)

# Footer
st.markdown("---")
st.markdown(
    "ðŸš€ **RAG Chat Interface** - Powered by Streamlit, LiteLLM, Sentence Transformer, ChromaDB, and Ollama")
