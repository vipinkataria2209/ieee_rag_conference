# RAG Demo with LangChain

A complete, interactive demonstration of Retrieval-Augmented Generation (RAG) using LangChain and Streamlit. This web-based demo showcases the core components of a RAG system with a beautiful, user-friendly interface perfect for presentations and demos.

## 🎯 What This Demo Shows

1. **Document Upload**: Interactive file upload interface
2. **Document Processing**: Automatic chunking and embedding generation
3. **Vector Storage**: Storing embeddings in ChromaDB
4. **RAG Query System**: Ask questions and get document-grounded answers
5. **LLM vs RAG Comparison**: Side-by-side comparison of plain LLM vs RAG responses
6. **Source Citations**: See which documents were used for each answer

## 📋 Prerequisites

- Python 3.8 or higher
- OpenAI API key

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Set OpenAI API Key

You can set your API key in two ways:

**Option A: Environment Variable (Recommended)**
```bash
export OPENAI_API_KEY='your-api-key-here'
```

**Option B: In the App**
Enter your API key directly in the Streamlit app sidebar when you run it.

### 3. Run the Demo

```bash
streamlit run streamlit_rag_demo.py
```

This will:
- Start a local web server
- Open the app in your browser at `http://localhost:8501`
- Provide an interactive interface with:
  - 📄 Document upload functionality
  - 💬 Interactive chat interface for RAG queries
  - ⚖️ LLM vs RAG comparison tool
  - 📊 System status and configuration dashboard
  - 🎨 Beautiful, user-friendly UI

## 📁 Project Structure

```
.
├── streamlit_rag_demo.py  # Main Streamlit application
├── requirements.txt        # Python dependencies
├── README.md              # This file
├── documents/             # Directory for input documents (auto-created)
│   ├── ai_basics.txt
│   ├── rag_explained.txt
│   └── langchain_overview.txt
└── chroma_db_streamlit/   # Vector database storage (auto-created)
```

## 🔧 How It Works

### RAG Pipeline

```
Query → Retrieve → Augment → Generate
  ↓        ↓         ↓         ↓
User    Vector    Context   LLM
Question  Search   + Query   Answer
```

### Application Flow

1. **Upload Documents**: Use the file uploader in the Streamlit UI to add `.txt` files
2. **Process Documents**: Click "Process Documents" to chunk and create embeddings
3. **Query System**: Ask questions in the chat interface to get RAG-powered answers
4. **Compare Responses**: Use the LLM vs RAG tab to see the difference
5. **View Sources**: Expand source citations to see which documents were used

## 💡 Customization

### Adjust Settings in the UI

All settings can be customized directly in the Streamlit app sidebar:

- **Model Selection**: Choose between GPT-3.5, GPT-4, or GPT-4 Turbo
- **Temperature**: Control randomness (0.0 = deterministic, 1.0 = creative)
- **Chunk Size**: Adjust document chunk size (200-2000 characters)
- **Chunk Overlap**: Set overlap between chunks (0-500 characters)
- **Top K Documents**: Number of documents to retrieve (1-10)

### Add Your Own Documents

1. Click "Upload Documents" tab
2. Use the file uploader to select `.txt` files
3. Click "Process Documents" to build the knowledge base
4. Start asking questions!

### Create Sample Documents

If you want to test without uploading files:
1. Go to "Upload Documents" tab
2. Expand "Create Sample Documents"
3. Click the button to generate sample AI/RAG/LangChain documents
4. Upload the generated files

## 🎓 Key Features

### 📄 Upload Documents Tab
- Drag-and-drop file uploader
- File preview before processing
- Progress indicators during processing
- Option to create sample documents

### 💬 Query System Tab
- Chat-style interface
- Real-time question answering
- Source document citations
- Example question buttons
- Chat history

### ⚖️ LLM vs RAG Comparison Tab
- Side-by-side comparison of responses
- Quick test question buttons
- Visual indicators of advantages/limitations
- Comparison metrics dashboard

### 📊 System Status Tab
- Processing status dashboard
- Configuration overview
- RAG pipeline explanation
- Key benefits display

## 🔑 Key Concepts Demonstrated

- **Document Loaders**: Loading data from uploaded files
- **Text Splitting**: Breaking documents into chunks for better retrieval
- **Embeddings**: Converting text to numerical vectors using OpenAI
- **Vector Databases**: Fast similarity search with ChromaDB
- **Retrieval**: Finding relevant context for queries
- **Prompt Engineering**: Structuring prompts for better answers
- **RAG Pipeline**: Complete retrieval-augmented generation workflow

## 🔍 Example Queries

- "What is RAG and how does it work?"
- "What are the key components of LangChain?"
- "How does machine learning relate to AI?"
- "What are the benefits of using RAG?"

## 📚 Further Reading

- [LangChain Documentation](https://python.langchain.com/)
- [RAG Paper](https://arxiv.org/abs/2005.11401)
- [ChromaDB Documentation](https://www.trychroma.com/)

## 🐛 Troubleshooting

### API Key Issues
- Make sure `OPENAI_API_KEY` is set correctly
- Check that you have API credits available

### Import Errors
- Ensure all dependencies are installed: `pip install -r requirements.txt`
- Check Python version: `python --version` (should be 3.8+)

### Vector Store Issues
- Delete `chroma_db_streamlit/` directory to recreate the vector store
- Check disk space availability

### Streamlit Issues
- If port 8501 is in use, Streamlit will automatically use the next available port
- Check the terminal output for the actual URL if it's not `localhost:8501`
- Make sure all dependencies are installed: `pip install -r requirements.txt`

## 📝 License

This is a demo project for educational purposes.

