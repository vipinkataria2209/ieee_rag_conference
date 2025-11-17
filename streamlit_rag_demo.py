"""
Streamlit RAG Demo with LangChain
A user-friendly web interface for demonstrating RAG capabilities
"""

import os
import streamlit as st
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
import tempfile
import shutil


# Page configuration
st.set_page_config(
    page_title="RAG Demo with LangChain",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .step-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #2c3e50;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
    }
    .info-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #e8f4f8;
        border-left: 4px solid #1f77b4;
        margin: 1rem 0;
    }
    .success-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #d4edda;
        border-left: 4px solid #28a745;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)


def initialize_session_state():
    """Initialize session state variables"""
    if 'vectorstore' not in st.session_state:
        st.session_state.vectorstore = None
    if 'qa_chain' not in st.session_state:
        st.session_state.qa_chain = None
    if 'documents_processed' not in st.session_state:
        st.session_state.documents_processed = False
    if 'chunks' not in st.session_state:
        st.session_state.chunks = []
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []


def load_documents_from_files(uploaded_files):
    """Load documents from uploaded files"""
    documents = []
    for uploaded_file in uploaded_files:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt') as tmp_file:
            tmp_file.write(uploaded_file.read().decode('utf-8'))
            tmp_path = tmp_file.name
        
        # Load document
        loader = TextLoader(tmp_path, encoding='utf-8')
        docs = loader.load()
        documents.extend(docs)
        
        # Clean up temp file
        os.unlink(tmp_path)
    
    return documents


def chunk_documents(documents, chunk_size=1000, chunk_overlap=200):
    """Split documents into chunks"""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )
    return text_splitter.split_documents(documents)


def create_vectorstore(chunks, embeddings):
    """Create vector store from chunks"""
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./chroma_db_streamlit"
    )
    return vectorstore


def setup_qa_chain(vectorstore, llm, k=3):
    """Setup QA chain with retrieval using LangChain 1.0 API"""
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k}
    )
    
    prompt_template = """Use the following pieces of context to answer the question at the end.
If you don't know the answer, just say that you don't know, don't try to make up an answer.

Context: {context}

Question: {question}

Answer:"""
    
    # Use ChatPromptTemplate for ChatOpenAI compatibility
    PROMPT = ChatPromptTemplate.from_template(prompt_template)
    
    # Create a custom chain class that mimics RetrievalQA behavior
    class RetrievalQAChain:
        def __init__(self, llm, retriever, prompt):
            self.llm = llm
            self.retriever = retriever
            self.prompt = prompt
        
        def invoke(self, inputs):
            query = inputs["query"]
            # Get source documents (LangChain 1.0 uses invoke instead of get_relevant_documents)
            try:
                # Try the new LangChain 1.0 API
                source_docs = self.retriever.invoke(query)
            except AttributeError:
                # Fallback to old API if available
                source_docs = self.retriever.get_relevant_documents(query)
            
            # Format context from retrieved documents
            context = "\n\n".join([doc.page_content for doc in source_docs])
            
            # Format prompt with context and question
            messages = self.prompt.format_messages(context=context, question=query)
            
            # Get answer from LLM (ChatOpenAI expects messages)
            response = self.llm.invoke(messages)
            
            # Parse response (handle both string and message types)
            if hasattr(response, 'content'):
                answer = response.content
            elif isinstance(response, str):
                answer = response
            else:
                answer = str(response)
            
            return {
                "result": answer,
                "source_documents": source_docs
            }
    
    qa_chain = RetrievalQAChain(llm, retriever, PROMPT)
    
    return qa_chain


def main():
    """Main Streamlit app"""
    initialize_session_state()
    
    # Header
    st.markdown('<p class="main-header">🤖 RAG Demo with LangChain</p>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Sidebar for configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # API Key input
        api_key = st.text_input(
            "OpenAI API Key",
            type="password",
            value=os.getenv("OPENAI_API_KEY", ""),
            help="Enter your OpenAI API key or set OPENAI_API_KEY environment variable"
        )
        
        if api_key:
            os.environ["OPENAI_API_KEY"] = api_key
            st.success("✅ API Key set")
        else:
            st.warning("⚠️ Please enter your OpenAI API key")
        
        st.markdown("---")
        
        # Model selection
        st.subheader("Model Settings")
        model_name = st.selectbox(
            "LLM Model",
            ["gpt-3.5-turbo", "gpt-4", "gpt-4-turbo-preview"],
            index=0
        )
        
        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.1,
            help="Lower values make output more deterministic"
        )
        
        st.markdown("---")
        
        # Chunking settings
        st.subheader("Chunking Settings")
        chunk_size = st.slider(
            "Chunk Size",
            min_value=200,
            max_value=2000,
            value=1000,
            step=100,
            help="Size of each text chunk in characters"
        )
        
        chunk_overlap = st.slider(
            "Chunk Overlap",
            min_value=0,
            max_value=500,
            value=200,
            step=50,
            help="Overlap between chunks"
        )
        
        # Retrieval settings
        st.markdown("---")
        st.subheader("Retrieval Settings")
        top_k = st.slider(
            "Top K Documents",
            min_value=1,
            max_value=10,
            value=3,
            help="Number of documents to retrieve for each query"
        )
    
    # Main content area
    tab1, tab2, tab3, tab4 = st.tabs(["📄 Upload Documents", "💬 Query System", "⚖️ LLM vs RAG Comparison", "📊 System Status"])
    
    # Tab 1: Document Upload
    with tab1:
        st.markdown('<p class="step-header">Step 1: Upload Documents</p>', unsafe_allow_html=True)
        
        uploaded_files = st.file_uploader(
            "Upload text documents",
            type=['txt'],
            accept_multiple_files=True,
            help="Upload one or more .txt files to build your knowledge base"
        )
        
        if uploaded_files:
            st.success(f"✅ {len(uploaded_files)} file(s) uploaded")
            
            # Show file previews
            with st.expander("📋 Preview Uploaded Files"):
                for i, file in enumerate(uploaded_files):
                    st.write(f"**File {i+1}: {file.name}**")
                    content = file.read().decode('utf-8')
                    st.text_area(
                        f"Content of {file.name}",
                        content[:500] + "..." if len(content) > 500 else content,
                        height=150,
                        key=f"preview_{i}",
                        disabled=True
                    )
                    file.seek(0)  # Reset file pointer
            
            # Process documents button
            if st.button("🔄 Process Documents", type="primary", use_container_width=True):
                if not api_key:
                    st.error("❌ Please enter your OpenAI API key in the sidebar")
                else:
                    with st.spinner("Processing documents..."):
                        try:
                            # Load documents
                            progress_bar = st.progress(0)
                            status_text = st.empty()
                            
                            status_text.text("📄 Loading documents...")
                            documents = load_documents_from_files(uploaded_files)
                            progress_bar.progress(25)
                            
                            # Chunk documents
                            status_text.text("✂️ Chunking documents...")
                            chunks = chunk_documents(documents, chunk_size, chunk_overlap)
                            st.session_state.chunks = chunks
                            progress_bar.progress(50)
                            
                            # Create embeddings and vector store
                            status_text.text("🔢 Generating embeddings...")
                            embeddings = OpenAIEmbeddings()
                            vectorstore = create_vectorstore(chunks, embeddings)
                            st.session_state.vectorstore = vectorstore
                            progress_bar.progress(75)
                            
                            # Setup QA chain
                            status_text.text("🔗 Setting up QA chain...")
                            llm = ChatOpenAI(model_name=model_name, temperature=temperature)
                            qa_chain = setup_qa_chain(vectorstore, llm, top_k)
                            st.session_state.qa_chain = qa_chain
                            progress_bar.progress(100)
                            
                            st.session_state.documents_processed = True
                            status_text.text("✅ Complete!")
                            
                            st.success(f"""
                            **Processing Complete!**
                            - Loaded {len(documents)} document(s)
                            - Created {len(chunks)} chunks
                            - Vector store ready
                            - QA chain configured
                            """)
                            
                        except Exception as e:
                            st.error(f"❌ Error processing documents: {str(e)}")
                            st.exception(e)
        
        else:
            st.info("👆 Please upload one or more text files to get started")
            
            # Show sample documents option
            with st.expander("📝 Create Sample Documents"):
                if st.button("Create Sample Documents"):
                    sample_docs = {
                        "ai_basics.txt": """Artificial Intelligence (AI) is a branch of computer science that aims to create 
intelligent machines capable of performing tasks that typically require human intelligence. 
These tasks include learning, reasoning, problem-solving, perception, and language understanding.

Machine Learning is a subset of AI that enables systems to learn and improve from experience 
without being explicitly programmed. It uses algorithms to analyze data, identify patterns, 
and make predictions or decisions.

Deep Learning, a subset of machine learning, uses neural networks with multiple layers to 
process complex data. It has revolutionized fields like image recognition, natural language 
processing, and speech recognition.""",
                        
                        "rag_explained.txt": """Retrieval-Augmented Generation (RAG) is a technique that enhances the capabilities 
of Large Language Models (LLMs) by combining them with external knowledge retrieval.

The RAG process involves four main steps:
1. Query: User asks a question
2. Retrieve: System searches a knowledge base for relevant information
3. Augment: Retrieved information is added to the LLM's context
4. Generate: LLM generates an answer based on both its training and the retrieved context

RAG solves several limitations of LLMs:
- Provides up-to-date information beyond training cutoff
- Reduces hallucinations by grounding answers in retrieved documents
- Enables domain-specific knowledge without fine-tuning
- Improves accuracy and traceability of answers

Vector databases are crucial for RAG as they enable fast similarity search over 
document embeddings, allowing retrieval of semantically similar content.""",
                        
                        "langchain_overview.txt": """LangChain is a framework for developing applications powered by language models. 
It provides a comprehensive set of tools and abstractions for building LLM applications.

Key components of LangChain include:
- Document Loaders: Load data from various sources (PDFs, web pages, databases)
- Text Splitters: Break documents into manageable chunks
- Embeddings: Convert text to vector representations
- Vector Stores: Store and search embeddings efficiently
- Chains: Combine multiple components into workflows
- Agents: Enable LLMs to interact with tools and take actions

LangChain supports multiple LLM providers including OpenAI, Anthropic, and open-source models.
It also integrates with various vector databases like Chroma, Pinecone, and Weaviate.

The framework simplifies building complex applications like chatbots, question-answering 
systems, and document analysis tools."""
                    }
                    
                    os.makedirs("documents", exist_ok=True)
                    for filename, content in sample_docs.items():
                        with open(f"documents/{filename}", "w", encoding="utf-8") as f:
                            f.write(content)
                    
                    st.success("✅ Sample documents created in 'documents' folder!")
                    st.info("You can now upload these files using the file uploader above")
    
    # Tab 2: Query System
    with tab2:
        st.markdown('<p class="step-header">Step 2: Query Your Documents</p>', unsafe_allow_html=True)
        
        if not st.session_state.documents_processed:
            st.warning("⚠️ Please upload and process documents first in the 'Upload Documents' tab")
        else:
            # Chat interface
            st.subheader("💬 Ask Questions")
            
            # Display chat history
            for i, (question, answer, sources) in enumerate(st.session_state.chat_history):
                with st.chat_message("user"):
                    st.write(question)
                
                with st.chat_message("assistant"):
                    st.write(answer)
                    with st.expander(f"📚 View Sources ({len(sources)} documents)"):
                        for j, doc in enumerate(sources, 1):
                            st.write(f"**Source {j}:** {doc.metadata.get('source', 'Unknown')}")
                            st.text(doc.page_content[:300] + "..." if len(doc.page_content) > 300 else doc.page_content)
            
            # Query input
            question = st.chat_input("Ask a question about your documents...")
            
            if question:
                # Add user question to chat
                st.chat_message("user").write(question)
                
                # Generate answer
                with st.chat_message("assistant"):
                    with st.spinner("🔍 Searching and generating answer..."):
                        try:
                            result = st.session_state.qa_chain.invoke({"query": question})
                            answer = result["result"]
                            sources = result["source_documents"]
                            
                            # Display answer
                            st.write(answer)
                            
                            # Display sources
                            with st.expander(f"📚 View Sources ({len(sources)} documents)"):
                                for i, doc in enumerate(sources, 1):
                                    st.write(f"**Source {i}:** {doc.metadata.get('source', 'Unknown')}")
                                    st.text(doc.page_content[:300] + "..." if len(doc.page_content) > 300 else doc.page_content)
                            
                            # Save to chat history
                            st.session_state.chat_history.append((question, answer, sources))
                            
                        except Exception as e:
                            st.error(f"❌ Error generating answer: {str(e)}")
                            st.exception(e)
            
            # Clear chat history button
            if st.session_state.chat_history:
                if st.button("🗑️ Clear Chat History"):
                    st.session_state.chat_history = []
                    st.rerun()
            
            # Example questions
            st.markdown("---")
            st.subheader("💡 Example Questions")
            example_questions = [
                "What is RAG and how does it work?",
                "What are the key components of LangChain?",
                "How does machine learning relate to AI?",
                "What are the benefits of using RAG?",
            ]
            
            # Store selected example question
            if 'selected_example' not in st.session_state:
                st.session_state.selected_example = None
            
            cols = st.columns(2)
            for i, example_q in enumerate(example_questions):
                with cols[i % 2]:
                    if st.button(f"❓ {example_q}", key=f"example_{i}", use_container_width=True):
                        st.session_state.selected_example = example_q
                        st.rerun()
            
            # Process selected example question
            if st.session_state.selected_example:
                example_q = st.session_state.selected_example
                st.session_state.selected_example = None  # Reset
                
                # Add to chat history and process
                with st.chat_message("user"):
                    st.write(example_q)
                
                with st.chat_message("assistant"):
                    with st.spinner("🔍 Searching and generating answer..."):
                        try:
                            result = st.session_state.qa_chain.invoke({"query": example_q})
                            answer = result["result"]
                            sources = result["source_documents"]
                            
                            st.write(answer)
                            
                            with st.expander(f"📚 View Sources ({len(sources)} documents)"):
                                for j, doc in enumerate(sources, 1):
                                    st.write(f"**Source {j}:** {doc.metadata.get('source', 'Unknown')}")
                                    st.text(doc.page_content[:300] + "..." if len(doc.page_content) > 300 else doc.page_content)
                            
                            st.session_state.chat_history.append((example_q, answer, sources))
                            
                        except Exception as e:
                            st.error(f"❌ Error generating answer: {str(e)}")
    
    # Tab 3: LLM vs RAG Comparison
    with tab3:
        st.markdown('<p class="step-header">⚖️ LLM vs RAG Comparison</p>', unsafe_allow_html=True)
        st.markdown("""
        <div class="info-box">
        <h4>Compare Plain LLM vs RAG-Enhanced Responses</h4>
        <p>See the difference between a standard LLM response (using only its training data) 
        and a RAG-enhanced response (grounded in your uploaded documents).</p>
        </div>
        """, unsafe_allow_html=True)
        
        if not api_key:
            st.warning("⚠️ Please enter your OpenAI API key in the sidebar to use this feature")
        elif not st.session_state.documents_processed:
            st.warning("⚠️ Please upload and process documents first in the 'Upload Documents' tab")
        else:
            # Initialize comparison question state
            if 'comparison_question_input' not in st.session_state:
                st.session_state.comparison_question_input = ""
            
            # Example questions for quick testing
            st.markdown("**Quick Test Questions:**")
            example_cols = st.columns(4)
            quick_questions = [
                "What is RAG?",
                "LangChain components?",
                "AI vs ML?",
                "RAG benefits?"
            ]
            
            for i, q in enumerate(quick_questions):
                with example_cols[i]:
                    if st.button(f"❓ {q}", key=f"quick_{i}", use_container_width=True):
                        st.session_state.comparison_question_input = q
                        st.rerun()
            
            # Comparison query input
            st.subheader("💬 Ask a Question")
            comparison_question = st.text_input(
                "Enter your question:",
                placeholder="e.g., What is RAG and how does it work?",
                key="comparison_question_input"
            )
            
            if comparison_question:
                st.markdown("---")
                
                # Create two columns for side-by-side comparison
                col1, col2 = st.columns(2)
                
                # Left column: Plain LLM
                with col1:
                    st.markdown("### 🤖 Plain LLM Response")
                    st.markdown("*Using only LLM's training data*")
                    
                    with st.spinner("Generating LLM response..."):
                        try:
                            llm = ChatOpenAI(model_name=model_name, temperature=temperature)
                            llm_response = llm.invoke(comparison_question)
                            
                            if hasattr(llm_response, 'content'):
                                llm_answer = llm_response.content
                            else:
                                llm_answer = str(llm_response)
                            
                            st.info("💡 **Response:**")
                            st.write(llm_answer)
                            
                            # Show limitations
                            with st.expander("⚠️ Limitations"):
                                st.markdown("""
                                - ❌ May not have up-to-date information
                                - ❌ No access to your specific documents
                                - ❌ May hallucinate or make up facts
                                - ❌ Cannot cite sources
                                - ❌ Limited to training data cutoff
                                """)
                                
                        except Exception as e:
                            st.error(f"❌ Error: {str(e)}")
                
                # Right column: RAG
                with col2:
                    st.markdown("### 🚀 RAG-Enhanced Response")
                    st.markdown("*Using LLM + Your Documents*")
                    
                    with st.spinner("Generating RAG response..."):
                        try:
                            result = st.session_state.qa_chain.invoke({"query": comparison_question})
                            rag_answer = result["result"]
                            sources = result["source_documents"]
                            
                            st.success("✅ **Response:**")
                            st.write(rag_answer)
                            
                            # Show sources
                            with st.expander(f"📚 Sources ({len(sources)} documents)"):
                                for j, doc in enumerate(sources, 1):
                                    st.write(f"**Source {j}:** {doc.metadata.get('source', 'Unknown')}")
                                    st.text(doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content)
                            
                            # Show advantages
                            with st.expander("✨ Advantages"):
                                st.markdown("""
                                - ✅ Grounded in your documents
                                - ✅ Up-to-date information
                                - ✅ Can cite sources
                                - ✅ Reduces hallucinations
                                - ✅ Domain-specific knowledge
                                """)
                                
                        except Exception as e:
                            st.error(f"❌ Error: {str(e)}")
                
                # Comparison summary
                st.markdown("---")
                st.subheader("📊 Key Differences")
                
                diff_col1, diff_col2 = st.columns(2)
                
                with diff_col1:
                    st.markdown("""
                    **Plain LLM:**
                    - Relies solely on pre-trained knowledge
                    - May provide generic or outdated answers
                    - No source verification
                    """)
                
                with diff_col2:
                    st.markdown("""
                    **RAG-Enhanced:**
                    - Combines LLM intelligence with your data
                    - Provides specific, document-backed answers
                    - Full source traceability
                    """)
                
                # Visual comparison metrics
                st.markdown("---")
                st.subheader("🎯 Comparison Metrics")
                
                metric_cols = st.columns(4)
                with metric_cols[0]:
                    st.metric("Accuracy", "Higher", "RAG")
                with metric_cols[1]:
                    st.metric("Sourceability", "Yes", "RAG")
                with metric_cols[2]:
                    st.metric("Up-to-date", "Yes", "RAG")
                with metric_cols[3]:
                    st.metric("Domain-specific", "Yes", "RAG")
    
    # Tab 4: System Status
    with tab4:
        st.markdown('<p class="step-header">System Status & Information</p>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📊 Processing Status")
            if st.session_state.documents_processed:
                st.success("✅ Documents Processed")
                st.metric("Number of Chunks", len(st.session_state.chunks))
                st.metric("Vector Store", "Ready" if st.session_state.vectorstore else "Not Ready")
                st.metric("QA Chain", "Ready" if st.session_state.qa_chain else "Not Ready")
            else:
                st.warning("⚠️ No documents processed yet")
        
        with col2:
            st.subheader("🔧 Configuration")
            st.write(f"**Model:** {model_name}")
            st.write(f"**Temperature:** {temperature}")
            st.write(f"**Chunk Size:** {chunk_size}")
            st.write(f"**Chunk Overlap:** {chunk_overlap}")
            st.write(f"**Top K:** {top_k}")
        
        st.markdown("---")
        st.subheader("📖 How RAG Works")
        
        st.markdown("""
        <div class="info-box">
        <h4>Retrieval-Augmented Generation Pipeline:</h4>
        <ol>
            <li><strong>Query:</strong> User asks a question</li>
            <li><strong>Retrieve:</strong> System searches vector database for relevant document chunks</li>
            <li><strong>Augment:</strong> Retrieved chunks are added to the LLM's context</li>
            <li><strong>Generate:</strong> LLM generates an answer based on both its training and retrieved context</li>
        </ol>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("---")
        st.subheader("🎯 Key Benefits")
        
        benefits = [
            "✅ Provides up-to-date information beyond training cutoff",
            "✅ Reduces hallucinations by grounding answers in documents",
            "✅ Enables domain-specific knowledge without fine-tuning",
            "✅ Improves accuracy and traceability of answers",
            "✅ Allows users to see source documents"
        ]
        
        for benefit in benefits:
            st.markdown(benefit)


if __name__ == "__main__":
    main()

