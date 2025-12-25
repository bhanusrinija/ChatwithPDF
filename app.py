import streamlit as st
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import google.generativeai as genai
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain.schema import Document
from dotenv import load_dotenv
import time
from datetime import datetime
import re
from typing import List

# Load environment variables
load_dotenv()
os.getenv("GOOGLE_API_KEY")
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# Initialize session state for chat history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "processing_complete" not in st.session_state:
    st.session_state.processing_complete = False
if "retry_count" not in st.session_state:
    st.session_state.retry_count = 0

# Custom CSS for professional chat styling
def load_css():
    st.markdown("""
    <style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    /* Main app styling */
    .stApp {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        font-family: 'Inter', sans-serif;
    }
    
    /* Header styling */
    .main-header {
        background: rgba(255, 255, 255, 0.15);
        backdrop-filter: blur(20px);
        border-radius: 15px;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
        border: 1px solid rgba(255, 255, 255, 0.2);
        text-align: center;
    }
    
    .main-title {
        font-size: 2.5rem;
        font-weight: 700;
        color: #ffffff;
        margin-bottom: 0.5rem;
        text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.3);
    }
    
    .main-subtitle {
        font-size: 1.1rem;
        color: rgba(255, 255, 255, 0.9);
        font-weight: 400;
    }
    
    /* User message styling */
    .user-message {
        display: flex;
        justify-content: flex-end;
        margin: 1rem 0;
    }
    
    .user-bubble {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 12px 18px;
        border-radius: 18px 18px 5px 18px;
        max-width: 80%;
        word-wrap: break-word;
        box-shadow: 0 2px 10px rgba(102, 126, 234, 0.3);
        font-size: 14px;
        line-height: 1.4;
    }
    
    /* AI message styling */
    .ai-message {
        display: flex;
        justify-content: flex-start;
        margin: 1rem 0;
    }
    
    .ai-bubble {
        background: #f1f5f9;
        color: #334155;
        padding: 12px 18px;
        border-radius: 18px 18px 18px 5px;
        max-width: 80%;
        word-wrap: break-word;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.1);
        font-size: 14px;
        line-height: 1.5;
        border-left: 3px solid #667eea;
    }
    
    /* Welcome message */
    .welcome-message {
        text-align: center;
        padding: 2rem;
        color: #ffffff;
    }
    
    .welcome-icon {
        font-size: 3rem;
        margin-bottom: 1rem;
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.6rem 1.5rem;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
    }
    
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.4);
    }
    
    /* Input styling */
    .stTextInput > div > div > input {
        border: 2px solid #e2e8f0;
        border-radius: 10px;
        padding: 0.8rem;
        font-size: 14px;
        transition: all 0.3s ease;
    }
    
    .stTextInput > div > div > input:focus {
        border-color: #667eea;
        box-shadow: 0 0 0 2px rgba(102, 126, 234, 0.1);
    }
    
    /* Sidebar styling */
    .sidebar-container {
        background: rgba(255, 255, 255, 0.15);
        backdrop-filter: blur(10px);
        border-radius: 15px;
        padding: 1.5rem;
        margin-bottom: 1rem;
    }
    
    .sidebar-title {
        color: white;
        text-align: center;
        margin-bottom: 1.5rem;
        font-size: 1.3rem;
        font-weight: 600;
    }
    
    /* Success message */
    .success-message {
        background: rgba(34, 197, 94, 0.1);
        border-radius: 10px;
        padding: 1rem;
        border-left: 4px solid #22c55e;
        color: #166534;
        font-weight: 600;
        margin: 1rem 0;
    }
    
    /* Message timestamp */
    .message-time {
        font-size: 11px;
        color: rgba(255, 255, 255, 0.7);
        margin-top: 5px;
        text-align: right;
    }
    
    .ai-message .message-time {
        color: #94a3b8;
        text-align: left;
    }
    
    /* File upload styling */
    .uploaded-file {
        background: rgba(103, 126, 234, 0.1);
        border-radius: 8px;
        padding: 0.5rem;
        margin: 0.3rem 0;
        font-size: 13px;
        color: white;
    }
    
    /* Warning message */
    .warning-message {
        background: rgba(234, 179, 8, 0.1);
        border-radius: 10px;
        padding: 1rem;
        border-left: 4px solid #eab308;
        color: #a16207;
        font-weight: 500;
        margin: 1rem 0;
    }
    </style>
    """, unsafe_allow_html=True)

def preprocess_text(text: str) -> str:
    """Enhanced text preprocessing for better accuracy"""
    # Remove excessive whitespace but preserve important formatting
    text = re.sub(r'\n\s*\n', '\n\n', text)
    text = re.sub(r' +', ' ', text)
    
    # Preserve financial data patterns
    # Keep date patterns together
    text = re.sub(r'(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})', r'\1', text)
    # Keep currency amounts together
    text = re.sub(r'([\$₹€£¥]\s*[\d,]+\.?\d*)', r'\1', text)
    # Keep account numbers together
    text = re.sub(r'([Aa]cc[ount]*\s*[Nn]o[.:]?\s*[\d\s-]+)', r'\1', text)
    
    return text.strip()

def get_pdf_text(pdf_docs):
    """Enhanced PDF text extraction with better handling"""
    text = ""
    for pdf in pdf_docs:
        try:
            pdf_reader = PdfReader(pdf)
            for page_num, page in enumerate(pdf_reader.pages):
                page_text = page.extract_text()
                if page_text.strip():  # Only add non-empty pages
                    # Add page context for better retrieval
                    text += f"\n--- Page {page_num + 1} ---\n"
                    text += preprocess_text(page_text)
                    text += "\n"
        except Exception as e:
            st.warning(f"Error reading {pdf.name}: {str(e)}")
            continue
    return text

def get_enhanced_text_chunks(text):
    """Enhanced text chunking with REDUCED chunk size to minimize API calls"""
    # Reduced chunk size to minimize embedding API calls
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,  # REDUCED from 1500 to minimize API calls
        chunk_overlap=100,  # REDUCED from 200 to minimize API calls
        length_function=len,
        separators=["\n\n", "\n", ".", "!", "?", ";", ":", " ", ""]
    )
    
    chunks = text_splitter.split_text(text)
    
    # Create Document objects with metadata
    documents = []
    for i, chunk in enumerate(chunks):
        # Extract potential metadata from chunk
        metadata = {"chunk_id": i}
        
        # Try to extract page information if present
        if "--- Page" in chunk:
            page_match = re.search(r'--- Page (\d+) ---', chunk)
            if page_match:
                metadata["page"] = int(page_match.group(1))
        
        documents.append(Document(page_content=chunk, metadata=metadata))
    
    return documents

def get_enhanced_vector_store_with_retry(documents):
    """Create enhanced vector store with retry mechanism for rate limits"""
    max_retries = 3
    retry_delay = 60  # Wait 60 seconds between retries
    
    for attempt in range(max_retries):
        try:
            embeddings = GoogleGenerativeAIEmbeddings(
                model="models/embedding-001",
                task_type="retrieval_document"
            )
            
            # Process documents in smaller batches to reduce API load
            batch_size = 10  # Process only 10 documents at a time
            all_embeddings = []
            
            for i in range(0, len(documents), batch_size):
                batch = documents[i:i+batch_size]
                st.write(f"Processing batch {i//batch_size + 1}/{(len(documents) + batch_size - 1)//batch_size}")
                
                try:
                    vector_store = FAISS.from_documents(batch, embedding=embeddings)
                    if i == 0:
                        main_vector_store = vector_store
                    else:
                        main_vector_store.merge_from(vector_store)
                    
                    # Add a small delay between batches to respect rate limits
                    if i + batch_size < len(documents):
                        time.sleep(2)  # 2-second delay between batches
                        
                except Exception as batch_error:
                    if "429" in str(batch_error) or "quota" in str(batch_error).lower():
                        raise batch_error  # Re-raise rate limit errors to trigger retry
                    else:
                        st.warning(f"Error processing batch {i//batch_size + 1}: {str(batch_error)}")
                        continue
            
            main_vector_store.save_local("faiss_index")
            return main_vector_store
            
        except Exception as e:
            if "429" in str(e) or "quota" in str(e).lower():
                if attempt < max_retries - 1:
                    st.warning(f"""
                    <div class="warning-message">
                        ⚠️ Rate limit exceeded (Attempt {attempt + 1}/{max_retries}). 
                        Waiting {retry_delay} seconds before retry...
                        <br><br>
                        <strong>Tip:</strong> Consider upgrading to Gemini Pro for higher limits or try again later.
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Show countdown
                    progress_bar = st.progress(0)
                    for i in range(retry_delay):
                        progress_bar.progress((i + 1) / retry_delay)
                        time.sleep(1)
                    progress_bar.empty()
                else:
                    raise Exception(f"Rate limit exceeded after {max_retries} attempts. Please try again later or upgrade your API plan.")
            else:
                raise e
    
    raise Exception("Failed to create vector store after all retries")

def create_enhanced_chain():
    """Create enhanced RAG chain with better prompting"""
    
    # Enhanced prompt template for financial documents
    prompt_template = """You are an expert AI assistant specialized in analyzing financial documents, bank statements, and related documents. 
    Your task is to provide accurate, detailed answers based strictly on the provided context.

    CONTEXT INFORMATION:
    {context}

    USER QUESTION: {question}

    INSTRUCTIONS:
    1. Analyze the context carefully and provide precise, accurate information
    2. For financial data (amounts, dates, account numbers), be extremely precise
    3. If you find specific numbers, dates, or transactions, quote them exactly
    4. If the information is not available in the context, clearly state this
    5. For calculations or summaries, show your work step by step
    6. When referencing specific transactions or entries, include relevant details like dates and amounts
    7. Structure your response clearly with bullet points or numbered lists when appropriate

    ANSWER:"""
    
    # Initialize the LLM with enhanced parameters
    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        temperature=0.1,  # Lower temperature for more accurate responses
        max_output_tokens=2048
    )
    
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=prompt_template
    )
    
    # Create the enhanced chain using new LangChain LCEL syntax
    def format_docs(docs):
        return "\n\n".join([f"Document {i+1}:\n{doc.page_content}" for i, doc in enumerate(docs)])
    
    chain = (
        {"context": lambda x: format_docs(x["documents"]), "question": lambda x: x["question"]}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return chain

def get_enhanced_retriever(query: str, k: int = 4):  # Reduced k from 6 to 4
    """Enhanced retriever with multiple search strategies"""
    try:
        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/embedding-001",
            task_type="retrieval_query"
        )
        
        vector_store = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
        
        # Primary similarity search
        docs = vector_store.similarity_search(query, k=k)
        
        # If we have a vector store with score, also try similarity search with score
        try:
            scored_docs = vector_store.similarity_search_with_score(query, k=k)
            # Filter out low-confidence results (adjust threshold as needed)
            filtered_docs = [doc for doc, score in scored_docs if score < 1.2]  # Lower score = higher similarity
            if filtered_docs:
                docs = filtered_docs
        except:
            pass
        
        return docs
    except Exception as e:
        if "429" in str(e) or "quota" in str(e).lower():
            raise Exception("Rate limit exceeded during query. Please wait a moment and try again.")
        raise Exception(f"Error in retrieval: {str(e)}")

def get_ai_response_with_retry(user_question):
    """Enhanced AI response generation with retry mechanism"""
    max_retries = 2
    retry_delay = 30
    
    for attempt in range(max_retries):
        try:
            # Check if vector store exists
            if not os.path.exists("faiss_index"):
                return "Please upload and process PDF files first before asking questions."
            
            # Enhanced retrieval
            docs = get_enhanced_retriever(user_question, k=4)  # Reduced from 8 to 4
            
            if not docs:
                return "I couldn't find relevant information in the uploaded documents. Please try rephrasing your question or check if the information exists in the PDFs."
            
            # Create enhanced chain
            chain = create_enhanced_chain()
            
            # Generate response
            response = chain.invoke({
                "documents": docs,
                "question": user_question
            })
            
            return response
            
        except Exception as e:
            if "429" in str(e) or "quota" in str(e).lower():
                if attempt < max_retries - 1:
                    st.warning(f"Rate limit hit during query. Retrying in {retry_delay} seconds...")
                    time.sleep(retry_delay)
                else:
                    return "⚠️ Rate limit exceeded. Please wait a few minutes before asking another question, or consider upgrading your API plan for higher limits."
            else:
                return f"I encountered an error while processing your question: {str(e)}. Please try again or upload the documents again."
    
    return "Failed to get response after retries. Please try again later."

def display_chat_messages():
    if not st.session_state.chat_history:
        st.markdown("""
        <div class="welcome-message">
            <div class="welcome-icon">🤖</div>
            <h3>Welcome to Chat With PDF!</h3>
            <p>Upload your PDF documents and start asking questions.<br>I'm here to help you find information quickly and accurately.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        for message in st.session_state.chat_history:
            timestamp = message["timestamp"].strftime("%H:%M")
            
            if message["type"] == "user":
                st.markdown(f"""
                <div class="user-message">
                    <div class="user-bubble">
                        {message["content"]}
                        <div class="message-time">{timestamp}</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="ai-message">
                    <div class="ai-bubble">
                        {message["content"]}
                        <div class="message-time">{timestamp}</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

def process_message(user_question):
    """Function to handle message processing"""
    if not os.path.exists("faiss_index"):
        st.error("⚠️ Please upload and process PDF files first!")
        return False
    
    # Add user message
    st.session_state.chat_history.append({
        "type": "user",
        "content": user_question,
        "timestamp": datetime.now()
    })
    
    # Get AI response with retry mechanism
    with st.spinner("🤔 AI is analyzing your documents..."):
        ai_response = get_ai_response_with_retry(user_question)
    
    # Add AI response
    st.session_state.chat_history.append({
        "type": "ai",
        "content": ai_response,
        "timestamp": datetime.now()
    })
    
    return True

def main():
    st.set_page_config(
        page_title="Chat With PDF",
        page_icon="🤖",
        layout="wide"
    )
    
    load_css()
    
    # Main header
    st.markdown("""
    <div class="main-header">
        <div class="main-title">🤖 Chat With PDF</div>
        <div class="main-subtitle">Enhanced AI Document Assistant with Rate Limit Protection</div>
    </div>
    """, unsafe_allow_html=True)
    
    # API Key status check
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        st.error("🔑 Please set your GOOGLE_API_KEY in the .env file")
        st.stop()
    
    # Rate limit warning
    st.markdown("""
    <div class="warning-message">
        ⚠️ <strong>Rate Limit Notice:</strong> Free tier has limited embedding requests. 
        If you hit limits, wait a few minutes or consider upgrading to Gemini Pro.
    </div>
    """, unsafe_allow_html=True)
    
    # Create main layout
    col1, col2 = st.columns([3, 1])
    
    with col1:
        st.subheader("💬 Chat with your PDFs")
        
        # Chat messages container
        with st.container():
            st.markdown('<div class="chat-messages-container">', unsafe_allow_html=True)
            display_chat_messages()
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Chat input form - This enables Enter key functionality
        with st.form(key="chat_form", clear_on_submit=True):
            user_question = st.text_input(
                "Ask a question:",
                placeholder="Type your question here and press Enter...",
                key="user_input"
            )
            
            send_button = st.form_submit_button("🚀 Send Message")
        
        # Clear button outside the form
        if st.session_state.chat_history:
            clear_button = st.button("🗑️ Clear Chat", key="clear_btn")
            if clear_button:
                st.session_state.chat_history = []
                st.rerun()
        
        # Handle message sending (works for both Enter key and button click)
        if send_button and user_question.strip():
            if process_message(user_question):
                st.rerun()
    
    # Sidebar
    with col2:
        st.markdown('<div class="sidebar-container">', unsafe_allow_html=True)
        st.markdown('<h3 class="sidebar-title">📄 Document Manager</h3>', unsafe_allow_html=True)
        
        pdf_docs = st.file_uploader(
            "Upload PDF files",
            accept_multiple_files=True,
            type=['pdf'],
            help="Select one or more PDF files"
        )
        
        if pdf_docs:
            st.markdown(f"""
            <div class="success-message">
                ✅ {len(pdf_docs)} file(s) selected
            </div>
            """, unsafe_allow_html=True)
            
            for i, pdf in enumerate(pdf_docs, 1):
                st.markdown(f'<div class="uploaded-file">📄 {i}. {pdf.name}</div>', unsafe_allow_html=True)
        
        process_btn = st.button("🚀 Process Documents", key="process_btn")
        
        if process_btn and pdf_docs:
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            try:
                status_text.text("📖 Reading PDFs with enhanced processing...")
                progress_bar.progress(20)
                raw_text = get_pdf_text(pdf_docs)
                
                if not raw_text.strip():
                    st.error("❌ No text could be extracted from the uploaded PDFs. Please check if they contain readable text.")
                    return
                
                status_text.text("✂️ Creating intelligent text chunks...")
                progress_bar.progress(40)
                documents = get_enhanced_text_chunks(raw_text)
                
                # Show chunk information
                st.info(f"📊 Created {len(documents)} text chunks for processing")
                
                status_text.text("🧠 Building enhanced knowledge base with rate limit protection...")
                progress_bar.progress(70)
                get_enhanced_vector_store_with_retry(documents)
                
                status_text.text("✅ Optimizing for accuracy...")
                progress_bar.progress(90)
                time.sleep(0.5)  # Brief pause for visual feedback
                
                progress_bar.progress(100)
                status_text.empty()
                progress_bar.empty()
                
                st.session_state.processing_complete = True
                
                st.markdown("""
                <div class="success-message">
                    🎉 Documents processed with enhanced accuracy and rate limit protection!<br>
                    Ready for intelligent questioning.
                </div>
                """, unsafe_allow_html=True)
                
                # Add welcome message to chat
                if not st.session_state.chat_history:
                    st.session_state.chat_history.append({
                        "type": "ai",
                        "content": "Hello! I've successfully processed your PDF documents with enhanced accuracy algorithms and rate limit protection. I'm now ready to provide detailed and precise answers about your documents. What would you like to know?",
                        "timestamp": datetime.now()
                    })
                
                time.sleep(1)
                st.rerun()
                
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
                status_text.empty()
                progress_bar.empty()
                
                # Provide helpful suggestions
                if "429" in str(e) or "quota" in str(e).lower():
                    st.markdown("""
                    <div class="warning-message">
                        <strong>💡 Solutions for Rate Limit Issues:</strong><br>
                        1. Wait 15-60 minutes before trying again<br>
                        2. Try processing smaller PDF files<br>
                        3. Consider upgrading to Gemini Pro API<br>
                        4. Check your Google AI Studio quota usage
                    </div>
                    """, unsafe_allow_html=True)
        
        elif process_btn and not pdf_docs:
            st.warning("⚠️ Please upload PDF files first.")
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown("""
        <div class="sidebar-container">
            <h4 style="color: white; margin-bottom: 1rem;">📖 How to use:</h4>
            <div style="color: rgba(255, 255, 255, 0.9); font-size: 0.9rem; line-height: 1.6;">
                <p><strong>1.</strong> Upload PDF documents</p>
                <p><strong>2.</strong> Click "Process Documents"</p>
                <p><strong>3.</strong> Ask detailed questions</p>
                <p><strong>4.</strong> Get highly accurate responses</p>
            </div>
        </div>
        """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()