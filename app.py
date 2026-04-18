import os
import streamlit as st
from pipeline import DocumentIndexer, DocumentRetriever, AnswerGenerator

st.set_page_config(
    page_title="ColPali Multi-Modal RAG",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Define custom CSS to make it look premium ---
st.markdown("""
<style>
    .reportview-container {
        margin-top: -2em;
    }
    .stDeployButton {display:none;}
    footer {visibility: hidden;}
    #MainMenu {visibility: hidden;}
    .css-15zrgzn {display: none;}
</style>
""", unsafe_allow_html=True)

# --- Persistent Session State Setup ---
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "index_ready" not in st.session_state:
    st.session_state.index_ready = False
if "pdf_path" not in st.session_state:
    st.session_state.pdf_path = None
if "index_name" not in st.session_state:
    st.session_state.index_name = "streamlit_index"

# --- Main Logic ---

st.title("📚 Multi-Modal Vision RAG")
st.markdown(
    "Upload highly complex PDFs (Charts, Tables, dense diagrams) and ask questions. "
    "Unlike OCR, **ColPali views the page as an image**, meaning spatial structures are preserved perfectly. "
    "Powered by **ColPali** (Vision Retrieval) & **Gemini 1.5 Flash** (Vision Generation)."
)

# --- Sidebar Configuration ---
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # 1. API Key Injection
    existing_key = os.environ.get("GEMINI_API_KEY", "")
    api_key_input = st.text_input(
        "Gemini API Key", 
        type="password", 
        value=existing_key,
        help="Required for Answer Generation. Get one at Google AI Studio."
    )
    if api_key_input:
        os.environ["GEMINI_API_KEY"] = api_key_input

    st.divider()

    st.header("📄 Document Ingestion")
    st.markdown("*Requires step-by-step visual processing initially.*")
    
    # 2. File Uploading
    uploaded_file = st.file_uploader("Upload a PDF Document", type=["pdf"])
    
    if uploaded_file is not None:
        index_folder = os.path.join(".byaldi", st.session_state.index_name)
        
        if os.path.exists(index_folder):
            if st.button("⚡ Fast Load Existing Index (Instant Bypass)", use_container_width=True):
                temp_dir = "data"
                os.makedirs(temp_dir, exist_ok=True)
                temp_pdf_path = os.path.join(temp_dir, "streamlit_uploaded.pdf")
                with open(temp_pdf_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                st.session_state.pdf_path = temp_pdf_path
                st.session_state.index_ready = True
                st.success("⚡ Loaded previously saved visual index instantly! Ready to chat.")

        # Check if the user pressed the complete Re-Index button
        if st.button("🚀 Re-Index Document (Run ColPali - Takes 1-3 Mins)", use_container_width=True):
            with st.spinner("Running Vision Transformer over PDF Pages... No OCR! Please wait..."):
                # Save uploaded file locally
                temp_dir = "data"
                os.makedirs(temp_dir, exist_ok=True)
                temp_pdf_path = os.path.join(temp_dir, "streamlit_uploaded.pdf")
                with open(temp_pdf_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                
                st.session_state.pdf_path = temp_pdf_path
                
                # Execute Pipeline Indexing
                try:
                    indexer = DocumentIndexer()
                    indexer.index_pdf(st.session_state.pdf_path, st.session_state.index_name)
                    st.session_state.index_ready = True
                    st.success("✅ Visually indexed successfully!")
                except Exception as e:
                    st.error(f"Error during indexing: {e}")

# --- Initialize Pipeline Components ---
# We initialize these components centrally only if the index and keys are ready
retriever = None
generator = None

# Using Streamlit caching to avoid reloading the huge Bi-Encoder every interaction
@st.cache_resource
def load_retriever(idx_name):
    return DocumentRetriever(idx_name)

if st.session_state.index_ready and st.session_state.pdf_path:
    if os.environ.get("GEMINI_API_KEY"):
        try:
            retriever = load_retriever(st.session_state.index_name)
            generator = AnswerGenerator()  # Instantiates Gemini
        except Exception as e:
            st.error(f"Failed to load engine components: {e}")
    else:
         st.warning("⚠️ Please provide a Gemini API Key in the sidebar to power the QA generation phase.")

# --- Chat Interface (Main Column) ---

# Re-render history
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        
        # Display Source Attributions if this message has them
        if "sources" in msg and msg["sources"]:
            with st.expander("🔍 Show Grounding Sources (Extracted Page Images)", expanded=False):
                # Dynamically arrange images depending on K length
                cols = st.columns(len(msg["sources"]))
                for col, src in zip(cols, msg["sources"]):
                    col.image(
                        src["image"], 
                        caption=f"Page {src['page_num']} (SimScore: {src['score']:.2f})", 
                        use_container_width=True
                    )

# Input Box
if prompt := st.chat_input("Ask a question about the document..."):
    # Guard clauses
    if not st.session_state.index_ready:
        st.error("❌ Please upload and Index a document in the sidebar first.")
        st.stop()
    if not retriever or not generator:
        st.error("❌ Please ensure the Gemini API key is configured.")
        st.stop()

    # Add user message to state and UI
    st.session_state.chat_history.append({"role": "user", "content": prompt, "sources": None})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Process assistant payload
    with st.chat_message("assistant"):
        with st.spinner("ColPali is fetching contextual layouts..."):
            try:
                # 1. Retrieve the visually most similar pages (Increased to top 4 pages for better context coverage)
                pages = retriever.search(prompt, st.session_state.pdf_path, k=4)
                
                # Render source attribution BEFORE answering so User knows grounding is real
                st.markdown("##### Source Attribution:")
                img_cols = st.columns(len(pages))
                for idx, (col, page) in enumerate(zip(img_cols, pages)):
                    col.image(
                        page["image"], 
                        caption=f"Source Context {idx + 1} | Page {page['page_num']}", 
                        use_container_width=True
                    )
                
                # 2. VLM Generation based on those layouts
                with st.spinner("Gemini is reading the visuals to synthesize your answer..."):
                    answer = generator.generate_answer(prompt, pages)
                
                st.markdown(answer)
                
                # Keep state to survive rerenders
                st.session_state.chat_history.append({
                    "role": "assistant", 
                    "content": answer, 
                    "sources": pages
                })
                
            except Exception as e:
                st.error(f"Failed to generate answer: {e}")
