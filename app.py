import streamlit as st
import os
import shutil
import json
import re
import config
from document_processor import DocumentProcessor
from vector_store import VectorStore
from llm_qa import GeminiQA

# Page Configuration
st.set_page_config(
    page_title="Multimodal RAG",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS STYLING
st.markdown("""
            <style>
                .stApp { font-family: 'Segoe UI', 'Helvetica Neue', sans-serif; }
                
                /* Uniform Card Styling */
                .source-card-ui {
                    background-color: #ffffff;
                    border: 1px solid #e0e0e0;
                    border-radius: 8px;
                    padding: 15px;
                    height: 180px; /* FIXED HEIGHT */
                    display: flex;
                    flex-direction: column;
                    justify-content: space-between;
                    box-shadow: 0 2px 4px rgba(0,0,0,0.05);
                    transition: transform 0.2s;
                    cursor: pointer;
                    overflow: hidden;
                }
                .source-card-ui:hover {
                    border-color: #FF4B4B;
                    transform: translateY(-2px);
                    box-shadow: 0 4px 8px rgba(0,0,0,0.1);
                }
                
                .card-header {
                    font-weight: 700;
                    font-size: 0.75rem;
                    color: #d9534f;
                    text-transform: uppercase;
                    margin-bottom: 8px;
                }
                
                .card-preview {
                    font-size: 0.8rem;
                    color: #555;
                    flex-grow: 1;
                    overflow: hidden;
                    text-overflow: ellipsis;
                    display: -webkit-box;
                    -webkit-line-clamp: 4; /* Show max 4 lines */
                    -webkit-box-orient: vertical;
                }
                
                .card-footer {
                    font-size: 0.7rem;
                    color: #999;
                    margin-top: 10px;
                    border-top: 1px solid #f0f0f0;
                    padding-top: 5px;
                    text-align: right;
                }
                
                /* Hide default buttons inside the grid to make custom clickable areas work better conceptually */
                .stButton button {
                    width: 100%;
                }
            </style>""", 
        unsafe_allow_html=True)

# Session State 
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'vector_store_ready' not in st.session_state:
    st.session_state.vector_store_ready = False
if 'expanded_sources' not in st.session_state:
    st.session_state.expanded_sources = set()

# Check Existing Data 
def check_existing_data():
    db_exists = os.path.exists(config.CHROMA_DB_DIR) and os.listdir(config.CHROMA_DB_DIR)
    images_exist = os.path.exists(config.IMAGES_DIR) and os.listdir(config.IMAGES_DIR)
    return db_exists and images_exist

# Reset System 
def reset_system():
    try:
        if os.path.exists(config.CHROMA_DB_DIR): shutil.rmtree(config.CHROMA_DB_DIR)
        if os.path.exists(config.IMAGES_DIR): shutil.rmtree(config.IMAGES_DIR)
        if os.path.exists(config.PDF_PATH): os.remove(config.PDF_PATH)
    except: pass
    st.session_state.chat_history = []
    st.session_state.vector_store_ready = False
    st.session_state.expanded_sources = set()
    st.rerun()

# Source Details (Big Pop-up) 
@st.dialog("Source Detail View", width="large")
def show_source_details(res):
    meta = res['metadata']
    content = res['content']
    score = res['score']
    
    # Header
    c1, c2 = st.columns([3, 1])
    with c1:
        st.caption(f"SOURCE TYPE: {meta.get('type', 'TEXT').upper()}")
    with c2:
        st.caption(f"RELEVANCE SCORE: {score:.2f}")
    
    st.divider()
    
    # Content
    if meta['type'] == 'image' and meta['image_path'] != "None":
        img_path = os.path.join(config.IMAGES_DIR, meta['image_path'])
        if os.path.exists(img_path):
            st.image(img_path, caption=f"Extracted from Page {meta.get('page')}", use_container_width=True)
            st.markdown(f"**AI Description:**\n{content}")
        else:
            st.error("Image file not found.")
            
    elif "{" in content and "}" in content:
        st.markdown("### Data Table")
        try:
            # Try to parse JSON grid
            json_match = re.search(r'\[.*\]', content, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group(0))
                st.dataframe(data, use_container_width=True)
            else:
                st.code(content, language="json")
        except:
            st.code(content, language="json")
            
    else:
        st.markdown(content)
        
    st.info(f"Source Location: Page {meta.get('page', 'Unknown')}")


# INITIALIZATION 
if not st.session_state.vector_store_ready:
    if check_existing_data():
        st.session_state.vector_store_ready = True
        if not st.session_state.chat_history:
             st.session_state.chat_history.append({"role": "assistant", "content": " **Pre-loaded Qatar_test_doc.pdf.** Ready for analysis."})

# SIDEBAR 
with st.sidebar:
    st.header("CONTROL PANEL")
    if not config.GOOGLE_API_KEY or "PASTE" in config.GOOGLE_API_KEY:
        st.error("API Key Missing")
        st.stop()
    
    if st.session_state.vector_store_ready:
        st.success("Document Active")
        if st.button("Upload New Document"):
            reset_system()
        if st.button("Clear History"):
            st.session_state.chat_history = []
            st.session_state.expanded_sources = set()
            st.rerun()
    else:
        uploaded_file = st.file_uploader("Ingest Document (PDF)", type=['pdf'])
        if uploaded_file:
            with st.spinner("Processing..."):
                config.create_directories()
                save_path = config.PDF_PATH
                with open(save_path, "wb") as f: f.write(uploaded_file.getbuffer())
                processor = DocumentProcessor(save_path)
                chunks = processor.process_document()
                processor.close()
                vs = VectorStore()
                vs.create_new_index(chunks)
                st.session_state.vector_store_ready = True
                st.session_state.chat_history = []
                st.rerun()

# MAIN INTERFACE 
st.subheader("Multimodal RAG-Based Chatbot")

if not st.session_state.vector_store_ready:
    st.info("Please upload a document.")
else:
    # Chat Loop
    for i, msg in enumerate(st.session_state.chat_history):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            
            # Source Logic
            if msg["role"] == "assistant" and "source_data" in msg:
                btn_key = f"toggle_{i}"
                is_expanded = i in st.session_state.expanded_sources
                
                label = "HIDE SOURCES" if is_expanded else "VIEW SOURCES"
                
                if st.button(label, key=btn_key):
                    if is_expanded: st.session_state.expanded_sources.remove(i)
                    else: st.session_state.expanded_sources.add(i)
                    st.rerun()
                
                if is_expanded:
                    #Show Top 4 Sources
                    results = sorted(msg['source_data'], key=lambda x: x['score'], reverse=True)[:4]
                    
                    cols = st.columns(4)
                    
                    for idx, res in enumerate(results):
                        meta = res['metadata']
                        content = res['content']
                        
                        # Pretty Label
                        s_type = "TEXT SEGMENT"
                        if meta['type'] == 'image': s_type = "VISUAL CHART"
                        elif "{" in content: s_type = "DATA TABLE"
                        
                        # Clean Preview Text
                        preview_text = content.replace("\n", " ")
                        
                        with cols[idx]:
                            
                            with st.container():
                                # Render the "Card Visuals" using Markdown/HTML
                                st.markdown(f"""
                                <div class="source-card-ui">
                                    <div class="card-header">{idx+1}. {s_type}</div>
                                    <div class="card-preview">{preview_text}</div>
                                    <div class="card-footer">Pg {meta.get('page')} • {res['score']:.2f}</div>
                                </div>
                                """, unsafe_allow_html=True)
                                
                                # Invisible full-width button covering the area (simulated by being right below)
                                if st.button("Full View", key=f"open_{i}_{idx}"):
                                    show_source_details(res)


    # Input
    query = st.chat_input("Ask any question...")
    if query:
        st.session_state.chat_history.append({"role": "user", "content": query})
        st.rerun()

if st.session_state.chat_history and st.session_state.chat_history[-1]["role"] == "user":
    with st.chat_message("assistant"):
        with st.spinner("Analyzing..."):
            try:
                query_text = st.session_state.chat_history[-1]["content"]
                vs = VectorStore()
                qa = GeminiQA(config.GOOGLE_API_KEY)
                rewritten, _ = qa.contextualize_query(query_text, st.session_state.chat_history[:-1])
                raw_results = vs.search(rewritten, k=6) # Fetch 6, show top 4
                resp = qa.generate_answer(rewritten, raw_results, [])
                
                st.markdown(resp['answer'])
                st.session_state.chat_history.append({
                    "role": "assistant", "content": resp['answer'], "source_data": raw_results
                })
                st.rerun()
            except Exception as e:
                st.error(str(e))