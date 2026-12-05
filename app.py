import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer, util
import pandas as pd

st.set_page_config(page_title="Project Echo | AI Memory", page_icon="🧠", layout="wide")

st.markdown("""
<style>
.stApp{background:radial-gradient(circle at top right,#18213b 0%,#080d1c 48%);color:#e5ecff}
[data-testid="stHeader"]{background:transparent}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0c1325,#080d1c);border-right:1px solid #25314b}
[data-testid="stSidebar"] *{color:#dce6ff}
h1,h2,h3,h4{color:#eef3ff!important}
p,label,.stMarkdown{color:#c1cce3}
div[data-testid="stMetric"]{background:linear-gradient(145deg,#172238,#10182a);border:1px solid #2b3956;padding:18px;border-radius:16px}
div[data-testid="stMetricLabel"]{color:#9aa8c5!important} div[data-testid="stMetricValue"]{color:#e9efff!important}
.stButton>button{background:linear-gradient(90deg,#6d28d9,#8b5cf6);color:white;border:1px solid #9b7bff;border-radius:10px;font-weight:650}
.stButton>button:hover{background:linear-gradient(90deg,#7c3aed,#a78bfa);color:white;border:1px solid #c4b5fd}
[data-testid="stFileUploader"]{background:#111a2e;border:1px dashed #526488;border-radius:14px;padding:12px}
.echo-card{background:linear-gradient(145deg,#172238,#10182a);border:1px solid #2b3956;border-radius:16px;padding:18px 20px;margin:8px 0 14px}
.echo-tag{display:inline-block;color:#67e8f9;background:#0b2938;border:1px solid #155e75;border-radius:20px;padding:3px 10px;font-size:12px;margin-bottom:8px}
.echo-muted{color:#9aa8c5;font-size:14px} hr{border-color:#26334d!important}
input,textarea{background:#0b1222!important;color:#e5ecff!important}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

def extract_text(file):
    if file.name.lower().endswith(".pdf"):
        reader = PdfReader(file)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if file.name.lower().endswith(".txt"):
        return file.getvalue().decode("utf-8", errors="ignore")
    return ""

def split_text(text, size=450, overlap=70):
    words=text.split(); step=max(1,size-overlap)
    return [" ".join(words[i:i+size]) for i in range(0,len(words),step) if words[i:i+size]]

for k,v in {"chunks":[],"sources":[],"embeddings":None}.items():
    if k not in st.session_state: st.session_state[k]=v

with st.sidebar:
    st.markdown("## 🧠 Project Echo")
    st.markdown('<div class="echo-muted">AI Organizational Memory Engine</div>',unsafe_allow_html=True)
    st.divider()
    page=st.radio("WORKSPACE NAVIGATION",["Dashboard","Document Upload","AI Knowledge Chat","Forgotten Knowledge Discovery","Knowledge Analytics","Settings"],format_func=lambda p:{"Dashboard":"🏠 Dashboard","Document Upload":"📄 Document Upload","AI Knowledge Chat":"💬 AI Knowledge Chat","Forgotten Knowledge Discovery":"🔎 Forgotten Knowledge","Knowledge Analytics":"📊 Knowledge Analytics","Settings":"⚙️ Settings"}[p])
    st.divider(); st.caption("🟢 Semantic search engine")
    st.caption(f"📚 {len(st.session_state.chunks)} indexed knowledge units")
    st.caption("TRIVORA 2026 • Prototype")

st.markdown('<div class="echo-card"><div class="echo-tag">LIVE INTELLIGENCE WORKSPACE</div><h1>Project Echo</h1><div class="echo-muted">Your organization’s memory, reimagined — retrieve historical decisions and discover potentially forgotten solutions.</div></div>',unsafe_allow_html=True)

if page=="Dashboard":
    st.subheader("Command Center")
    a,b,c,d=st.columns(4)
    a.metric("Documents Indexed",len(set(st.session_state.sources)))
    b.metric("Knowledge Units",len(st.session_state.chunks))
    c.metric("Search Engine","Ready" if st.session_state.chunks else "Waiting")
    d.metric("Memory Sources",len(set(st.session_state.sources)))
    l,r=st.columns([1.2,1])
    with l: st.markdown('<div class="echo-card"><div class="echo-tag">QUICK START</div><h3>Build organizational memory</h3><p>Upload PDF or TXT reports, index the text, then search for historical information.</p></div>',unsafe_allow_html=True)
    with r: st.markdown('<div class="echo-card"><div class="echo-tag">CORE CAPABILITIES</div><h3>Knowledge retrieval</h3><p>• Semantic document search<br>• Historical solution discovery<br>• Source-aware results<br>• Knowledge analytics</p></div>',unsafe_allow_html=True)

elif page=="Document Upload":
    st.subheader("Document Upload")
    st.markdown('<div class="echo-muted">Add reports, technical notes, decisions, and incident documents to memory.</div>',unsafe_allow_html=True)
    files=st.file_uploader("Choose PDF or TXT documents",type=["pdf","txt"],accept_multiple_files=True)
    if st.button("⚡ Process & Index Documents",type="primary"):
        if not files: st.warning("Please select at least one document.")
        else:
            chunks=[]; names=[]
            with st.spinner("Extracting text and building semantic index..."):
                for f in files:
                    for chunk in split_text(extract_text(f)):
                        if chunk.strip(): chunks.append(chunk); names.append(f.name)
                if chunks:
                    st.session_state.chunks=chunks; st.session_state.sources=names
                    st.session_state.embeddings=load_model().encode(chunks,convert_to_tensor=True,normalize_embeddings=True)
            if chunks: st.success(f"Indexed {len(chunks)} knowledge units from {len(files)} file(s).")
            else: st.error("No selectable text found. Scanned PDFs may require OCR.")
    if st.session_state.sources:
        st.markdown("### Indexed files")
        st.dataframe(pd.DataFrame({"Source":sorted(set(st.session_state.sources))}),use_container_width=True,hide_index=True)

elif page=="AI Knowledge Chat":
    st.subheader("AI Knowledge Chat")
    question=st.text_input("Ask your organization’s memory",placeholder="What solution was used for the previous server issue?")
    k=st.slider("Number of results",1,8,3)
    if st.button("🔍 Search Memory",type="primary"):
        if not st.session_state.chunks: st.warning("Upload and process documents first.")
        elif not question.strip(): st.warning("Enter a question.")
