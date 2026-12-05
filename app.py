import streamlit as st
import pandas as pd
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer, util
from datetime import datetime
import hashlib
from google import genai

st.set_page_config(page_title="Project Echo | Organizational Memory", page_icon="🧠", layout="wide")

# -------------------- STYLE --------------------
st.markdown("""
<style>
.stApp{background:radial-gradient(circle at top right,#18213b 0%,#080d1c 52%);color:#e5ecff}
[data-testid="stHeader"]{background:transparent}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0c1325,#080d1c);border-right:1px solid #25314b}
[data-testid="stSidebar"] *{color:#dce6ff}
h1,h2,h3,h4{color:#eef3ff!important}
p,label,.stMarkdown{color:#c1cce3}
div[data-testid="stMetric"]{background:linear-gradient(145deg,#172238,#10182a);border:1px solid #2b3956;padding:16px;border-radius:15px}
div[data-testid="stMetricLabel"]{color:#9aa8c5!important}
div[data-testid="stMetricValue"]{color:#e9efff!important}
.stButton>button{background:linear-gradient(90deg,#6d28d9,#8b5cf6);color:white;border:1px solid #9b7bff;border-radius:10px;font-weight:650}
.stButton>button:hover{background:linear-gradient(90deg,#7c3aed,#a78bfa);color:white}
[data-testid="stFileUploader"]{background:#111a2e;border:1px dashed #526488;border-radius:14px;padding:12px}
.echo-card{background:linear-gradient(145deg,#172238,#10182a);border:1px solid #2b3956;border-radius:16px;padding:18px 20px;margin:8px 0 14px}
.echo-tag{display:inline-block;color:#67e8f9;background:#0b2938;border:1px solid #155e75;border-radius:20px;padding:3px 10px;font-size:12px;margin-bottom:8px}
.echo-muted{color:#9aa8c5;font-size:14px}
hr{border-color:#26334d!important}
</style>
""", unsafe_allow_html=True)

# -------------------- MODEL / TEXT --------------------
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

def extract_text(upload):
    try:
        if upload.name.lower().endswith(".pdf"):
            pdf = PdfReader(upload)
            return "\n".join(page.extract_text() or "" for page in pdf.pages)
        if upload.name.lower().endswith(".txt"):
            return upload.getvalue().decode("utf-8", errors="replace")
    except Exception as exc:
        st.error(f"Could not read {upload.name}: {exc}")
    return ""

def chunk_text(text, words_per_chunk=220, overlap=40):
    words = text.split()
    if not words:
        return []
    stride = max(1, words_per_chunk-overlap)
    return [" ".join(words[i:i+words_per_chunk]) for i in range(0, len(words), stride)]

def make_index(records):
    model = load_model()
    texts = [r["text"] for r in records]
    embeddings = model.encode(texts, convert_to_tensor=True, normalize_embeddings=True)
    return embeddings

def run_search(query, top_k=4, threshold=0.0):
    if not query.strip() or not st.session_state.records or st.session_state.index is None:
        return []
    model = load_model()
    qvec = model.encode(query, convert_to_tensor=True, normalize_embeddings=True)
    sims = util.cos_sim(qvec, st.session_state.index)[0]
    order = sims.argsort(descending=True)
    found = []
    for pos in order[:top_k]:
        i = int(pos)
        score = float(sims[i])
        if score >= threshold:
            rec = dict(st.session_state.records[i])
            rec["score"] = score
            found.append(rec)
    return found

def gemini_answer(question, evidence, prior_turns=None):
    """Generate an answer grounded in retrieved document evidence."""
    api_key = st.secrets.get("GEMINI_API_KEY", "")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing. Add it in Streamlit Cloud → Settings → Secrets.")
    if not evidence:
        return "I could not find relevant passages in the indexed documents. Try another query or upload more documents."
    client = genai.Client(api_key=api_key)
    evidence_text = "\n\n".join(
        f"[Source: {item['source']} | Passage {item['chunk_id']} | similarity {item['score']:.3f}]\n{item['text']}"
        for item in evidence
    )
    history_text = ""
    if prior_turns:
        history_text = "\nPrevious conversation (for follow-up context):\n" + "\n".join(
            f"{turn['role']}: {turn['content']}" for turn in prior_turns[-6:]
        )
    prompt = f"""You are Project Echo, an organizational memory assistant.
