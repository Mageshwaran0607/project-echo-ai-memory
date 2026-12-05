import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer, util
import io

st.set_page_config(
    page_title="Project Echo AI Knowledge Engine",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 Project Echo AI Knowledge Engine")
st.caption("AI Organizational Memory | Search forgotten knowledge across documents")

@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()

def extract_text(file):
    if file.name.lower().endswith(".pdf"):
        reader = PdfReader(file)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    elif file.name.lower().endswith(".txt"):
        return file.read().decode("utf-8", errors="ignore")
    return ""

def split_text(text, chunk_size=500):
    words = text.split()
    return [
        " ".join(words[i:i + chunk_size])
        for i in range(0, len(words), chunk_size)
    ]

st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Select page",
    ["Dashboard", "Document Upload", "AI Knowledge Chat", "Forgotten Knowledge Discovery"]
)

if "chunks" not in st.session_state:
    st.session_state.chunks = []

if "sources" not in st.session_state:
    st.session_state.sources = []

if page == "Dashboard":
    st.header("Command Center")
    col1, col2, col3 = st.columns(3)
    col1.metric("Documents Indexed", len(st.session_state.sources))
    col2.metric("Knowledge Units", len(st.session_state.chunks))
    col3.metric("AI Engine", "Ready" if st.session_state.chunks else "Waiting")

    st.info("Upload your project documents to build your organizational memory.")

elif page == "Document Upload":
    st.header("📄 Document Upload")
    files = st.file_uploader(
        "Upload PDF or TXT documents",
        type=["pdf", "txt"],
        accept_multiple_files=True
    )

    if st.button("Process Documents", type="primary"):
        if not files:
            st.warning("Please upload at least one document.")
        else:
            all_chunks = []
            source_names = []

            with st.spinner("Extracting and indexing document knowledge..."):
                for file in files:
                    text = extract_text(file)
                    chunks = split_text(text)

                    for chunk in chunks:
                        if chunk.strip():
                            all_chunks.append(chunk)
                            source_names.append(file.name)

                if all_chunks:
                    embeddings = model.encode(
                        all_chunks,
                        convert_to_tensor=True,
                        normalize_embeddings=True
                    )
                    st.session_state.chunks = all_chunks
                    st.session_state.sources = source_names
                    st.session_state.embeddings = embeddings
                    st.success(f"Successfully indexed {len(all_chunks)} knowledge units!")
                else:
                    st.error("No text found. Scanned PDFs may need OCR.")

elif page == "AI Knowledge Chat":
    st.header("💬 AI Knowledge Chat")

    question = st.text_input(
        "Ask your organization's memory",
        placeholder="What solution was used for the previous server issue?"
    )

    if st.button("Search Memory", type="primary"):
        if not st.session_state.chunks:
            st.warning("Please upload and process documents first.")
        elif not question.strip():
            st.warning("Enter a question.")
        else:
            with st.spinner("Searching organizational memory..."):
                query_embedding = model.encode(
                    question,
                    convert_to_tensor=True,
                    normalize_embeddings=True
                )

                scores = util.cos_sim(
                    query_embedding,
                    st.session_state.embeddings
                )[0]

                top_results = scores.topk(
                    min(3, len(st.session_state.chunks))
                )

                st.subheader("Relevant Knowledge")
                for score, index in zip(
                    top_results.values,
                    top_results.indices
                ):
                    idx = int(index)
                    st.markdown(f"**Source:** {st.session_state.sources[idx]}")
                    st.markdown(f"**Relevance:** {float(score):.2f}")
                    st.write(st.session_state.chunks[idx])
                    st.divider()

elif page == "Forgotten Knowledge Discovery":
    st.header("🔍 Forgotten Knowledge Discovery")
    st.write(
        "Find potentially useful historical knowledge related to a current problem."
    )

    problem = st.text_area(
        "Describe the current problem",
        placeholder="Example: Our checkout service is experiencing a server error."
    )

    if st.button("Discover Historical Solutions", type="primary"):
        if not st.session_state.chunks:
            st.warning("Upload documents first.")
        elif not problem.strip():
            st.warning("Describe the current problem.")
        else:
            query_embedding = model.encode(
                problem,
                convert_to_tensor=True,
                normalize_embeddings=True
            )

            scores = util.cos_sim(
                query_embedding,
                st.session_state.embeddings
            )[0]

            top_results = scores.topk(min(5, len(st.session_state.chunks)))

            st.subheader("Potentially Relevant Historical Knowledge")
            for score, index in zip(
                top_results.values,
                top_results.indices
            ):
                idx = int(index)
                st.markdown(
                    f"### {st.session_state.sources[idx]}"
                )
                st.write(f"Similarity score: {float(score):.2f}")
                st.write(st.session_state.chunks[idx])
                st.divider()

st.sidebar.caption("Project Echo | TRIVORA 2026")
