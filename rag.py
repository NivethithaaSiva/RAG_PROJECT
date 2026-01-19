# streamlit_app.py
 
import streamlit as st
import faiss
import numpy as np
from pdfminer.high_level import extract_text
from sentence_transformers import SentenceTransformer
 
# --- Helper functions ---
def parse_pdf(pdf_path: str) -> str:
    return extract_text(pdf_path)
 
def chunk_text(text: str, chunk_size: int = 200, overlap: int = 50):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        if end == len(words):
            break
        start = end - overlap
    return chunks
 
def embed_chunks(chunks, model):
    embeddings = model.encode(chunks, normalize_embeddings=True)
    return np.array(embeddings)
 
def build_index(embeddings):
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # cosine similarity if normalized
    index.add(embeddings.astype(np.float32))
    return index
 
def search(query, model, index, chunks, top_k=3):
    q_emb = model.encode([query], normalize_embeddings=True)
    D, I = index.search(np.array(q_emb).astype(np.float32), top_k)
    results = []
    for score, idx in zip(D[0], I[0]):
        results.append((chunks[idx], float(score)))
    return results
 
# --- Streamlit UI ---
st.title("📘 AI-Powered Knowledge Engine (Demo)")
 
uploaded_file = st.file_uploader("Upload a PDF knowledge base", type=["pdf"])
 
if uploaded_file:
    # Parse and prepare chunks
    text = parse_pdf(uploaded_file)
    chunks = chunk_text(text)
 
    # Embeddings + FAISS
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    embeddings = embed_chunks(chunks, model)
    index = build_index(embeddings)
 
    st.success(f"Indexed {len(chunks)} chunks from your document.")
 
    # Query interface
    query = st.text_input("Ask a support question:")
    if query:
        results = search(query, model, index, chunks)
        st.subheader("🔎 Top Matches")
        for i, (chunk, score) in enumerate(results, 1):
            st.markdown(f"**Result {i} (score={score:.2f})**")
            st.write(chunk[:200] + "...")
 