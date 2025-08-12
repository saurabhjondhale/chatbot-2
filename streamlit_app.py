import os
import faiss
import pickle
import streamlit as st
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import normalize

# ----------------------
# SETTINGS
# ----------------------
DATA_FOLDER = ""  # Folder containing your OCR .txt files
DB_PATH = "ocr_faiss.index"
META_PATH = "ocr_metadata.pkl"
CHUNK_SIZE = 500  # characters per chunk

# ----------------------
# LOAD EMBEDDING MODEL
# ----------------------
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

embed_model = load_model()

# ----------------------
# HELPER FUNCTIONS
# ----------------------
def chunk_text(text, chunk_size=500):
    return [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]

def build_vector_db():
    texts = []
    metadata = []

    for filename in os.listdir(DATA_FOLDER):
        if filename.endswith(".txt"):
            file_path = os.path.join(DATA_FOLDER, filename)
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                file_text = f.read()

            chunks = chunk_text(file_text, CHUNK_SIZE)
            for idx, chunk in enumerate(chunks):
                texts.append(chunk)
                metadata.append({"file": filename, "chunk_id": idx})

    embeddings = embed_model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
    embeddings = normalize(embeddings)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    faiss.write_index(index, DB_PATH)
    with open(META_PATH, "wb") as f:
        pickle.dump(metadata, f)

def load_vector_db():
    index = faiss.read_index(DB_PATH)
    with open(META_PATH, "rb") as f:
        metadata = pickle.load(f)
    return index, metadata

def search(query, top_k=5):
    q_emb = embed_model.encode([query], convert_to_numpy=True)
    q_emb = normalize(q_emb)
    scores, idxs = index.search(q_emb, top_k)
    results = []
    for score, idx in zip(scores[0], idxs[0]):
        results.append((metadata[idx], score))
    return results

# ----------------------
# STREAMLIT UI
# ----------------------
st.title("📜 OCR Text Chatbot")
st.write("Search your OCR-extracted documents easily.")

# Build index if not exists
if not os.path.exists(DB_PATH):
    st.info("No FAISS index found. Building one now...")
    build_vector_db()
    st.success("Index built successfully!")

index, metadata = load_vector_db()

query = st.text_input("Enter your search query:")

if query:
    results = search(query, top_k=5)
    for meta, score in results:
        file_path = os.path.join(DATA_FOLDER, meta["file"])
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            chunks = chunk_text(f.read(), CHUNK_SIZE)
        st.subheader(f"{meta['file']} [Chunk {meta['chunk_id']}] — Score: {score:.4f}")
        st.write(chunks[meta["chunk_id"]])
