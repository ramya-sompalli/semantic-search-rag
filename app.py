# app.py
# Semantic Search with RAG — Full UI

import streamlit as st
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from utils import load_pickle
from groq import Groq
from dotenv import load_dotenv
import os
from download_data import setup
setup()
# ── Config ────────────────────────────────────────
load_dotenv()
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# ── Page setup ────────────────────────────────────
st.set_page_config(
    page_title="Semantic Search + RAG",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ── Custom CSS ────────────────────────────────────
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 50%, #16213e 100%);
        color: #ffffff;
    }
    #MainMenu, footer, header {visibility: hidden;}

    .hero {
        text-align: center;
        padding: 2.5rem 1rem 1.5rem;
    }
    .hero h1 {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(90deg, #00d4ff, #7b2ff7, #00d4ff);
        background-size: 200%;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.3rem;
    }
    .hero p {
        color: #aaaaaa;
        font-size: 1rem;
        margin: 0;
    }

    .stats-bar {
        display: flex;
        justify-content: center;
        gap: 2rem;
        padding: 1rem 0 1.5rem;
        flex-wrap: wrap;
    }
    .stat-item { text-align: center; }
    .stat-number {
        font-size: 1.4rem;
        font-weight: 700;
        color: #00d4ff;
    }
    .stat-label {
        font-size: 0.75rem;
        color: #aaaaaa;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    .stTextInput input {
        background: #1e1e35 !important;
        border: 1.5px solid #3a3a5a !important;
        border-radius: 12px !important;
        color: #ffffff !important;
        font-size: 1rem !important;
        padding: 0.75rem 1rem !important;
    }
    .stTextInput input:focus {
        border-color: #00d4ff !important;
        box-shadow: 0 0 0 2px rgba(0,212,255,0.15) !important;
    }
    .stTextInput input::placeholder {
        color: #666688 !important;
    }

    .rag-box {
        background: linear-gradient(135deg, #0d2137, #1a1a3e);
        border: 1px solid #00d4ff55;
        border-left: 4px solid #00d4ff;
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        margin: 1rem 0;
        color: #ffffff;
        font-size: 1rem;
        line-height: 1.8;
    }

    .section-header {
        font-size: 1.1rem;
        font-weight: 600;
        color: #cccccc;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin: 1.5rem 0 0.75rem;
    }

    .result-card {
        background: #252540;
        border: 1px solid #3a3a5a;
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.6rem;
        transition: border-color 0.2s, transform 0.1s;
    }
    .result-card:hover {
        border-color: #00d4ff66;
        transform: translateX(3px);
    }
    .result-title {
        font-size: 0.95rem;
        font-weight: 700;
        color: #ffffff;
        margin-bottom: 0.4rem;
    }
    .result-text {
        font-size: 0.83rem;
        color: #cccccc;
        line-height: 1.6;
        margin-bottom: 0.5rem;
    }
    .result-score {
        font-size: 0.75rem;
        color: #00d4ff;
        font-family: monospace;
        font-weight: 600;
    }
    .result-score-bad {
        font-size: 0.75rem;
        color: #ff6b6b;
        font-family: monospace;
        font-weight: 600;
    }

    .metric-row {
        display: flex;
        gap: 1rem;
        margin: 1.5rem 0;
        flex-wrap: wrap;
    }
    .metric-card {
        flex: 1;
        min-width: 140px;
        background: #252540;
        border: 1px solid #3a3a5a;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
    }
    .metric-card.highlight {
        border-color: #00d4ff55;
        background: linear-gradient(135deg, #0d2137, #1a1a3e);
    }
    .metric-val {
        font-size: 1.6rem;
        font-weight: 700;
        color: #00d4ff;
    }
    .metric-val.green { color: #00ff88; }
    .metric-lbl {
        font-size: 0.75rem;
        color: #aaaaaa;
        margin-top: 0.2rem;
    }

    .col-label {
        font-size: 1rem;
        font-weight: 700;
        padding: 0.5rem 0 0.75rem;
    }
    .col-label.semantic { color: #00d4ff; }
    .col-label.tfidf { color: #ff6b6b; }

    .divider {
        border: none;
        border-top: 1px solid #2a2a4a;
        margin: 1.5rem 0;
    }

    .empty-state {
        text-align: center;
        padding: 3rem 1rem;
        color: #555577;
    }
    .empty-state .arrow {
        font-size: 3rem;
        margin-bottom: 1rem;
    }
    .empty-state .main-text {
        font-size: 1rem;
        color: #7777aa;
    }
    .empty-state .sub-text {
        font-size: 0.85rem;
        margin-top: 0.5rem;
        color: #555577;
    }

    /* Make streamlit caption text lighter */
    .stCaption { color: #aaaaaa !important; }

    /* Spinner color */
    .stSpinner > div { border-top-color: #00d4ff !important; }
</style>
""", unsafe_allow_html=True)


# ── Load everything (cached) ──────────────────────
@st.cache_resource
def load_all():
    titles       = load_pickle("titles.pkl")
    texts        = load_pickle("texts.pkl")
    index        = faiss.read_index("data/index.faiss")
    model        = SentenceTransformer("all-MiniLM-L6-v2")
    vectorizer   = load_pickle("tfidf_vectorizer.pkl")
    tfidf_matrix = load_pickle("tfidf_matrix.pkl")
    return titles, texts, index, model, vectorizer, tfidf_matrix

titles, texts, index, model, vectorizer, tfidf_matrix = load_all()


# ── Search functions ──────────────────────────────

def semantic_search(query, k=5):
    query_vec = model.encode([query], convert_to_numpy=True)
    faiss.normalize_L2(query_vec)
    scores, indices = index.search(query_vec, k)
    return [{"title": titles[i], "text": texts[i][:800], "score": round(float(s), 4)}
            for s, i in zip(scores[0], indices[0])]

def tfidf_search(query, k=5):
    query_vec = vectorizer.transform([query])
    scores    = cosine_similarity(query_vec, tfidf_matrix).flatten()
    top_idx   = scores.argsort()[-k:][::-1]
    return [{"title": titles[i], "text": texts[i][:800], "score": round(float(scores[i]), 4)}
            for i in top_idx]

def ask_llm(query, context_docs):
    context = "\n\n".join([
        f"Document {i+1} — {doc['title']}:\n{doc['text']}"
        for i, doc in enumerate(context_docs[:3])
    ])
    prompt = f"""You are a helpful assistant. Answer the user's question
using ONLY the documents provided below. Be specific and concise (3-5 sentences).
If the answer is not in the documents, say so clearly.

Documents:
{context}

Question: {query}

Answer:"""
    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content


# ── Hero section ──────────────────────────────────
st.markdown("""
<div class="hero">
    <h1>🔍 Semantic Search + RAG</h1>
    <p>sentence-transformers · FAISS · Llama 3.3 · 50K Wikipedia articles</p>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="stats-bar">
    <div class="stat-item">
        <div class="stat-number">50K</div>
        <div class="stat-label">Documents Indexed</div>
    </div>
    <div class="stat-item">
        <div class="stat-number">384</div>
        <div class="stat-label">Vector Dimensions</div>
    </div>
    <div class="stat-item">
        <div class="stat-number">28.9%</div>
        <div class="stat-label">Better than TF-IDF</div>
    </div>
    <div class="stat-item">
        <div class="stat-number">&lt;100ms</div>
        <div class="stat-label">Search Latency</div>
    </div>
</div>
""", unsafe_allow_html=True)


# ── Search input ──────────────────────────────────
query = st.text_input(
    "",
    placeholder="Ask anything — e.g. symptoms of diabetes, how does photosynthesis work, what is gravity",
    label_visibility="collapsed"
)

if query:
    with st.spinner("Searching 50K documents..."):
        sem_results   = semantic_search(query)
        tfidf_results = tfidf_search(query)

    # RAG Answer
    st.markdown('<div class="section-header">🤖 RAG Answer</div>', unsafe_allow_html=True)
    st.caption("Llama 3.3 reads the top retrieved documents and answers your question")

    with st.spinner("Generating answer..."):
        try:
            answer = ask_llm(query, sem_results)
            st.markdown(f'<div class="rag-box">{answer}</div>', unsafe_allow_html=True)
        except Exception as e:
            st.error(f"LLM error: {e}")

    # Metrics
    avg_sem     = round(sum(r["score"] for r in sem_results)   / len(sem_results), 4)
    avg_tfidf   = round(sum(r["score"] for r in tfidf_results) / len(tfidf_results), 4)
    improvement = round(((avg_sem - avg_tfidf) / avg_tfidf) * 100, 1) if avg_tfidf > 0 else 0

    st.markdown(f"""
    <div class="metric-row">
        <div class="metric-card">
            <div class="metric-val">{avg_sem}</div>
            <div class="metric-lbl">Semantic Avg Score</div>
        </div>
        <div class="metric-card">
            <div class="metric-val" style="color:#ff6b6b">{avg_tfidf}</div>
            <div class="metric-lbl">TF-IDF Avg Score</div>
        </div>
        <div class="metric-card highlight">
            <div class="metric-val green">+{improvement}%</div>
            <div class="metric-lbl">Improvement over TF-IDF</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    st.markdown('<div class="section-header">📊 Search Results Comparison</div>',
                unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="col-label semantic">🧠 Semantic Search</div>',
                    unsafe_allow_html=True)
        st.caption("Finds results by meaning — even if words don't match")
        for i, r in enumerate(sem_results):
            st.markdown(f"""
            <div class="result-card">
                <div class="result-title">{i+1}. {r['title']}</div>
                <div class="result-text">{r['text'][:200]}...</div>
                <div class="result-score">similarity: {r['score']}</div>
            </div>
            """, unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="col-label tfidf">🔤 TF-IDF Keyword Search</div>',
                    unsafe_allow_html=True)
        st.caption("Old method — matches exact words only")
        for i, r in enumerate(tfidf_results):
            st.markdown(f"""
            <div class="result-card">
                <div class="result-title">{i+1}. {r['title']}</div>
                <div class="result-text">{r['text'][:200]}...</div>
                <div class="result-score-bad">similarity: {r['score']}</div>
            </div>
            """, unsafe_allow_html=True)

else:
    st.markdown("""
    <div class="empty-state">
        <div class="arrow">⬆️</div>
        <div class="main-text">Type a question above to see semantic search in action</div>
        <div class="sub-text">
            Try: "symptoms of diabetes" · "how does photosynthesis work" · "what is black hole"
        </div>
    </div>
    """, unsafe_allow_html=True)