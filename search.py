# search.py
# Builds FAISS index from saved embeddings
# Provides two search functions:
#   1. semantic_search()  — uses embeddings + FAISS
#   2. tfidf_search()     — uses keyword matching (old method)

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from utils import load_numpy, load_pickle, save_pickle
import os
import pickle

MODEL_NAME = "all-MiniLM-L6-v2"

# ── Build or Load FAISS index ──────────────────────

def build_faiss_index():
    """Build FAISS index from saved embeddings — run once"""
    print("Loading embeddings from disk...")
    embeddings = load_numpy("embeddings.npy")

    # embeddings shape: (50000, 384)
    dimension = embeddings.shape[1]   # 384

    print("Building FAISS index...")
    # IndexFlatIP = finds nearest vectors using dot product
    index = faiss.IndexFlatIP(dimension)

    # Normalize vectors before adding (required for cosine similarity)
    faiss.normalize_L2(embeddings)
    index.add(embeddings)

    # Save index to disk
    faiss.write_index(index, "data/index.faiss")
    print(f"FAISS index built with {index.ntotal} vectors")
    return index


def load_faiss_index():
    """Load pre-built FAISS index from disk"""
    return faiss.read_index("data/index.faiss")


def get_index():
    """Get FAISS index — build if not exists, load if exists"""
    if os.path.exists("data/index.faiss"):
        print("Loading existing FAISS index...")
        return load_faiss_index()
    else:
        print("Building new FAISS index...")
        return build_faiss_index()


# ── Build or Load TF-IDF ──────────────────────────

def build_tfidf():
    """Build TF-IDF vectorizer on all texts"""
    print("Building TF-IDF index...")
    texts = load_pickle("texts.pkl")
    vectorizer = TfidfVectorizer(max_features=50000, stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(texts)
    save_pickle(vectorizer, "tfidf_vectorizer.pkl")
    save_pickle(tfidf_matrix, "tfidf_matrix.pkl")
    print("TF-IDF index built")
    return vectorizer, tfidf_matrix


def get_tfidf():
    """Get TF-IDF — build if not exists"""
    if os.path.exists("data/tfidf_vectorizer.pkl"):
        vectorizer = load_pickle("tfidf_vectorizer.pkl")
        tfidf_matrix = load_pickle("tfidf_matrix.pkl")
        return vectorizer, tfidf_matrix
    else:
        return build_tfidf()


# ── Search Functions ──────────────────────────────

def semantic_search(query, index, model, titles, texts, k=5):
    """
    Search using meaning (embeddings + FAISS)
    Returns top-k results with similarity scores
    """
    # Convert query to embedding
    query_vector = model.encode([query], convert_to_numpy=True)
    faiss.normalize_L2(query_vector)

    # Search FAISS for k nearest neighbours
    scores, indices = index.search(query_vector, k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        results.append({
            "title": titles[idx],
            "text": texts[idx][:300],
            "score": round(float(score), 4)
        })
    return results


def tfidf_search(query, vectorizer, tfidf_matrix, titles, texts, k=5):
    """
    Search using keyword matching (TF-IDF)
    Returns top-k results with similarity scores
    """
    query_vector = vectorizer.transform([query])
    scores = cosine_similarity(query_vector, tfidf_matrix).flatten()
    top_indices = scores.argsort()[-k:][::-1]

    results = []
    for idx in top_indices:
        results.append({
            "title": titles[idx],
            "text": texts[idx][:300],
            "score": round(float(scores[idx]), 4)
        })
    return results


# ── Test in terminal ──────────────────────────────

if __name__ == "__main__":
    # Load everything
    titles = load_pickle("titles.pkl")
    texts = load_pickle("texts.pkl")
    model = SentenceTransformer(MODEL_NAME)
    index = get_index()
    vectorizer, tfidf_matrix = get_tfidf()

    # Test query
    query = "symptoms of diabetes"
    print(f"\nQuery: {query}")

    print("\n--- SEMANTIC SEARCH RESULTS ---")
    sem_results = semantic_search(query, index, model, titles, texts)
    for i, r in enumerate(sem_results):
        print(f"{i+1}. [{r['score']}] {r['title']}")

    print("\n--- TF-IDF SEARCH RESULTS ---")
    tfidf_results = tfidf_search(query, vectorizer, tfidf_matrix, titles, texts)
    for i, r in enumerate(tfidf_results):
        print(f"{i+1}. [{r['score']}] {r['title']}")