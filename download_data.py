from datasets import load_dataset
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle
import os
from sklearn.feature_extraction.text import TfidfVectorizer

DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

def setup():
    if os.path.exists("data/index.faiss"):
        return
    print("Setting up data for first time...")
    dataset = load_dataset("wikimedia/wikipedia", "20231101.simple",
                           split="train", trust_remote_code=True)
    dataset = dataset.select(range(5000))
    titles, texts = [], []
    for item in dataset:
        titles.append(item["title"].strip())
        texts.append(f"{item['title']}. {item['text'][:500].strip()}")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(texts, batch_size=64,
                              show_progress_bar=True,
                              convert_to_numpy=True)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    faiss.normalize_L2(embeddings)
    index.add(embeddings)
    vectorizer = TfidfVectorizer(max_features=50000, stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(texts)
    np.save("data/embeddings.npy", embeddings)
    faiss.write_index(index, "data/index.faiss")
    with open("data/titles.pkl", "wb") as f: pickle.dump(titles, f)
    with open("data/texts.pkl", "wb") as f: pickle.dump(texts, f)
    with open("data/tfidf_vectorizer.pkl", "wb") as f: pickle.dump(vectorizer, f)
    with open("data/tfidf_matrix.pkl", "wb") as f: pickle.dump(tfidf_matrix, f)
    print("Setup complete!")

if __name__ == "__main__":
    setup()