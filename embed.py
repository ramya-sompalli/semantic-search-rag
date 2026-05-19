from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from utils import save_numpy, save_pickle
import numpy as np

NUM_DOCS = 50000
BATCH_SIZE = 64
MODEL_NAME = "all-MiniLM-L6-v2"

def load_wikipedia_data():
    print("Loading dataset...")
    dataset = load_dataset("wikimedia/wikipedia", "20231101.simple",
                           split="train", trust_remote_code=True)
    dataset = dataset.select(range(NUM_DOCS))
    titles, texts = [], []
    for item in dataset:
        title = item["title"].strip()
        text = item["text"][:500].strip()
        titles.append(title)
        texts.append(f"{title}. {text}")
    print(f"Loaded {len(titles)} articles")
    return titles, texts

def create_embeddings(texts):
    print("Loading model...")
    model = SentenceTransformer(MODEL_NAME)
    print("Creating embeddings...")
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True
    )
    return embeddings

def main():
    titles, texts = load_wikipedia_data()
    embeddings = create_embeddings(texts)
    save_numpy(embeddings, "embeddings.npy")
    save_pickle(titles, "titles.pkl")
    save_pickle(texts, "texts.pkl")
    print("Done!")

if __name__ == "__main__":
    main()