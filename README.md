# 🔍 Semantic Search with RAG Pipeline

An end-to-end semantic search engine that understands the **meaning** of your query — not just keywords — and generates natural language answers using a RAG pipeline.

🚀 **Live Demo:** [Click here to try it](https://semantic-search-rag-jv9igqhu5q9rhw3qzbtt3u.streamlit.app)

---

## 📌 What it does

Traditional keyword search fails when words don't match exactly. This project fixes that using vector embeddings that capture **meaning**, not just words.

**Example:**
| Query | TF-IDF Result | Semantic Result |
|---|---|---|
| "why do humans need sleep" | Need for Speed (video game) ❌ | Sleep, Circadian rhythm ✅ |

---

## 📊 Results

| Method | Avg Score | 
|---|---|
| Semantic Search (ours) | 0.3862 |
| TF-IDF Keyword Search | 0.2995 |
| **Improvement** | **+28.9%** |

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| Vector Search | FAISS (Facebook AI) |
| LLM | Llama 3.3 70B via Groq API |
| Dataset | Simple English Wikipedia (50K articles) |
| Frontend | Streamlit |
| Baseline | TF-IDF (scikit-learn) |

---

## 🚀 How to run locally

```bash
# 1. Clone the repo
git clone https://github.com/ramya-sompalli/semantic-search-rag.git
cd semantic-search-rag

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add Groq API key — get free key at console.groq.com
echo GROQ_API_KEY=your_key_here > .env

# 4. Generate embeddings (runs once, takes ~15 mins)
python embed.py

# 5. Run the app
streamlit run app.py
```

---

## 📁 Project Structure

```
semantic-search-rag/
├── app.py              ← Streamlit UI + RAG pipeline
├── embed.py            ← Generate embeddings from Wikipedia
├── search.py           ← FAISS + TF-IDF search functions
├── utils.py            ← Helper functions
├── download_data.py    ← Auto setup for cloud deployment
└── requirements.txt    ← Dependencies
```

---

## 💡 Real World Applications

- **Customer Support** — Find relevant help articles instantly
- **Healthcare** — Match patient symptoms to medical articles
- **E-commerce** — Search products by intent, not exact words
- **Enterprise** — Search internal documents intelligently

---

## 🎯 Key Learnings

- How vector embeddings represent meaning mathematically
- How FAISS enables millisecond search across millions of vectors
- How RAG pipelines combine retrieval with LLM generation
- Why semantic search beats keyword search by 28.9%

---

Built by **Ramya Sompalli** | [GitHub](https://github.com/ramya-sompalli)
