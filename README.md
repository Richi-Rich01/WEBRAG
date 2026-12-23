# WebRAG — Website Extracting RAG & Vector DB Chatbot

Extract any website, convert its content into vector embeddings stored in **ChromaDB**, and either **summarize the entire site** or **ask specific grounded questions** with source citations powered by **Google Gemini**.

## Architecture

```
URL Input
  │
  ▼
app/scraper.py       → SSRF-safe fetch + HTML cleaning + same-domain BFS crawl
  │
  ▼
app/chunker.py       → Paragraph/sentence-aware overlapping text chunks
  │
  ▼
app/vector_store.py  → Gemini embeddings (gemini-embedding-001) → ChromaDB (cosine)
  │
  ├── Summarize Site → app/rag.py (full-context or map-reduce over all chunks)
  └── Ask Question   → Semantic top-k retrieval → Gemini grounded Q&A + citations
```

## Quick Start

### 1. Create a virtual environment & install dependencies

```powershell
cd website-extracting-model
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure your Gemini API key

```powershell
Copy-Item .env.example .env
```

Edit `.env` and set your key (get one at https://aistudio.google.com/apikey):

```env
GEMINI_API_KEY=your_actual_gemini_api_key
```

### 3. Run the server

```powershell
uvicorn app.main:app --reload --port 8000
```

Open [http://localhost:8000](http://localhost:8000) in your browser.

## Features

- **Single-page or multi-page crawling**: Set `Max pages` (`1`–`25`) and `Link depth` (`0`–`4`) to index only one page or crawl the whole site on the same domain.
- **SSRF protection**: Blocks `localhost`, loopback, link-local, and private IP targets across redirects.
- **Persistent Vector DB**: Stores per-website collections in `./data/chroma` using ChromaDB with cosine similarity.
- **Whole-site summarization**: Choose **Comprehensive**, **Executive**, or **Bullet Points**. Automatically uses **map-reduce** when a website exceeds the single-pass context window.
- **Grounded RAG Q&A**: Retrieves the top-`k` relevant chunks with similarity scores and displays expandable **Sources** with direct URLs and snippets.
- **Multi-site management**: Index multiple websites, switch between them, or delete them from ChromaDB.

## API Endpoints

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service status, active models, and API key check |
| `GET` | `/api/sites` | List all indexed websites |
| `POST` | `/api/ingest` | Crawl, chunk, embed, and store a website in ChromaDB |
| `DELETE` | `/api/sites/{site_id}` | Remove a website and its ChromaDB collection |
| `POST` | `/api/summarize` | Generate a whole-site summary (`comprehensive`, `executive`, `bullets`) |
| `POST` | `/api/chat` | Ask a specific RAG question with citations |

## Running Tests

```powershell
python -m unittest discover -s tests -v
```
