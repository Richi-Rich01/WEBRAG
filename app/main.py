"""FastAPI server for the Website RAG & Vector DB Chatbot."""

from pathlib import Path
from typing import List

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .chunker import chunk_pages
from .config import BASE_DIR, Settings, load_settings
from .rag import RAGEngine
from .schemas import (
    ChatRequest,
    ChatResponse,
    IngestRequest,
    IngestResponse,
    SiteInfo,
    SummarizeRequest,
    SummarizeResponse,
)
from .scraper import crawl_website
from .vector_store import MissingApiKeyError, WebsiteVectorStore

STATIC_DIR: Path = BASE_DIR / "static"


def create_app(
    settings: Settings | None = None,
    store: WebsiteVectorStore | None = None,
    rag: RAGEngine | None = None,
) -> FastAPI:
    cfg = settings or load_settings()
    vector_store = store or WebsiteVectorStore(cfg)
    engine = rag or RAGEngine(cfg, vector_store)

    app = FastAPI(
        title="WebRAG — Website Extracting RAG Chatbot",
        description="Extract any website, index it in ChromaDB with Gemini embeddings, summarize it, and ask grounded questions.",
        version="1.0.0",
    )

    @app.get("/api/health")
    def health():
        return {
            "status": "ok",
            "api_key_configured": cfg.has_api_key,
            "chat_model": cfg.gemini_chat_model,
            "embed_model": cfg.gemini_embed_model,
            "vector_db": "chromadb",
            "sites_indexed": len(vector_store.list_sites()),
        }

    @app.get("/api/sites", response_model=List[SiteInfo])
    def list_sites():
        return vector_store.list_sites()

    @app.post("/api/ingest", response_model=IngestResponse)
    def ingest_website(req: IngestRequest):
        if not cfg.has_api_key and store is None:
            raise HTTPException(
                status_code=503,
                detail="GEMINI_API_KEY is not configured. Copy .env.example to .env, add your key, and restart the server.",
            )

        max_pages = min(req.max_pages, cfg.max_crawl_pages)
        try:
            crawl = crawl_website(
                req.url,
                max_pages=max_pages,
                max_depth=req.max_depth,
                timeout=cfg.request_timeout_seconds,
            )
            page_dicts = [
                {"url": p.url, "title": p.title, "content": p.content}
                for p in crawl.pages
            ]
            chunks = chunk_pages(
                page_dicts,
                chunk_size=cfg.chunk_size,
                chunk_overlap=cfg.chunk_overlap,
            )
            first_page = crawl.pages[0]
            site = vector_store.upsert_site(
                url=crawl.seed_url,
                domain=crawl.domain,
                title=first_page.title,
                description=first_page.description,
                page_urls=[p.url for p in crawl.pages],
                chunks=chunks,
            )
            return IngestResponse(site=site, warnings=crawl.warnings)
        except MissingApiKeyError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Indexing failed: {exc}") from exc

    @app.delete("/api/sites/{site_id}")
    def delete_site(site_id: str):
        deleted = vector_store.delete_site(site_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Website '{site_id}' not found.")
        return {"deleted": True, "site_id": site_id}

    @app.post("/api/chat", response_model=ChatResponse)
    def chat(req: ChatRequest):
        try:
            return engine.answer_question(
                site_id=req.site_id,
                question=req.question,
                top_k=req.top_k,
                history=req.history,
            )
        except MissingApiKeyError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Chat failed: {exc}") from exc

    @app.post("/api/summarize", response_model=SummarizeResponse)
    def summarize(req: SummarizeRequest):
        try:
            return engine.summarize_site(site_id=req.site_id, style=req.style)
        except MissingApiKeyError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Summarization failed: {exc}") from exc

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

        @app.get("/")
        def serve_index():
            return FileResponse(str(STATIC_DIR / "index.html"))

    return app


app = create_app()
