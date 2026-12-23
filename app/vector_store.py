"""Persistent ChromaDB vector store with Google Gemini embeddings."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol
import threading

import chromadb
from google import genai
from google.genai import types

from .chunker import TextChunk
from .config import Settings
from .schemas import SiteInfo, SourceChunk

EMBED_BATCH_SIZE = 50


class EmbeddingProvider(Protocol):
    def embed_documents(self, texts: List[str]) -> List[List[float]]: ...
    def embed_query(self, text: str) -> List[float]: ...


class MissingApiKeyError(RuntimeError):
    """Raised when GEMINI_API_KEY is not configured."""


class GeminiEmbeddingProvider:
    """Wrapper around google-genai embed_content API."""

    def __init__(self, api_key: str, model: str, output_dimensionality: int = 768):
        if not api_key:
            raise MissingApiKeyError(
                "GEMINI_API_KEY is not set. Add your key to .env to generate embeddings."
            )
        self.client = genai.Client(api_key=api_key)
        self.model = model
        self.output_dimensionality = output_dimensionality

    def _embed(self, texts: List[str], task_type: str) -> List[List[float]]:
        vectors: List[List[float]] = []
        for i in range(0, len(texts), EMBED_BATCH_SIZE):
            batch = texts[i : i + EMBED_BATCH_SIZE]
            resp = self.client.models.embed_content(
                model=self.model,
                contents=batch,
                config=types.EmbedContentConfig(
                    output_dimensionality=self.output_dimensionality,
                    task_type=task_type,
                ),
            )
            vectors.extend([list(emb.values) for emb in resp.embeddings])
        return vectors

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> List[float]:
        return self._embed([text], "RETRIEVAL_QUERY")[0]


def make_site_id(url: str) -> str:
    """Deterministic short ID for a normalized website URL."""
    return hashlib.sha256(url.encode("utf-8")).hexdigest()[:12]


class WebsiteVectorStore:
    """Manages per-website ChromaDB collections and a JSON site metadata registry."""

    def __init__(
        self,
        settings: Settings,
        embedder: Optional[EmbeddingProvider] = None,
    ):
        self.settings = settings
        self._embedder = embedder
        self._lock = threading.Lock()

        settings.chroma_dir.mkdir(parents=True, exist_ok=True)
        settings.sites_db_path.parent.mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(path=str(settings.chroma_dir))

    @property
    def embedder(self) -> EmbeddingProvider:
        if self._embedder is None:
            if not self.settings.has_api_key:
                raise MissingApiKeyError(
                    "GEMINI_API_KEY is not configured. Copy .env.example to .env and set your Gemini API key."
                )
            self._embedder = GeminiEmbeddingProvider(
                api_key=self.settings.gemini_api_key,
                model=self.settings.gemini_embed_model,
                output_dimensionality=self.settings.embed_dimensions,
            )
        return self._embedder

    @staticmethod
    def _collection_name(site_id: str) -> str:
        return f"site_{site_id}"

    def _load_registry(self) -> Dict[str, dict]:
        path: Path = self.settings.sites_db_path
        if not path.exists():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except json.JSONDecodeError:
            return {}

    def _save_registry(self, registry: Dict[str, dict]) -> None:
        self.settings.sites_db_path.write_text(
            json.dumps(registry, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def list_sites(self) -> List[SiteInfo]:
        with self._lock:
            registry = self._load_registry()
        sites = [SiteInfo(**item) for item in registry.values()]
        sites.sort(key=lambda s: s.indexed_at, reverse=True)
        return sites

    def get_site(self, site_id: str) -> Optional[SiteInfo]:
        with self._lock:
            registry = self._load_registry()
        data = registry.get(site_id)
        return SiteInfo(**data) if data else None

    def upsert_site(
        self,
        *,
        url: str,
        domain: str,
        title: str,
        description: str,
        page_urls: List[str],
        chunks: List[TextChunk],
    ) -> SiteInfo:
        """Embed all chunks for a website and store them in ChromaDB (replacing previous index)."""
        if not chunks:
            raise ValueError("Cannot index a website with zero text chunks.")

        site_id = make_site_id(url)
        texts = [c.text for c in chunks]
        embeddings = self.embedder.embed_documents(texts)

        collection_name = self._collection_name(site_id)
        with self._lock:
            try:
                self.client.delete_collection(name=collection_name)
            except Exception:
                pass

            collection = self.client.create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine", "url": url, "domain": domain},
            )

            ids = [f"{site_id}_{c.chunk_index}" for c in chunks]
            metadatas = [
                {
                    "site_id": site_id,
                    "url": c.url,
                    "page_title": c.page_title,
                    "chunk_index": c.chunk_index,
                    "total_chunks": c.total_chunks,
                }
                for c in chunks
            ]
            collection.add(
                ids=ids,
                documents=texts,
                embeddings=embeddings,
                metadatas=metadatas,
            )

            site = SiteInfo(
                site_id=site_id,
                url=url,
                domain=domain,
                title=title or domain,
                description=description,
                pages_count=len(page_urls),
                chunks_count=len(chunks),
                indexed_at=datetime.now(timezone.utc).isoformat(),
                page_urls=page_urls,
            )

            registry = self._load_registry()
            registry[site_id] = site.model_dump()
            self._save_registry(registry)

        return site

    def delete_site(self, site_id: str) -> bool:
        with self._lock:
            registry = self._load_registry()
            if site_id not in registry:
                return False
            del registry[site_id]
            self._save_registry(registry)

            try:
                self.client.delete_collection(name=self._collection_name(site_id))
            except Exception:
                pass
        return True

    def search(self, site_id: str, query: str, top_k: int = 6) -> List[SourceChunk]:
        """Semantic similarity search over a website's ChromaDB collection."""
        site = self.get_site(site_id)
        if not site:
            raise KeyError(f"Website '{site_id}' was not found.")

        query_vec = self.embedder.embed_query(query)
        collection = self.client.get_collection(name=self._collection_name(site_id))
        n_results = min(max(1, top_k), site.chunks_count)

        results: Dict[str, Any] = collection.query(
            query_embeddings=[query_vec],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        ids = results.get("ids", [[]])[0]
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]

        sources: List[SourceChunk] = []
        for chunk_id, doc, meta, dist in zip(ids, docs, metas, dists):
            # Chroma cosine distance is in [0, 2]; convert to intuitive similarity score
            similarity = max(0.0, min(1.0, 1.0 - float(dist)))
            sources.append(
                SourceChunk(
                    chunk_id=chunk_id,
                    url=str(meta.get("url", site.url)),
                    page_title=str(meta.get("page_title", site.title)),
                    snippet=doc,
                    score=round(similarity, 4),
                    chunk_index=int(meta.get("chunk_index", 0)),
                )
            )
        return sources

    def get_all_chunks(self, site_id: str) -> List[dict]:
        """Return all stored chunks for a website ordered by chunk_index."""
        site = self.get_site(site_id)
        if not site:
            raise KeyError(f"Website '{site_id}' was not found.")

        collection = self.client.get_collection(name=self._collection_name(site_id))
        data = collection.get(include=["documents", "metadatas"])
        items = [
            {
                "id": cid,
                "text": doc,
                "url": str(meta.get("url", site.url)),
                "page_title": str(meta.get("page_title", site.title)),
                "chunk_index": int(meta.get("chunk_index", 0)),
            }
            for cid, doc, meta in zip(
                data.get("ids", []),
                data.get("documents", []),
                data.get("metadatas", []),
            )
        ]
        items.sort(key=lambda item: item["chunk_index"])
        return items
