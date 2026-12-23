"""Offline unit and integration tests for the Website RAG chatbot pipeline."""

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.chunker import chunk_pages, chunk_text
from app.config import Settings
from app.scraper import crawl_website, extract_html, normalize_url, validate_public_url


class TestScraperAndChunker(unittest.TestCase):
    def test_normalize_url(self):
        self.assertEqual(normalize_url("example.com/about/#team"), "https://example.com/about")
        self.assertEqual(normalize_url("http://Example.com/"), "http://example.com/")
        with self.assertRaises(ValueError):
            normalize_url("ftp://example.com/file")

    def test_ssrf_blocks_localhost_and_private_ip(self):
        with self.assertRaises(ValueError):
            validate_public_url("http://localhost:8000/secret")
        with self.assertRaises(ValueError):
            validate_public_url("http://127.0.0.1/admin")
        with self.assertRaises(ValueError):
            validate_public_url("http://169.254.169.254/latest/meta-data/")

    def test_extract_html_preserves_structure_and_strips_scripts(self):
        html = """
        <html>
          <head>
            <title>Acme Robotics</title>
            <meta name="description" content="Industrial warehouse robots." />
            <script>alert('noise')</script>
            <style>.hidden { display:none; }</style>
          </head>
          <body>
            <main>
              <h1>Welcome to Acme Robotics</h1>
              <p>We build autonomous warehouse robots for logistics teams worldwide.</p>
              <h2>Pricing</h2>
              <ul>
                <li>Starter Plan: $499/month</li>
                <li>Enterprise Plan: Custom pricing</li>
              </ul>
              <a href="/about">About us</a>
              <a href="https://external.example.org/skip">External</a>
            </main>
          </body>
        </html>
        """
        page = extract_html("https://acme.example", html)
        self.assertEqual(page.title, "Acme Robotics")
        self.assertEqual(page.description, "Industrial warehouse robots.")
        self.assertIn("# Welcome to Acme Robotics", page.content)
        self.assertIn("- Starter Plan: $499/month", page.content)
        self.assertNotIn("alert('noise')", page.content)
        self.assertIn("https://acme.example/about", page.links)

    def test_bfs_crawl_same_domain_only(self):
        pages = {
            "https://acme.example/": (
                "<html><title>Home</title><body><h1>Home</h1>"
                "<p>Acme builds helpful software tools for engineering teams.</p>"
                "<a href='/pricing'>Pricing</a>"
                "<a href='https://other.example/'>Other</a></body></html>"
            ),
            "https://acme.example/pricing": (
                "<html><title>Pricing</title><body><h1>Pricing</h1>"
                "<p>Our Pro plan costs 29 dollars per month per seat.</p></body></html>"
            ),
        }

        def fake_validator(url: str) -> str:
            return normalize_url(url)

        def fake_fetcher(_client, url: str, validator):
            norm = validator(url)
            if norm not in pages:
                raise ValueError(f"Not found: {norm}")
            return norm, pages[norm]

        result = crawl_website(
            "https://acme.example",
            max_pages=5,
            max_depth=2,
            validator=fake_validator,
            fetcher=fake_fetcher,
        )
        self.assertEqual(len(result.pages), 2)
        self.assertEqual([p.url for p in result.pages], [
            "https://acme.example/",
            "https://acme.example/pricing",
        ])

    def test_chunk_text_overlap_and_metadata(self):
        text = "\n\n".join(
            [f"Paragraph {i}. " + ("word " * 60) for i in range(6)]
        )
        chunks = chunk_text(text, chunk_size=500, chunk_overlap=100)
        self.assertGreater(len(chunks), 2)
        for ch in chunks:
            self.assertLessEqual(len(ch), 520)

        tagged = chunk_pages(
            [{"url": "https://acme.example/", "title": "Home", "content": text}],
            chunk_size=500,
            chunk_overlap=100,
        )
        self.assertEqual(tagged[0].chunk_index, 0)
        self.assertEqual(tagged[0].total_chunks, len(tagged))
        self.assertEqual(tagged[0].page_title, "Home")


class TestVectorStoreAndRAG(unittest.TestCase):
    def test_end_to_end_chromadb_and_rag(self):
        try:
            import chromadb  # noqa: F401
        except ImportError:
            self.skipTest("chromadb is not installed yet in this Python environment.")

        from app.rag import RAGEngine
        from app.vector_store import WebsiteVectorStore

        class MockEmbedder:
            """Deterministic 3D bag-of-keywords embedder for testing cosine retrieval."""

            def _vec(self, text: str):
                t = text.lower()
                return [
                    1.0 + t.count("pricing") + t.count("cost") + t.count("plan"),
                    1.0 + t.count("robot") + t.count("warehouse") + t.count("acme"),
                    1.0 + t.count("support") + t.count("email") + t.count("contact"),
                ]

            def embed_documents(self, texts):
                return [self._vec(t) for t in texts]

            def embed_query(self, text):
                return self._vec(text)

        class MockLLM:
            def __init__(self):
                self.calls = []

            def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
                self.calls.append((system_prompt, user_prompt))
                return "Mocked answer grounded in context [Source 1]."

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp_path = Path(tmp)
            cfg = Settings(
                gemini_api_key="test-key",
                gemini_chat_model="gemini-3.5-flash-lite",
                gemini_embed_model="gemini-embedding-001",
                embed_dimensions=3,
                chroma_dir=tmp_path / "chroma",
                sites_db_path=tmp_path / "sites.json",
                chunk_size=500,
                chunk_overlap=50,
                default_top_k=2,
                max_crawl_pages=5,
                request_timeout_seconds=10,
            )
            store = WebsiteVectorStore(cfg, embedder=MockEmbedder())
            llm = MockLLM()
            rag = RAGEngine(cfg, store, llm=llm)

            chunks = chunk_pages(
                [
                    {
                        "url": "https://acme.example/",
                        "title": "Home",
                        "content": "Acme builds robot systems for warehouse automation.",
                    },
                    {
                        "url": "https://acme.example/pricing",
                        "title": "Pricing",
                        "content": "The Starter plan pricing cost is 499 dollars per month.",
                    },
                    {
                        "url": "https://acme.example/contact",
                        "title": "Contact",
                        "content": "Contact support by email at hello@acme.example.",
                    },
                ],
                chunk_size=500,
                chunk_overlap=50,
            )

            site = store.upsert_site(
                url="https://acme.example/",
                domain="acme.example",
                title="Acme",
                description="Robotics",
                page_urls=["https://acme.example/", "https://acme.example/pricing", "https://acme.example/contact"],
                chunks=chunks,
            )
            self.assertEqual(site.chunks_count, 3)

            ans = rag.answer_question(site_id=site.site_id, question="What is the pricing cost of the plan?", top_k=2)
            self.assertEqual(ans.sources[0].url, "https://acme.example/pricing")
            self.assertIn("Mocked answer", ans.answer)

            summary = rag.summarize_site(site_id=site.site_id, style="bullets")
            self.assertEqual(summary.pages_covered, 3)
            self.assertEqual(summary.chunks_covered, 3)
            self.assertFalse(summary.used_map_reduce)

            self.assertTrue(store.delete_site(site.site_id))
            self.assertIsNone(store.get_site(site.site_id))

            # Release ChromaDB's Windows file handles cleanly
            store.client._system.stop()

    def test_fastapi_endpoints_smoke(self):
        try:
            import chromadb  # noqa: F401
        except ImportError:
            self.skipTest("chromadb is not installed yet in this Python environment.")

        from app.main import create_app
        from app.rag import RAGEngine
        from app.schemas import ChatRequest, SummarizeRequest
        from app.vector_store import WebsiteVectorStore

        class MockEmbedder:
            def embed_documents(self, texts):
                return [[1.0, 0.2, 0.1] for _ in texts]

            def embed_query(self, text):
                return [1.0, 0.2, 0.1]

        class MockLLM:
            def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
                return "API smoke summary [Source 1]."

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp_path = Path(tmp)
            cfg = Settings(
                gemini_api_key="test-key",
                gemini_chat_model="gemini-3.5-flash-lite",
                gemini_embed_model="gemini-embedding-001",
                embed_dimensions=3,
                chroma_dir=tmp_path / "chroma",
                sites_db_path=tmp_path / "sites.json",
                chunk_size=500,
                chunk_overlap=50,
                default_top_k=2,
                max_crawl_pages=5,
                request_timeout_seconds=10,
            )
            store = WebsiteVectorStore(cfg, embedder=MockEmbedder())
            rag = RAGEngine(cfg, store, llm=MockLLM())
            app = create_app(settings=cfg, store=store, rag=rag)
            endpoints = {r.path: r.endpoint for r in app.routes if hasattr(r, "endpoint")}

            self.assertIn("/", endpoints)
            self.assertTrue(endpoints["/api/health"]()["api_key_configured"])
            self.assertEqual(endpoints["/api/sites"](), [])

            chunks = chunk_pages(
                [{"url": "https://demo.example/", "title": "Demo", "content": "Demo RAG website content for testing."}],
                chunk_size=500,
                chunk_overlap=50,
            )
            site = store.upsert_site(
                url="https://demo.example/",
                domain="demo.example",
                title="Demo",
                description="Test",
                page_urls=["https://demo.example/"],
                chunks=chunks,
            )

            self.assertEqual(len(endpoints["/api/sites"]()), 1)

            chat_res = endpoints["/api/chat"](ChatRequest(site_id=site.site_id, question="What is this?"))
            self.assertEqual(len(chat_res.sources), 1)
            self.assertIn("API smoke summary", chat_res.answer)

            sum_res = endpoints["/api/summarize"](SummarizeRequest(site_id=site.site_id, style="executive"))
            self.assertEqual(sum_res.pages_covered, 1)

            del_res = endpoints["/api/sites/{site_id}"](site.site_id)
            self.assertTrue(del_res["deleted"])
            self.assertEqual(endpoints["/api/sites"](), [])

            store.client._system.stop()


if __name__ == "__main__":
    unittest.main()
