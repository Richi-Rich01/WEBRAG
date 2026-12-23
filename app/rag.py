"""RAG engine: grounded Q&A with citations and full-website summarization."""

from typing import List, Optional, Protocol

from google import genai
from google.genai import types

from .config import Settings
from .schemas import ChatMessage, ChatResponse, SiteInfo, SourceChunk, SummarizeResponse
from .vector_store import MissingApiKeyError, WebsiteVectorStore

MAX_SINGLE_PASS_CHARS = 60_000
MAP_BATCH_CHARS = 28_000

STYLE_INSTRUCTIONS = {
    "comprehensive": (
        "Write a well-structured, comprehensive summary with clear Markdown headings:\n"
        "1. **Overview** (what the website is and its main purpose)\n"
        "2. **Key Sections & Topics** (major offerings, articles, features, or info covered)\n"
        "3. **Important Facts, Figures & Details** (pricing, dates, names, specs, policies — only if present)\n"
        "4. **Target Audience & Value**\n"
        "5. **Key Takeaways**"
    ),
    "executive": (
        "Write a crisp executive summary in 2-3 short paragraphs covering what the website is, "
        "its core value proposition or content, and the most important takeaways."
    ),
    "bullets": (
        "Write a concise bulleted summary capturing the website's purpose, main sections/features, "
        "and standout facts or details. Aim for 8-12 sharp bullets."
    ),
}


class LLMProvider(Protocol):
    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str: ...


class GeminiLLMProvider:
    """Wrapper around google-genai generate_content API."""

    def __init__(self, api_key: str, model: str):
        if not api_key:
            raise MissingApiKeyError(
                "GEMINI_API_KEY is not set. Add your key to .env to generate answers."
            )
        self.client = genai.Client(api_key=api_key)
        self.model = model

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
        resp = self.client.models.generate_content(
            model=self.model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=temperature,
            ),
        )
        return (resp.text or "").strip()


class RAGEngine:
    """Combines ChromaDB vector retrieval with Gemini synthesis."""

    def __init__(
        self,
        settings: Settings,
        store: WebsiteVectorStore,
        llm: Optional[LLMProvider] = None,
    ):
        self.settings = settings
        self.store = store
        self._llm = llm

    @property
    def llm(self) -> LLMProvider:
        if self._llm is None:
            if not self.settings.has_api_key:
                raise MissingApiKeyError(
                    "GEMINI_API_KEY is not configured. Copy .env.example to .env and set your Gemini API key."
                )
            self._llm = GeminiLLMProvider(
                api_key=self.settings.gemini_api_key,
                model=self.settings.gemini_chat_model,
            )
        return self._llm

    def answer_question(
        self,
        *,
        site_id: str,
        question: str,
        top_k: int = 6,
        history: Optional[List[ChatMessage]] = None,
    ) -> ChatResponse:
        site = self.store.get_site(site_id)
        if not site:
            raise KeyError(f"Website '{site_id}' was not found.")

        sources: List[SourceChunk] = self.store.search(site_id, question, top_k=top_k)

        context_blocks = [
            f"[Source {idx}] Title: {src.page_title} | URL: {src.url} | Relevance: {src.score}\n{src.snippet}"
            for idx, src in enumerate(sources, start=1)
        ]
        context_text = "\n\n---\n\n".join(context_blocks)

        history_text = ""
        if history:
            recent = history[-6:]
            lines = [f"{m.role.capitalize()}: {m.content}" for m in recent]
            history_text = "Recent conversation:\n" + "\n".join(lines) + "\n\n"

        system_prompt = (
            "You are a precise website research assistant powered by Retrieval-Augmented Generation (RAG). "
            "Answer the user's question ONLY using the provided website excerpts below. "
            "Rules:\n"
            "- Be accurate, clear, and well-formatted in Markdown.\n"
            "- Cite sources inline like [Source 1] or [Source 2] when stating facts.\n"
            "- If the provided excerpts do not contain the answer, clearly say you could not find that information on the indexed website. Do not fabricate facts.\n"
            "- If the user asks for a full website summary, still summarize strictly from the provided excerpts."
        )

        user_prompt = (
            f"Website: {site.title} ({site.url})\n\n"
            f"Retrieved Context:\n{context_text}\n\n"
            f"{history_text}"
            f"User Question: {question}"
        )

        answer = self.llm.generate(system_prompt, user_prompt, temperature=0.2)
        return ChatResponse(answer=answer, sources=sources, site_id=site_id)

    def summarize_site(self, *, site_id: str, style: str = "comprehensive") -> SummarizeResponse:
        site: Optional[SiteInfo] = self.store.get_site(site_id)
        if not site:
            raise KeyError(f"Website '{site_id}' was not found.")

        chunks = self.store.get_all_chunks(site_id)
        if not chunks:
            raise ValueError("No indexed content found for this website.")

        style_guide = STYLE_INSTRUCTIONS.get(style, STYLE_INSTRUCTIONS["comprehensive"])
        formatted_chunks = [
            f"[{c['page_title']} — {c['url']}]\n{c['text']}" for c in chunks
        ]
        full_text = "\n\n---\n\n".join(formatted_chunks)

        system_prompt = (
            "You are an expert website analyst. Summarize the provided website content accurately "
            "and strictly based on the text given. Never invent details that are not present."
        )

        used_map_reduce = False
        if len(full_text) <= MAX_SINGLE_PASS_CHARS:
            user_prompt = (
                f"Website: {site.title} ({site.url})\n"
                f"Pages indexed: {site.pages_count}\n\n"
                f"{style_guide}\n\n"
                f"Website Content:\n{full_text}"
            )
            summary = self.llm.generate(system_prompt, user_prompt, temperature=0.2)
        else:
            used_map_reduce = True
            batches: List[str] = []
            buf: List[str] = []
            buf_len = 0
            for block in formatted_chunks:
                if buf and buf_len + len(block) > MAP_BATCH_CHARS:
                    batches.append("\n\n---\n\n".join(buf))
                    buf = [block]
                    buf_len = len(block)
                else:
                    buf.append(block)
                    buf_len += len(block)
            if buf:
                batches.append("\n\n---\n\n".join(buf))

            partials: List[str] = []
            for idx, batch in enumerate(batches, start=1):
                part_prompt = (
                    f"Extract all key facts, topics, entities, offerings, and important details "
                    f"from part {idx}/{len(batches)} of the website {site.title} ({site.url}). "
                    f"Preserve specific numbers, names, and section details.\n\n{batch}"
                )
                partials.append(self.llm.generate(system_prompt, part_prompt, temperature=0.1))

            reduce_prompt = (
                f"Combine the following section notes from the website {site.title} ({site.url}) "
                f"({site.pages_count} pages indexed) into a single cohesive final summary.\n\n"
                f"{style_guide}\n\n"
                f"Section Notes:\n" + "\n\n===\n\n".join(partials)
            )
            summary = self.llm.generate(system_prompt, reduce_prompt, temperature=0.2)

        return SummarizeResponse(
            summary=summary,
            style=style,
            site_id=site_id,
            pages_covered=site.pages_count,
            chunks_covered=len(chunks),
            used_map_reduce=used_map_reduce,
        )
