"""Sentence- and paragraph-aware text chunking with overlap."""

from dataclasses import dataclass
import re
from typing import List


@dataclass
class TextChunk:
    text: str
    url: str
    page_title: str
    chunk_index: int
    total_chunks: int


def _split_long_segment(segment: str, chunk_size: int) -> List[str]:
    """Fallback splitter for a single paragraph longer than chunk_size."""
    sentences = re.split(r"(?<=[.!?])\s+", segment.strip())
    parts: List[str] = []
    current = ""

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(sentence) > chunk_size:
            if current:
                parts.append(current)
                current = ""
            # Hard-wrap oversized single sentence at word boundaries
            words = sentence.split()
            buf = ""
            for word in words:
                candidate = f"{buf} {word}".strip() if buf else word
                if len(candidate) <= chunk_size:
                    buf = candidate
                else:
                    if buf:
                        parts.append(buf)
                    buf = word
            if buf:
                parts.append(buf)
        elif not current:
            current = sentence
        elif len(current) + 1 + len(sentence) <= chunk_size:
            current = f"{current} {sentence}"
        else:
            parts.append(current)
            current = sentence

    if current:
        parts.append(current)
    return parts


def chunk_text(
    text: str,
    *,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> List[str]:
    """Split text into overlapping chunks preserving paragraphs and sentences."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    raw_paragraphs = [p.strip() for p in re.split(r"\n{2,}", cleaned) if p.strip()]
    units: List[str] = []
    for para in raw_paragraphs:
        if len(para) <= chunk_size:
            units.append(para)
        else:
            units.extend(_split_long_segment(para, chunk_size))

    chunks: List[str] = []
    current = ""

    for unit in units:
        if not current:
            current = unit
            continue
        if len(current) + 2 + len(unit) <= chunk_size:
            current = f"{current}\n\n{unit}"
        else:
            chunks.append(current)
            if chunk_overlap > 0:
                tail = current[-chunk_overlap:]
                # Snap overlap forward to a word boundary when possible
                space_idx = tail.find(" ")
                if 0 < space_idx < len(tail) - 1:
                    tail = tail[space_idx + 1 :]
                candidate = f"{tail}\n\n{unit}" if tail else unit
                current = candidate if len(candidate) <= chunk_size else unit
            else:
                current = unit

    if current:
        chunks.append(current)
    return chunks


def chunk_pages(
    pages: List[dict],
    *,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> List[TextChunk]:
    """Chunk a list of scraped page dicts into metadata-tagged TextChunk objects."""
    raw_items: List[tuple[str, str, str]] = []
    for page in pages:
        url = page["url"]
        title = page.get("title") or url
        content = page.get("content") or ""
        for piece in chunk_text(content, chunk_size=chunk_size, chunk_overlap=chunk_overlap):
            raw_items.append((url, title, piece))

    total = len(raw_items)
    return [
        TextChunk(
            text=piece,
            url=url,
            page_title=title,
            chunk_index=idx,
            total_chunks=total,
        )
        for idx, (url, title, piece) in enumerate(raw_items)
    ]
