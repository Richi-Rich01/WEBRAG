"""Pydantic request and response schemas for the API."""

from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class IngestRequest(BaseModel):
    url: str = Field(..., min_length=4, description="Target website URL (http or https)")
    max_pages: int = Field(default=5, ge=1, le=25, description="Maximum number of same-domain pages to crawl")
    max_depth: int = Field(default=2, ge=0, le=4, description="Maximum BFS link depth from the seed URL")


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=8000)


class ChatRequest(BaseModel):
    site_id: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1, max_length=4000)
    top_k: int = Field(default=6, ge=1, le=20)
    history: List[ChatMessage] = Field(default_factory=list)


class SummarizeRequest(BaseModel):
    site_id: str = Field(..., min_length=1)
    style: Literal["comprehensive", "executive", "bullets"] = Field(default="comprehensive")


class SourceChunk(BaseModel):
    chunk_id: str
    url: str
    page_title: str
    snippet: str
    score: float
    chunk_index: int


class SiteInfo(BaseModel):
    site_id: str
    url: str
    domain: str
    title: str
    description: str
    pages_count: int
    chunks_count: int
    indexed_at: str
    page_urls: List[str] = Field(default_factory=list)


class IngestResponse(BaseModel):
    site: SiteInfo
    warnings: List[str] = Field(default_factory=list)


class ChatResponse(BaseModel):
    answer: str
    sources: List[SourceChunk]
    site_id: str


class SummarizeResponse(BaseModel):
    summary: str
    style: str
    site_id: str
    pages_covered: int
    chunks_covered: int
    used_map_reduce: bool
