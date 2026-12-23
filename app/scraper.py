"""Safe website fetcher, HTML-to-text extractor, and same-domain BFS crawler."""

from collections import deque
from dataclasses import dataclass, field
import ipaddress
import re
import socket
from typing import Callable, List, Optional, Set, Tuple
from urllib.parse import urldefrag, urljoin, urlparse, urlunparse

from bs4 import BeautifulSoup, Tag
import httpx

USER_AGENT = (
    "Mozilla/5.0 (compatible; WebRAGBot/1.0; +https://localhost/webrag)"
)
MAX_RESPONSE_BYTES = 2 * 1024 * 1024  # 2 MB per page
MAX_REDIRECTS = 5
SKIP_EXTENSIONS = (
    ".pdf", ".zip", ".tar", ".gz", ".rar", ".7z",
    ".jpg", ".jpeg", ".png", ".gif", ".webp", ".svg", ".ico",
    ".mp3", ".mp4", ".avi", ".mov", ".woff", ".woff2", ".ttf",
    ".css", ".js", ".json", ".xml", ".rss", ".atom", ".exe", ".dmg",
)
STRIP_TAGS = (
    "script", "style", "noscript", "svg", "iframe", "canvas",
    "template", "form", "button", "input", "select", "textarea",
)


@dataclass
class ScrapedPage:
    url: str
    title: str
    description: str
    content: str
    links: List[str] = field(default_factory=list)


@dataclass
class CrawlResult:
    seed_url: str
    domain: str
    pages: List[ScrapedPage]
    warnings: List[str] = field(default_factory=list)


def normalize_url(raw_url: str) -> str:
    """Ensure URL has http/https scheme, strip fragment, normalize trailing slash."""
    candidate = raw_url.strip()
    if not candidate:
        raise ValueError("URL cannot be empty.")
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", candidate):
        candidate = f"https://{candidate}"

    cleaned, _ = urldefrag(candidate)
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https"):
        raise ValueError("Only http and https URLs are supported.")
    if not parsed.netloc:
        raise ValueError("Invalid URL: missing hostname.")

    path = parsed.path or "/"
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")
    return urlunparse((parsed.scheme.lower(), parsed.netloc.lower(), path, "", parsed.query, ""))


def _is_public_ip(ip_str: str) -> bool:
    ip = ipaddress.ip_address(ip_str)
    return not (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def validate_public_url(url: str) -> str:
    """Normalize URL and reject private/internal/loopback targets (SSRF guard)."""
    normalized = normalize_url(url)
    parsed = urlparse(normalized)
    hostname = parsed.hostname
    if not hostname:
        raise ValueError("Invalid URL: missing hostname.")

    if hostname.lower() in ("localhost", "localhost.localdomain"):
        raise ValueError("Access to localhost URLs is blocked.")

    try:
        addr_info = socket.getaddrinfo(hostname, parsed.port or (443 if parsed.scheme == "https" else 80))
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve hostname '{hostname}'.") from exc

    if not addr_info:
        raise ValueError(f"Hostname '{hostname}' did not resolve to any IP address.")

    for entry in addr_info:
        ip_str = entry[4][0]
        if not _is_public_ip(ip_str):
            raise ValueError(f"Refusing to access non-public IP address ({ip_str}) for host '{hostname}'.")

    return normalized


def _should_skip_link(url: str) -> bool:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return True
    path_lower = parsed.path.lower()
    return any(path_lower.endswith(ext) for ext in SKIP_EXTENSIONS)


def _same_domain(url: str, root_domain: str) -> bool:
    host = (urlparse(url).hostname or "").lower().removeprefix("www.")
    root = root_domain.lower().removeprefix("www.")
    return host == root


def _collapse_whitespace(text: str) -> str:
    return re.sub(r"[ \t\r\f\v]+", " ", text).strip()


def extract_html(url: str, html: str) -> ScrapedPage:
    """Extract clean structured text, metadata, and outgoing links from HTML."""
    soup = BeautifulSoup(html, "html.parser")

    # Collect links before stripping layout elements (nav often holds site structure)
    links: List[str] = []
    seen_links: Set[str] = set()
    for a_tag in soup.find_all("a", href=True):
        href = a_tag["href"].strip()
        if not href or href.startswith(("#", "mailto:", "tel:", "javascript:")):
            continue
        joined = urljoin(url, href)
        try:
            norm = normalize_url(joined)
        except ValueError:
            continue
        if norm not in seen_links and not _should_skip_link(norm):
            seen_links.add(norm)
            links.append(norm)

    title = ""
    if soup.title and soup.title.string:
        title = _collapse_whitespace(soup.title.string)

    description = ""
    meta_desc = soup.find("meta", attrs={"name": re.compile(r"^description$", re.I)})
    if not meta_desc:
        meta_desc = soup.find("meta", attrs={"property": "og:description"})
    if meta_desc and meta_desc.get("content"):
        description = _collapse_whitespace(meta_desc["content"])

    for tag in soup.find_all(STRIP_TAGS):
        tag.decompose()

    # Prefer semantic main content if substantial; fall back to full body
    body = soup.body or soup
    main_candidate = body.find("main") or body.find("article")
    target = body
    if main_candidate:
        candidate_len = len(_collapse_whitespace(main_candidate.get_text(" ", strip=True)))
        body_len = len(_collapse_whitespace(body.get_text(" ", strip=True)))
        if candidate_len >= 200 and (body_len == 0 or candidate_len >= body_len * 0.35):
            target = main_candidate

    blocks: List[str] = []
    for elem in target.descendants:
        if not isinstance(elem, Tag):
            continue
        name = elem.name.lower()
        if name in ("h1", "h2", "h3", "h4", "h5", "h6"):
            text = _collapse_whitespace(elem.get_text(" ", strip=True))
            if text:
                level = int(name[1])
                blocks.append(f"{'#' * level} {text}")
        elif name == "p":
            text = _collapse_whitespace(elem.get_text(" ", strip=True))
            if text:
                blocks.append(text)
        elif name == "li":
            # Skip nested list items handled by their parent only when trivial
            if elem.find_parent("li") is None:
                text = _collapse_whitespace(elem.get_text(" ", strip=True))
                if text:
                    blocks.append(f"- {text}")
        elif name == "tr":
            cells = [_collapse_whitespace(c.get_text(" ", strip=True)) for c in elem.find_all(["th", "td"])]
            cells = [c for c in cells if c]
            if cells:
                blocks.append(" | ".join(cells))
        elif name == "blockquote":
            text = _collapse_whitespace(elem.get_text(" ", strip=True))
            if text:
                blocks.append(f"> {text}")

    # Deduplicate consecutive identical lines created by nested markup
    deduped: List[str] = []
    prev = None
    for block in blocks:
        if block != prev:
            deduped.append(block)
            prev = block

    content = "\n\n".join(deduped).strip()
    if len(content) < 100:
        fallback = _collapse_whitespace(body.get_text("\n", strip=True))
        if len(fallback) > len(content):
            lines = [line.strip() for line in fallback.splitlines() if line.strip()]
            content = "\n\n".join(lines)

    if not title:
        h1 = soup.find("h1")
        if h1:
            title = _collapse_whitespace(h1.get_text(" ", strip=True))
    if not title:
        title = urlparse(url).netloc

    return ScrapedPage(
        url=url,
        title=title,
        description=description,
        content=content,
        links=links,
    )


def _fetch_html(
    client: httpx.Client,
    url: str,
    validator: Callable[[str], str],
) -> Tuple[str, str]:
    """Fetch a URL following redirects safely with SSRF checks on each hop."""
    current = validator(url)
    for _ in range(MAX_REDIRECTS + 1):
        with client.stream("GET", current, follow_redirects=False) as resp:
            if resp.status_code in (301, 302, 303, 307, 308):
                location = resp.headers.get("location")
                if not location:
                    raise ValueError(f"Redirect without Location header from {current}")
                next_url = urljoin(current, location)
                current = validator(next_url)
                continue

            resp.raise_for_status()
            content_type = resp.headers.get("content-type", "").lower()
            if "html" not in content_type and "text/plain" not in content_type:
                raise ValueError(f"Unsupported content type '{content_type}' at {current}")

            chunks: List[bytes] = []
            total = 0
            for chunk in resp.iter_bytes():
                total += len(chunk)
                if total > MAX_RESPONSE_BYTES:
                    break
                chunks.append(chunk)
            encoding = resp.encoding or "utf-8"
            html = b"".join(chunks).decode(encoding, errors="replace")
            return current, html

    raise ValueError(f"Too many redirects while fetching {url}")


def crawl_website(
    seed_url: str,
    *,
    max_pages: int = 5,
    max_depth: int = 2,
    timeout: int = 15,
    validator: Callable[[str], str] = validate_public_url,
    fetcher: Optional[Callable[[httpx.Client, str, Callable[[str], str]], Tuple[str, str]]] = None,
) -> CrawlResult:
    """Crawl a website starting at seed_url using same-domain BFS."""
    normalized_seed = validator(seed_url)
    root_domain = (urlparse(normalized_seed).hostname or "").lower()
    fetch_fn = fetcher or _fetch_html

    queue: deque[Tuple[str, int]] = deque([(normalized_seed, 0)])
    visited: Set[str] = set()
    pages: List[ScrapedPage] = []
    warnings: List[str] = []

    headers = {"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml"}
    with httpx.Client(timeout=timeout, headers=headers) as client:
        while queue and len(pages) < max_pages:
            url, depth = queue.popleft()
            if url in visited:
                continue
            visited.add(url)

            try:
                final_url, html = fetch_fn(client, url, validator)
                visited.add(final_url)
                page = extract_html(final_url, html)
            except Exception as exc:
                msg = f"Skipped {url}: {exc}"
                warnings.append(msg)
                if not pages and url == normalized_seed:
                    raise ValueError(f"Failed to fetch website: {exc}") from exc
                continue

            if len(page.content.strip()) < 30:
                warnings.append(f"Skipped {final_url}: page had almost no extractable text.")
                continue

            pages.append(page)

            if depth < max_depth and len(pages) < max_pages:
                for link in page.links:
                    if link not in visited and _same_domain(link, root_domain):
                        queue.append((link, depth + 1))

    if not pages:
        raise ValueError("No readable text content could be extracted from the website.")

    return CrawlResult(
        seed_url=normalized_seed,
        domain=root_domain,
        pages=pages,
        warnings=warnings,
    )
