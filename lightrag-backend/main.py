"""
FedComply — LightRAG Compliance Audit API
=========================================

A lightweight, high-performance REST API that turns the FedComply LightRAG
engine into a full product backend.

Pipeline for POST /api/analyze-proposal:
  1. Receive a PDF upload.
  2. Parse it with PyMuPDF (fitz): extract per-page text + precise bounding
     boxes (x0, y0, x1, y1) and render each page to a PNG so the frontend can
     align highlight overlays pixel-perfectly.
  3. Run the compliance audit through the LightRAG retrieval + LLM pipeline,
     segmenting the proposal so EVERY page is examined. Judgments are derived
     solely from the user's ingested rules — there is no built-in sample content.
  4. Map every finding back to the exact PyMuPDF bounding box via text search.
  5. Return a structured JSON response (status, summary, findings, the cited
     FAR regulation, and the exact coordinates for highlighting).
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import math
import os
import re
import time
import xml.etree.ElementTree as ET
from contextlib import asynccontextmanager
from typing import Any

import fitz  # PyMuPDF
import httpx
from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("fedcomply")

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
WORKING_DIR = os.getenv("FEDCOMPLY_WORKING_DIR", "./fedcomply_graph_data")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://host.docker.internal:11434")
LLM_MODEL = os.getenv("FEDCOMPLY_LLM_MODEL", "llama3.1")
EMBED_MODEL = os.getenv("FEDCOMPLY_EMBED_MODEL", "mxbai-embed-large")
RENDER_ZOOM = float(os.getenv("FEDCOMPLY_RENDER_ZOOM", "2.0"))  # page render crispness
# When false (default), the FAR knowledge graph is queried for grounding context
# but the proposal itself is NOT mutated into the graph (keeps audits stateless).
INGEST_PROPOSAL = os.getenv("FEDCOMPLY_INGEST_PROPOSAL", "0") == "1"
# Rough per-chunk ingestion time (s) used for progress/ETA estimation.
SECONDS_PER_CHUNK = float(os.getenv("FEDCOMPLY_SECONDS_PER_CHUNK", "8"))
CHARS_PER_CHUNK = 1100

# --- Performance tuning (accuracy-preserving speedups) --------------------- #
# Context window for entity-extraction during ingestion. Extraction prompts are
# ~3k tokens, so 4096 fits comfortably while being far faster + lighter than the
# old 8192 (≈4x KV cache). Query answers keep a larger window so the retrieved
# knowledge-base context is never truncated.
INGEST_NUM_CTX = int(os.getenv("FEDCOMPLY_INGEST_NUM_CTX", "4096"))
QUERY_NUM_CTX = int(os.getenv("FEDCOMPLY_QUERY_NUM_CTX", "8192"))
# Concurrent LLM/embedding requests fired at Ollama. Pair with OLLAMA_NUM_PARALLEL
# (set in start.sh) so these actually run in parallel instead of serializing.
LLM_MAX_ASYNC = int(os.getenv("FEDCOMPLY_LLM_MAX_ASYNC", "4"))
EMBED_MAX_ASYNC = int(os.getenv("FEDCOMPLY_EMBED_MAX_ASYNC", "8"))

os.makedirs(WORKING_DIR, exist_ok=True)

# NOTE: There is intentionally NO hardcoded regulation text or example findings
# in this file. All compliance judgments are derived exclusively from the rules
# the user ingests via the UI and the proposal the user uploads. If no rules are
# ingested or the LLM is unavailable, the audit returns no findings rather than
# inventing sample content.

# --------------------------------------------------------------------------- #
# LightRAG engine (initialized lazily; degrades gracefully if unavailable)
# --------------------------------------------------------------------------- #
RAG: Any | None = None
RAG_READY = False

# Background rule-ingestion job registry (GraphRAG ingestion is LLM-heavy and
# can take minutes for large documents, so it runs off the request thread).
INGEST_JOBS: dict[str, dict[str, Any]] = {}
INGEST_LOCK = asyncio.Lock()

# Background proposal-audit jobs (LLM-heavy; serialized so Ollama is not overloaded).
ANALYZE_JOBS: dict[str, dict[str, Any]] = {}
ANALYZE_LOCK = asyncio.Lock()
SECONDS_PER_AUDIT_CHUNK = float(os.getenv("FEDCOMPLY_SECONDS_PER_AUDIT_CHUNK", "12"))
MAX_UPLOAD_MB = int(os.getenv("FEDCOMPLY_MAX_UPLOAD_MB", "100"))


def _purge_short_llm_cache_entries(min_chars: int = 80) -> None:
    """Remove truncated entries from LightRAG's on-disk LLM response cache."""
    path = os.path.join(WORKING_DIR, "kv_store_llm_response_cache.json")
    if not os.path.exists(path):
        return
    try:
        with open(path, encoding="utf-8") as fh:
            cache = json.load(fh)
        cleaned = {
            k: v
            for k, v in cache.items()
            if not (isinstance(v, dict) and isinstance(v.get("return"), str) and len(v["return"]) < min_chars)
        }
        removed = len(cache) - len(cleaned)
        if removed:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(cleaned, fh, ensure_ascii=False)
            logger.info("[INIT] Purged %d truncated LLM cache entries.", removed)
    except Exception as exc:  # noqa: BLE001
        logger.warning("[INIT] Could not purge LLM cache: %s", exc)


async def init_lightrag() -> None:
    """Initialize the LightRAG engine and seed the FAR knowledge graph."""
    global RAG, RAG_READY
    try:
        from lightrag import LightRAG
        from lightrag.llm.ollama import ollama_embed, ollama_model_complete
        from lightrag.utils import EmbeddingFunc

        # nest_asyncio only patches the stdlib asyncio loop. It cannot patch
        # uvloop (raises "Can't patch loop of type uvloop.Loop"). We run uvicorn
        # with --loop asyncio so this succeeds; if anything goes wrong we simply
        # continue, since our endpoints await LightRAG coroutines directly.
        try:
            import nest_asyncio

            nest_asyncio.apply()
        except Exception as patch_exc:  # noqa: BLE001
            logger.warning("[INIT] nest_asyncio not applied (%s); continuing.", patch_exc)

        logger.info("[INIT] Initializing FedComply LightRAG Engine...")
        # Purge poisoned query-cache entries (truncated answers like "Based"/"It"
        # were cached by an earlier broken streaming path and would be replayed
        # verbatim on cache hits, making every answer look one-word).
        _purge_short_llm_cache_entries()

        rag = LightRAG(
            working_dir=WORKING_DIR,
            llm_model_func=ollama_model_complete,
            llm_model_name=LLM_MODEL,
            llm_model_kwargs={"host": OLLAMA_HOST, "options": {"num_ctx": INGEST_NUM_CTX}},
            # Saturate Ollama with concurrent extraction/embedding calls so
            # ingestion runs in parallel rather than one request at a time.
            llm_model_max_async=LLM_MAX_ASYNC,
            embedding_func=EmbeddingFunc(
                embedding_dim=1024,
                max_token_size=8192,
                func=lambda texts: ollama_embed(texts, embed_model=EMBED_MODEL, host=OLLAMA_HOST),
            ),
            embedding_func_max_async=EMBED_MAX_ASYNC,
            # Reuse cached extraction results: re-ingesting the same document (or
            # overlapping chunks) is then near-instant. Query answering still
            # bypasses cache via our own Ollama call, so no stale-answer risk.
            enable_llm_cache_for_entity_extract=True,
            # Never serve full query answers from cache (avoids replaying a bad
            # cached entry); extraction caching above is unaffected.
            enable_llm_cache=False,
        )
        await rag.initialize_storages()

        RAG = rag
        RAG_READY = True

        # No auto-seeding: the knowledge graph reflects ONLY the user's own
        # ingested rule documents. A clean start has an empty graph by design.

        logger.info("[INIT] LightRAG engine ready.")
    except Exception as exc:  # noqa: BLE001 — must keep the API up regardless
        RAG = None
        RAG_READY = False
        logger.warning("[INIT] LightRAG unavailable: %s", exc)


@asynccontextmanager
async def lifespan(_: FastAPI):
    await init_lightrag()
    yield


app = FastAPI(title="FedComply Compliance Audit API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --------------------------------------------------------------------------- #
# PDF parsing (PyMuPDF) — text blocks, coordinates, and page rendering
# --------------------------------------------------------------------------- #
def parse_pdf(data: bytes) -> dict[str, Any]:
    """Parse a PDF: per-page text, bounding boxes, and a rendered PNG image."""
    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Unable to read PDF: {exc}") from exc

    pages: list[dict[str, Any]] = []
    full_text_parts: list[str] = []
    page_count = doc.page_count
    # Reduce render resolution for very long documents (saves memory/time on large files).
    render_zoom = RENDER_ZOOM
    if page_count > 40:
        render_zoom = min(render_zoom, 1.2)
    if page_count > 80:
        render_zoom = min(render_zoom, 0.9)

    for page_index in range(page_count):
        page = doc[page_index]
        rect = page.rect

        # Text blocks with precise bounding boxes (x0, y0, x1, y1).
        blocks = []
        for b in page.get_text("blocks"):
            x0, y0, x1, y1, text = b[0], b[1], b[2], b[3], b[4]
            text = (text or "").strip()
            if not text:
                continue
            blocks.append(
                {"x0": round(x0, 2), "y0": round(y0, 2), "x1": round(x1, 2), "y1": round(y1, 2), "text": text}
            )

        page_text = page.get_text("text")
        full_text_parts.append(page_text)

        # Render the page to a PNG so the frontend overlays align perfectly.
        pix = page.get_pixmap(matrix=fitz.Matrix(render_zoom, render_zoom), alpha=False)
        png_b64 = base64.b64encode(pix.tobytes("png")).decode("ascii")

        pages.append(
            {
                "page": page_index,
                "width": round(rect.width, 2),
                "height": round(rect.height, 2),
                "image": f"data:image/png;base64,{png_b64}",
                "blocks": blocks,
                "text": page_text,
            }
        )

    result = {
        "page_count": doc.page_count,
        "pages": pages,
        "full_text": "\n".join(full_text_parts),
        "_doc": doc,  # kept open for geometric search; closed by caller
    }
    return result


def locate_quote(doc: "fitz.Document", quote: str) -> list[dict[str, Any]]:
    """Find the single best bounding box for a verbatim quote (one box only)."""
    quote = (quote or "").strip()
    if not quote:
        return []

    candidates = [quote]
    words = quote.split()
    if len(words) > 8:
        candidates.append(" ".join(words[:8]))
    if len(words) > 4:
        candidates.append(" ".join(words[:4]))

    for cand in candidates:
        for page_index in range(doc.page_count):
            try:
                rects = doc[page_index].search_for(cand, quads=False)
            except Exception:  # noqa: BLE001
                rects = []
            if rects:
                r = rects[0]
                return [
                    {
                        "page": page_index,
                        "x0": round(r.x0, 2),
                        "y0": round(r.y0, 2),
                        "x1": round(r.x1, 2),
                        "y1": round(r.y1, 2),
                    }
                ]
    return []


def _rects_overlap(a: dict[str, Any], b: dict[str, Any], min_gap: float = 14.0) -> bool:
    """True when two PDF-coordinate boxes sit on the same page and overlap."""
    if a.get("page") != b.get("page"):
        return False
    ax0, ay0, ax1, ay1 = float(a["x0"]), float(a["y0"]), float(a["x1"]), float(a["y1"])
    bx0, by0, bx1, by1 = float(b["x0"]), float(b["y0"]), float(b["x1"]), float(b["y1"])
    if ax1 + min_gap < bx0 or bx1 + min_gap < ax0:
        return False
    if ay1 + min_gap < by0 or by1 + min_gap < ay0:
        return False
    return True


def dedupe_findings_by_location(findings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop findings that map to essentially the same text region."""
    kept: list[dict[str, Any]] = []
    for f in findings:
        boxes = f.get("boxes") or []
        if not boxes:
            kept.append(f)
            continue
        primary = boxes[0]
        if any(_rects_overlap(primary, (k.get("boxes") or [{}])[0]) for k in kept if k.get("boxes")):
            continue
        kept.append(f)
    for idx, f in enumerate(kept, start=1):
        f["id"] = str(idx)
    return kept


# --------------------------------------------------------------------------- #
# Rule-file parsing & knowledge graph utilities
# --------------------------------------------------------------------------- #
def parse_file_to_text(filename: str, data: bytes) -> str:
    """Extract plain text from an uploaded rule file (PDF, TXT, or MD)."""
    name = (filename or "").lower()
    if name.endswith(".pdf"):
        try:
            doc = fitz.open(stream=data, filetype="pdf")
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=f"Unable to read PDF: {exc}") from exc
        try:
            return "\n".join(page.get_text("text") for page in doc)
        finally:
            doc.close()
    # Treat everything else as UTF-8 text.
    try:
        return data.decode("utf-8", errors="ignore")
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Unable to read text file: {exc}") from exc


_GRAPHML_NS = {"g": "http://graphml.graphdrawing.org/xmlns"}

# Color palette for entity types (rendered client-side; kept here for the legend).
ENTITY_PALETTE = {
    "organization": "#2f6df6",
    "person": "#c14bd0",
    "geo": "#18914f",
    "location": "#18914f",
    "event": "#c47d12",
    "category": "#6f5cf6",
    "content": "#0f9bb0",
    "technology": "#0f9bb0",
    "concept": "#8b5cf6",
    "unknown": "#8b91a8",
}


def parse_graphml(path: str) -> dict[str, Any]:
    """Parse a LightRAG GraphML file into nodes/edges for visualization."""
    if not os.path.exists(path) or os.path.getsize(path) < 50:
        return {"nodes": [], "edges": [], "stats": {"nodes": 0, "edges": 0, "types": {}}}

    try:
        tree = ET.parse(path)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to parse graphml: %s", exc)
        return {"nodes": [], "edges": [], "stats": {"nodes": 0, "edges": 0, "types": {}}}

    root = tree.getroot()

    # Resolve <key id> -> attr.name for nodes and edges separately.
    node_keys: dict[str, str] = {}
    edge_keys: dict[str, str] = {}
    for key in root.findall("g:key", _GRAPHML_NS):
        kid = key.get("id")
        name = key.get("attr.name")
        domain = key.get("for")
        if not kid or not name:
            continue
        if domain == "node":
            node_keys[kid] = name
        elif domain == "edge":
            edge_keys[kid] = name

    graph = root.find("g:graph", _GRAPHML_NS)
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    types: dict[str, int] = {}

    if graph is None:
        return {"nodes": [], "edges": [], "stats": {"nodes": 0, "edges": 0, "types": {}}}

    valid_ids: set[str] = set()
    for node in graph.findall("g:node", _GRAPHML_NS):
        nid = node.get("id")
        if not nid:
            continue
        attrs = {node_keys.get(d.get("key", ""), d.get("key", "")): (d.text or "") for d in node.findall("g:data", _GRAPHML_NS)}
        etype = (attrs.get("entity_type") or "unknown").strip().lower()
        types[etype] = types.get(etype, 0) + 1
        valid_ids.add(nid)
        nodes.append(
            {
                "id": nid,
                "label": attrs.get("entity_id") or nid,
                "type": etype,
                "description": (attrs.get("description") or "").strip(),
            }
        )

    for edge in graph.findall("g:edge", _GRAPHML_NS):
        src, tgt = edge.get("source"), edge.get("target")
        if not src or not tgt or src not in valid_ids or tgt not in valid_ids:
            continue
        attrs = {edge_keys.get(d.get("key", ""), d.get("key", "")): (d.text or "") for d in edge.findall("g:data", _GRAPHML_NS)}
        try:
            weight = float(attrs.get("weight", "1") or "1")
        except ValueError:
            weight = 1.0
        edges.append(
            {
                "source": src,
                "target": tgt,
                "description": (attrs.get("description") or "").strip(),
                "keywords": (attrs.get("keywords") or "").strip(),
                "weight": weight,
            }
        )

    return {"nodes": nodes, "edges": edges, "stats": {"nodes": len(nodes), "edges": len(edges), "types": types}}


def read_ingested_docs() -> list[dict[str, Any]]:
    """List documents that have been ingested into the knowledge base."""
    status_path = os.path.join(WORKING_DIR, "kv_store_doc_status.json")
    if not os.path.exists(status_path):
        return []
    try:
        with open(status_path, encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception:  # noqa: BLE001
        return []

    docs: list[dict[str, Any]] = []
    for doc_id, meta in data.items():
        if not isinstance(meta, dict):
            continue
        fp = meta.get("file_path") or ""
        name = os.path.basename(fp) if fp and fp != "unknown_source" else (fp or "Untitled rule set")
        docs.append(
            {
                "id": doc_id,
                "name": name,
                "summary": (meta.get("content_summary") or "").strip(),
                "length": meta.get("content_length", 0),
                "chunks": meta.get("chunks_count", 0),
                "status": meta.get("status", "processed"),
                "created_at": meta.get("created_at", ""),
            }
        )
    docs.sort(key=lambda d: d.get("created_at", ""), reverse=True)
    return docs


# --------------------------------------------------------------------------- #
# Compliance audit (LightRAG + LLM, with deterministic fallback)
# --------------------------------------------------------------------------- #
STRUCTURED_PROMPT = """You are FedComply, a federal acquisition compliance auditor.
Audit the CONTRACTOR PROPOSAL below against the COMPLIANCE RULES CONTEXT (the
uploaded regulation knowledge base).

Classify every finding into EXACTLY one of three categories:
- "pass"      -> The proposal clearly satisfies a rule (a corresponding compliant clause/statement exists).
- "warning"   -> Ambiguous or incomplete; a human reviewer must verify (you are not certain).
- "violation" -> The proposal clearly breaks a rule.

Return ONLY a JSON object of the form:
{{"findings": [
  {{"status": "violation" | "warning" | "pass",
    "title": "<short finding title>",
    "far_reference": "<cited rule / clause / section, e.g. FAR 52.204-27>",
    "summary": "<one or two sentence explanation grounded in the rules>",
    "quote": "<a SHORT verbatim phrase copied EXACTLY from the proposal that this finding refers to>"
  }}
]}}

Rules:
- The "quote" MUST be copied verbatim (character-for-character) from the proposal so it can be located in the document.
- Prefer 4-12 word quotes. Produce 3-8 findings covering the most material issues and include at least one compliant ("pass") item when warranted.

COMPLIANCE RULES CONTEXT:
{context}

CONTRACTOR PROPOSAL:
{proposal}
"""


async def get_far_context(question: str) -> str:
    """Retrieve grounding context from the user's ingested rule knowledge graph.

    Returns an empty string when nothing is ingested — we never fall back to any
    built-in sample regulation text.
    """
    if RAG_READY and RAG is not None:
        try:
            from lightrag import QueryParam

            # only_need_context: return the retrieved graph+vector context, NOT a
            # generated answer (LightRAG's generation step truncates output here).
            ctx = await RAG.aquery(
                question,
                param=QueryParam(mode="mix", only_need_context=True, enable_rerank=False),
            )
            if ctx and isinstance(ctx, str):
                return ctx
        except Exception as exc:  # noqa: BLE001
            logger.warning("LightRAG context retrieval failed: %s", exc)
    return ""


# Proposal audit chunking: the LLM can only reliably reason over a few thousand
# characters at a time. To cover the ENTIRE document (not just the first pages)
# we split the proposal into segments and audit each one, then aggregate.
AUDIT_CHUNK_CHARS = int(os.getenv("FEDCOMPLY_AUDIT_CHUNK_CHARS", "10000"))
AUDIT_CHUNK_OVERLAP = 300
AUDIT_MAX_CHUNKS = int(os.getenv("FEDCOMPLY_AUDIT_MAX_CHUNKS", "24"))
AUDIT_CONCURRENCY = int(os.getenv("FEDCOMPLY_AUDIT_CONCURRENCY", "1"))


def _split_by_pages(pages: list[dict[str, Any]], target_chars: int | None = None) -> list[str]:
    """Split proposal text by page boundaries for full-document coverage."""
    target = target_chars or AUDIT_CHUNK_CHARS
    chunks: list[str] = []
    buf: list[str] = []
    size = 0
    for page in pages:
        text = (page.get("text") or "").strip()
        if not text:
            continue
        if size + len(text) > target and buf:
            chunks.append("\n\n".join(buf))
            buf = [text]
            size = len(text)
        else:
            buf.append(text)
            size += len(text)
        if len(chunks) >= AUDIT_MAX_CHUNKS:
            break
    if buf and len(chunks) < AUDIT_MAX_CHUNKS:
        chunks.append("\n\n".join(buf))
    return [c for c in chunks if c.strip()]


def _split_for_audit(text: str) -> list[str]:
    """Split proposal text into overlapping, paragraph-aware segments."""
    text = text or ""
    if len(text) <= AUDIT_CHUNK_CHARS:
        return [text] if text.strip() else []
    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n and len(chunks) < AUDIT_MAX_CHUNKS:
        end = min(n, start + AUDIT_CHUNK_CHARS)
        if end < n:  # try to break on a paragraph/sentence boundary
            brk = text.rfind("\n\n", start + AUDIT_CHUNK_CHARS // 2, end)
            if brk == -1:
                brk = text.rfind(". ", start + AUDIT_CHUNK_CHARS // 2, end)
            if brk != -1:
                end = brk + 1
        chunks.append(text[start:end])
        if end >= n:
            break
        start = max(end - AUDIT_CHUNK_OVERLAP, start + 1)
    return chunks


async def llm_structured_findings(proposal_text: str, context: str) -> list[dict[str, Any]]:
    """Ask the LLM for structured findings (JSON) for ONE proposal segment."""
    prompt = STRUCTURED_PROMPT.format(context=context[:6000], proposal=proposal_text)
    async with httpx.AsyncClient(timeout=300) as client:
        resp = await client.post(
            f"{OLLAMA_HOST}/api/generate",
            json={
                "model": LLM_MODEL,
                "prompt": prompt,
                "stream": False,
                "format": "json",
                "options": {"num_ctx": QUERY_NUM_CTX},
            },
        )
        resp.raise_for_status()
        raw = resp.json().get("response", "{}")

    data = json.loads(raw)
    findings = data.get("findings", []) if isinstance(data, dict) else []
    cleaned: list[dict[str, Any]] = []
    for f in findings:
        if not isinstance(f, dict):
            continue
        status = str(f.get("status", "")).lower()
        if status not in {"violation", "warning", "pass"}:
            status = "warning"
        quote = str(f.get("quote", "")).strip()
        if not quote:
            continue
        cleaned.append(
            {
                "status": status,
                "title": str(f.get("title", "Compliance finding")).strip(),
                "far_reference": str(f.get("far_reference", "")).strip() or "Ingested rule",
                "summary": str(f.get("summary", "")).strip(),
                "quote": quote,
            }
        )
    return cleaned


async def run_compliance_audit(
    full_text: str,
    pages: list[dict[str, Any]],
    doc: "fitz.Document",
    progress_cb: Any | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Audit the FULL proposal against the user's ingested rules."""
    if not RAG_READY:
        logger.warning("Audit requested but LightRAG/LLM is unavailable.")
        return [], "unavailable"

    context = await get_far_context(
        "List every compliance requirement, prohibition, mandatory representation, "
        "and evaluation criterion a contractor proposal must satisfy."
    )
    if not context.strip():
        logger.warning("Audit requested but no rules are ingested.")
        return [], "no-rules"

    segments = _split_by_pages(pages) or _split_for_audit(full_text)
    if not segments:
        return [], "lightrag+llm"

    total = len(segments)
    enriched: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    idx = 0

    for seg_i, seg in enumerate(segments):
        try:
            seg_findings = await llm_structured_findings(seg, context)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Segment audit failed: %s", exc)
            seg_findings = []

        for f in seg_findings:
            key = (f["status"], re.sub(r"\s+", " ", f["quote"]).lower()[:80])
            if key in seen:
                continue
            seen.add(key)
            boxes = locate_quote(doc, f.get("quote", ""))
            idx += 1
            enriched.append(
                {
                    "id": str(idx),
                    "status": f["status"],
                    "title": f["title"],
                    "far_reference": f["far_reference"],
                    "summary": f["summary"],
                    "quote": f.get("quote", ""),
                    "boxes": boxes,
                }
            )

        if progress_cb:
            progress_cb(seg_i + 1, total)

    return dedupe_findings_by_location(enriched), "lightrag+llm"


def summarize(findings: list[dict[str, Any]]) -> dict[str, int]:
    summary = {"compliant": 0, "warnings": 0, "critical": 0, "total": len(findings)}
    for f in findings:
        if f["status"] == "pass":
            summary["compliant"] += 1
        elif f["status"] == "warning":
            summary["warnings"] += 1
        elif f["status"] == "violation":
            summary["critical"] += 1
    return summary


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {"status": "ok", "lightrag_ready": RAG_READY, "llm_model": LLM_MODEL}


async def _analyze_proposal_task(job_id: str, filename: str, data: bytes) -> None:
    """Run a full proposal audit off the request thread (serialized via ANALYZE_LOCK)."""
    job = ANALYZE_JOBS[job_id]
    async with ANALYZE_LOCK:
        job["status"] = "processing"
        job["started_at"] = time.time()
        try:
            parsed = parse_pdf(data)
            doc = parsed.pop("_doc")
            segments = _split_by_pages(parsed["pages"]) or _split_for_audit(parsed["full_text"])
            job["segments_total"] = max(1, len(segments))
            job["segments_done"] = 0
            job["progress"] = 2

            def _progress(done: int, total: int) -> None:
                job["segments_done"] = done
                job["progress"] = max(2, min(99, int(100 * done / max(1, total))))

            try:
                if INGEST_PROPOSAL and RAG_READY and RAG is not None:
                    try:
                        await RAG.ainsert(parsed["full_text"])
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Proposal ingestion skipped: %s", exc)

                findings, engine = await run_compliance_audit(
                    parsed["full_text"], parsed["pages"], doc, progress_cb=_progress
                )
            finally:
                doc.close()

            client_pages = [
                {"page": p["page"], "width": p["width"], "height": p["height"], "image": p["image"]}
                for p in parsed["pages"]
            ]
            job["status"] = "done"
            job["progress"] = 100
            job["result"] = {
                "status": "success",
                "engine": engine,
                "document": {
                    "filename": filename,
                    "page_count": parsed["page_count"],
                    "pages": client_pages,
                },
                "summary": summarize(findings),
                "findings": findings,
            }
            logger.info(
                "Audit complete: %s (%d pages, %d findings)",
                filename,
                parsed["page_count"],
                len(findings),
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Proposal audit failed")
            job["status"] = "error"
            job["error"] = str(exc)
        finally:
            job["finished_at"] = time.time()


@app.post("/api/analyze-proposal")
async def analyze_proposal(file: UploadFile = File(...)) -> JSONResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided.")
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported by the analyzer.")

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(
            status_code=400,
            detail=f"File exceeds {MAX_UPLOAD_MB} MB limit. Split large submissions or raise FEDCOMPLY_MAX_UPLOAD_MB.",
        )

    # Quick page count for ETA estimation.
    try:
        quick = fitz.open(stream=data, filetype="pdf")
        page_count = quick.page_count
        quick.close()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Unable to read PDF: {exc}") from exc

    segments_est = max(1, min(AUDIT_MAX_CHUNKS, math.ceil(page_count / 3)))
    est_seconds = round(segments_est * SECONDS_PER_AUDIT_CHUNK + 8)
    job_id = f"audit-{int(time.time() * 1000)}"
    ANALYZE_JOBS[job_id] = {
        "job_id": job_id,
        "filename": file.filename,
        "page_count": page_count,
        "segments_est": segments_est,
        "est_seconds": est_seconds,
        "segments_total": segments_est,
        "segments_done": 0,
        "progress": 0,
        "status": "queued",
        "error": None,
        "result": None,
        "created_at": time.time(),
        "started_at": None,
        "finished_at": None,
    }
    logger.info(
        "Queued proposal audit: %s (%d bytes, %d pages, ~%d segments) job=%s",
        file.filename,
        len(data),
        page_count,
        segments_est,
        job_id,
    )
    asyncio.create_task(_analyze_proposal_task(job_id, file.filename, data))

    return JSONResponse(
        {
            "status": "processing",
            "job_id": job_id,
            "filename": file.filename,
            "page_count": page_count,
            "segments_est": segments_est,
            "est_seconds": est_seconds,
            "message": "Audit queued. Large documents are reviewed segment-by-segment for full coverage.",
        }
    )


@app.get("/api/analyze-status/{job_id}")
async def analyze_status(job_id: str) -> dict[str, Any]:
    """Poll the status of a background proposal-audit job."""
    job = ANALYZE_JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Unknown job id.")

    out = dict(job)
    if job["status"] in {"queued", "processing"}:
        ref = job.get("started_at") or job.get("created_at") or time.time()
        elapsed = max(0.0, time.time() - ref)
        est = float(job.get("est_seconds") or 60)
        if job["status"] == "processing" and job.get("segments_done"):
            per = elapsed / max(1, job["segments_done"])
            remaining = max(0, (job.get("segments_total", 1) - job["segments_done"]) * per)
            out["eta"] = round(remaining)
        else:
            out["eta"] = max(0, round(est - elapsed))
        out["elapsed"] = round(elapsed)
    return out


# Annotation colors per finding status (RGB 0..1 for PyMuPDF).
_ANNOT_COLORS = {
    "violation": (0.85, 0.27, 0.24),
    "warning": (0.77, 0.49, 0.07),
    "pass": (0.09, 0.57, 0.31),
}
_STATUS_LABEL = {"violation": "CRITICAL", "warning": "REVIEW", "pass": "COMPLIANT"}
_CALLOUT_W = 158.0
_CALLOUT_H = 66.0
_CALLOUT_GAP = 8.0
_CALLOUT_MARGIN = 10.0


def _draw_arrowhead(page: "fitz.Page", tip: "fitz.Point", tail: "fitz.Point", color: tuple[float, float, float]) -> None:
    """Draw a small arrowhead at *tip* pointing from *tail*."""
    dx, dy = tip.x - tail.x, tip.y - tail.y
    length = math.hypot(dx, dy) or 1.0
    ux, uy = dx / length, dy / length
    px, py = -uy, ux
    size = 7.0
    p1 = fitz.Point(tip.x - ux * size + px * size * 0.45, tip.y - uy * size + py * size * 0.45)
    p2 = fitz.Point(tip.x - ux * size - px * size * 0.45, tip.y - uy * size - py * size * 0.45)
    page.draw_polyline([p1, tip, p2], color=color, width=1.0)


def _layout_page_callouts(
    page_items: list[dict[str, Any]], page_w: float, page_h: float
) -> list[dict[str, Any]]:
    """Assign non-overlapping callout boxes in the right margin for one page."""
    margin = _CALLOUT_MARGIN
    box_w, box_h, gap = _CALLOUT_W, _CALLOUT_H, _CALLOUT_GAP
    cx = page_w - box_w - margin
    sorted_items = sorted(page_items, key=lambda it: (it["rect"].y0 + it["rect"].y1) / 2)
    cursor = margin
    laid_out: list[dict[str, Any]] = []
    for item in sorted_items:
        target_y = (item["rect"].y0 + item["rect"].y1) / 2
        cy = max(margin, target_y - box_h / 2)
        if cy < cursor:
            cy = cursor
        if cy + box_h > page_h - margin:
            cy = max(margin, page_h - margin - box_h)
        cursor = cy + box_h + gap
        item = dict(item)
        item["callout"] = fitz.Rect(cx, cy, cx + box_w, cy + box_h)
        laid_out.append(item)
    return laid_out


def _annotate_page_callouts(page: "fitz.Page", page_items: list[dict[str, Any]]) -> None:
    """Burn highlights, margin callout boxes, and leader arrows into one page."""
    laid_out = _layout_page_callouts(page_items, page.rect.width, page.rect.height)
    for item in laid_out:
        finding = item["finding"]
        status = str(finding.get("status", "warning")).lower()
        color = _ANNOT_COLORS.get(status, _ANNOT_COLORS["warning"])
        label = _STATUS_LABEL.get(status, "REVIEW")
        rect: fitz.Rect = item["rect"]
        callout: fitz.Rect = item["callout"]
        fid = finding.get("id", "?")
        title = str(finding.get("title", "Finding")).strip()
        summary = str(finding.get("summary", "")).strip()
        rule = str(finding.get("far_reference", "Ingested rule")).strip()

        hl = page.add_highlight_annot(rect)
        hl.set_colors(stroke=color)
        hl.set_info(
            title=f"[{label}] #{fid} {title}",
            content=f"{summary}\n\nRule: {rule}",
        )
        hl.update()

        line_start = fitz.Point(callout.x0, (callout.y0 + callout.y1) / 2)
        line_end = fitz.Point(rect.x1, (rect.y0 + rect.y1) / 2)
        page.draw_line(line_start, line_end, color=color, width=1.15)
        _draw_arrowhead(page, line_end, line_start, color)

        page.draw_rect(callout, color=color, width=1.2)
        text = f"#{fid} [{label}]\n{title[:48]}\n{summary[:95]}"
        pad = fitz.Rect(5, 4, -5, -4)
        page.insert_textbox(
            callout + pad,
            text,
            fontsize=7,
            color=color,
            align=fitz.TEXT_ALIGN_LEFT,
        )


@app.post("/api/annotate-pdf")
async def annotate_pdf(file: UploadFile = File(...), findings: str = Form("[]")) -> StreamingResponse:
    """Return the original PDF with margin callout boxes, leader arrows, and
    colored highlights for every finding."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="A PDF file is required.")
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        items = json.loads(findings)
        if not isinstance(items, list):
            items = []
    except Exception:  # noqa: BLE001
        items = []

    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Unable to read PDF: {exc}") from exc

    try:
        by_page: dict[int, list[dict[str, Any]]] = {}
        for f in items:
            if not isinstance(f, dict):
                continue
            boxes = f.get("boxes") or []
            if not boxes:
                continue
            b = boxes[0]
            try:
                page_index = int(b.get("page", 0))
                if page_index < 0 or page_index >= doc.page_count:
                    continue
                rect = fitz.Rect(float(b["x0"]), float(b["y0"]), float(b["x1"]), float(b["y1"]))
                by_page.setdefault(page_index, []).append({"finding": f, "rect": rect})
            except Exception:  # noqa: BLE001
                continue

        for page_index, page_items in by_page.items():
            _annotate_page_callouts(doc[page_index], page_items)

        out = io.BytesIO()
        doc.save(out, garbage=3, deflate=True)
        out.seek(0)
    finally:
        doc.close()

    base = re.sub(r"\.pdf$", "", file.filename, flags=re.I)
    download_name = f"{base}_annotated.pdf"
    return StreamingResponse(
        out,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{download_name}"'},
    )


async def _ingest_rule_task(job_id: str, filename: str, text: str) -> None:
    """Run the (slow) LightRAG ingestion off the request path."""
    job = INGEST_JOBS[job_id]
    async with INGEST_LOCK:  # serialize ingestions to keep LightRAG state safe
        job["status"] = "processing"
        job["started_at"] = time.time()
        try:
            try:
                await RAG.ainsert(text, file_paths=[filename])
            except TypeError:
                await RAG.ainsert(text)
            graph = parse_graphml(os.path.join(WORKING_DIR, "graph_chunk_entity_relation.graphml"))
            job["status"] = "done"
            job["graph_stats"] = graph["stats"]
            logger.info("Rule ingested: %s -> %s", filename, graph["stats"])
        except Exception as exc:  # noqa: BLE001
            logger.exception("Rule ingestion failed")
            job["status"] = "error"
            job["error"] = str(exc)
        finally:
            job["finished_at"] = time.time()


@app.post("/api/upload-rule")
async def upload_rule(file: UploadFile = File(...)) -> JSONResponse:
    """Accept a rule file and ingest it into the knowledge graph in the background."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided.")
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    text = parse_file_to_text(file.filename, data)
    if not text.strip():
        raise HTTPException(status_code=400, detail="No extractable text found in the rule file.")

    if not (RAG_READY and RAG is not None):
        raise HTTPException(
            status_code=503,
            detail="LightRAG engine is not available (Ollama not reachable). Start Ollama to build the knowledge graph.",
        )

    chunks_est = max(1, math.ceil(len(text) / CHARS_PER_CHUNK))
    est_seconds = round(chunks_est * SECONDS_PER_CHUNK + 6)
    job_id = f"job-{int(time.time() * 1000)}"
    INGEST_JOBS[job_id] = {
        "job_id": job_id,
        "filename": file.filename,
        "characters": len(text),
        "chunks_est": chunks_est,
        "est_seconds": est_seconds,
        "status": "queued",
        "error": None,
        "graph_stats": None,
        "created_at": time.time(),
        "started_at": None,
    }
    logger.info("Queued rule ingestion: %s (%d chars, ~%d chunks) job=%s", file.filename, len(text), chunks_est, job_id)
    asyncio.create_task(_ingest_rule_task(job_id, file.filename, text))

    return JSONResponse(
        {
            "status": "processing",
            "job_id": job_id,
            "filename": file.filename,
            "characters": len(text),
            "chunks_est": chunks_est,
            "est_seconds": est_seconds,
            "message": "Ingestion started. This can take a few minutes for large documents.",
        }
    )


@app.get("/api/ingest-status/{job_id}")
async def ingest_status(job_id: str) -> dict[str, Any]:
    """Poll the status of a background rule-ingestion job (with progress + ETA)."""
    job = INGEST_JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Unknown job id.")

    out = dict(job)
    if job["status"] in {"queued", "processing"}:
        ref = job.get("started_at") or job.get("created_at") or time.time()
        elapsed = max(0.0, time.time() - ref)
        est = max(1.0, float(job.get("est_seconds", 30)))
        out["elapsed"] = round(elapsed, 1)
        out["progress"] = min(95, int(elapsed / est * 100))
        out["eta"] = max(0, int(round(est - elapsed)))
    elif job["status"] == "done":
        out["progress"] = 100
        out["eta"] = 0
    return {"status": "ok", "job": out}


@app.delete("/api/rules/{doc_id}")
async def delete_rule(doc_id: str) -> dict[str, Any]:
    """Remove an ingested rule document (and its entities/relations) from the graph."""
    if not (RAG_READY and RAG is not None):
        raise HTTPException(status_code=503, detail="LightRAG engine is not available.")

    async with INGEST_LOCK:
        try:
            if hasattr(RAG, "adelete_by_doc_id"):
                await RAG.adelete_by_doc_id(doc_id)
            elif hasattr(RAG, "delete_by_doc_id"):
                result = RAG.delete_by_doc_id(doc_id)
                if asyncio.iscoroutine(result):
                    await result
            else:
                raise HTTPException(status_code=500, detail="Delete not supported by this LightRAG version.")
        except HTTPException:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("Rule deletion failed")
            raise HTTPException(status_code=500, detail=f"Delete failed: {exc}") from exc

    graph = parse_graphml(os.path.join(WORKING_DIR, "graph_chunk_entity_relation.graphml"))
    return {"status": "success", "deleted": doc_id, "rules": read_ingested_docs(), "graph_stats": graph["stats"]}


@app.post("/api/extract-text")
async def extract_text(file: UploadFile = File(...)) -> dict[str, Any]:
    """Extract plain text from a chat attachment WITHOUT ingesting it into the graph."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided.")
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    text = parse_file_to_text(file.filename, data)
    return {"status": "ok", "filename": file.filename, "characters": len(text), "text": text}


@app.get("/api/rules")
async def list_rules() -> dict[str, Any]:
    """List ingested regulation documents plus any in-flight ingestion jobs."""
    rules = read_ingested_docs()
    known = {r["name"] for r in rules}
    pending = [
        {
            "id": j["job_id"],
            "name": j["filename"],
            "summary": "Building knowledge graph — extracting entities & relationships…",
            "length": j.get("characters", 0),
            "chunks": 0,
            "status": "processing",
            "created_at": "zzz",  # sort newest/active first visually
        }
        for j in INGEST_JOBS.values()
        if j["status"] in {"queued", "processing"} and j["filename"] not in known
    ]
    active_jobs = sum(1 for j in INGEST_JOBS.values() if j["status"] in {"queued", "processing"})
    return {"status": "ok", "rules": pending + rules, "active_jobs": active_jobs}


@app.get("/api/graph")
async def get_graph() -> dict[str, Any]:
    """Return the knowledge graph (nodes + edges) for the mind-map view."""
    graph = parse_graphml(os.path.join(WORKING_DIR, "graph_chunk_entity_relation.graphml"))
    graph["status"] = "ok"
    graph["palette"] = ENTITY_PALETTE
    return graph


def fallback_chat(message: str) -> str:
    """Naive keyword retrieval over the user's OWN ingested rules when the LLM is
    offline. Never uses any built-in sample corpus."""
    corpus = ""
    full_docs_path = os.path.join(WORKING_DIR, "kv_store_full_docs.json")
    if os.path.exists(full_docs_path):
        try:
            with open(full_docs_path, encoding="utf-8") as fh:
                docs = json.load(fh)
            corpus = "\n".join(str(v.get("content", "")) for v in docs.values() if isinstance(v, dict))
        except Exception:  # noqa: BLE001
            pass

    if not corpus.strip():
        return (
            "I don't have any ingested rules yet, and the AI engine is offline. "
            "Please start Ollama and upload your regulation files under **Compliance Manuals** first."
        )

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", corpus) if p.strip()]
    words = {w for w in re.findall(r"[a-zA-Z]{4,}", message.lower())}
    best, best_score = "", 0
    for para in paragraphs:
        score = sum(1 for w in words if w in para.lower())
        if score > best_score:
            best, best_score = para, score
    if best_score == 0:
        return (
            "The AI engine is offline and I couldn't find a relevant passage in your ingested rules. "
            "Start Ollama for full GraphRAG answers."
        )
    return f"(Offline retrieval) Based on your ingested rules:\n\n{best}"


CHAT_SYSTEM_PROMPT = (
    "You are FedComply AI, an expert U.S. federal acquisition (FAR/DFARS) compliance assistant. Invented by Zephyr, an OSU student"
    "Answer the user's question grounded in the provided KNOWLEDGE BASE context and any ATTACHED DOCUMENT. Try to be short and concise. "
    "Cite specific regulation identifiers when relevant. "
    "Use clear Markdown: short headings, bold key terms, and bullet lists. "
    "If the answer is not supported by the provided context, say so plainly instead of inventing rules."
)


async def ollama_chat(prompt: str, system: str) -> str:
    """Call Ollama directly for a COMPLETE (non-streaming) answer.

    We bypass LightRAG's own answer-generation step (which truncates output to a
    single character in this version) and use LightRAG purely for retrieval.
    """
    import ollama

    client = ollama.AsyncClient(host=OLLAMA_HOST)
    resp = await client.chat(
        model=LLM_MODEL,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        options={"num_ctx": QUERY_NUM_CTX},
        stream=False,
    )
    msg = resp.get("message") if isinstance(resp, dict) else getattr(resp, "message", None)
    if isinstance(msg, dict):
        return (msg.get("content") or "").strip()
    return (getattr(msg, "content", "") or "").strip()


async def answer_question(message: str, mode: str, attachment: str | None) -> tuple[str, str]:
    """Produce a complete answer. Returns (answer, engine).

    Pipeline: LightRAG retrieves graph+vector context -> Ollama generates the
    full answer from that context. Degrades to the offline rule engine if the
    LLM or retrieval is unavailable.
    """
    if RAG_READY and RAG is not None:
        try:
            from lightrag import QueryParam

            kb_context = ""
            try:
                ctx = await RAG.aquery(message, param=QueryParam(mode=mode, only_need_context=True))
                if isinstance(ctx, str):
                    kb_context = ctx
            except Exception as exc:  # noqa: BLE001
                logger.warning("Context retrieval failed: %s", exc)

            parts: list[str] = []
            if kb_context.strip():
                parts.append("=== KNOWLEDGE BASE (ingested regulations) ===\n" + kb_context[:14000])
            if attachment and attachment.strip():
                parts.append("=== ATTACHED DOCUMENT (provided by user, context only) ===\n" + attachment.strip()[:8000])
            parts.append("=== QUESTION ===\n" + message)
            prompt = "\n\n".join(parts)

            answer = await ollama_chat(prompt, CHAT_SYSTEM_PROMPT)
            if answer:
                return answer, "lightrag"
        except Exception as exc:  # noqa: BLE001
            logger.warning("Chat generation failed, using fallback: %s", exc)

    return fallback_chat(_compose_message(message, attachment)), "fallback"


@app.post("/api/chat")
async def chat(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    """Conversational query against the GraphRAG knowledge base.

    Returns the COMPLETE answer as JSON. The frontend animates it locally,
    so no chunked-transfer / proxy-buffering issue can ever truncate it.
    """
    message = str(payload.get("message", "")).strip()
    if not message:
        raise HTTPException(status_code=400, detail="Empty message.")
    mode = str(payload.get("mode", "mix"))
    answer, engine = await answer_question(message, mode, payload.get("context"))
    return {"status": "ok", "answer": answer, "engine": engine, "mode": mode}


def _compose_message(message: str, context: str | None) -> str:
    """Prepend an optional (ephemeral) attached-document context to the question."""
    if context and context.strip():
        return (
            "You are given an attached document as additional context. Use it when relevant.\n\n"
            f"--- ATTACHED DOCUMENT ---\n{context.strip()[:8000]}\n--- END ATTACHED DOCUMENT ---\n\n"
            f"Question: {message}"
        )
    return message


@app.post("/api/chat/stream")
async def chat_stream(payload: dict[str, Any] = Body(...)) -> StreamingResponse:
    """Streaming chat. Computes the full answer first (reliable), then streams it."""
    message = str(payload.get("message", "")).strip()
    if not message:
        raise HTTPException(status_code=400, detail="Empty message.")
    mode = str(payload.get("mode", "mix"))
    answer, _ = await answer_question(message, mode, payload.get("context"))

    async def generate():
        step = 4
        for i in range(0, len(answer), step):
            yield answer[i : i + step]
            await asyncio.sleep(0.006)

    return StreamingResponse(
        generate(),
        media_type="text/plain; charset=utf-8",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/")
async def serve_frontend() -> FileResponse:
    index_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html")
    if not os.path.exists(index_path):
        raise HTTPException(status_code=404, detail="index.html not found")
    return FileResponse(
        index_path,
        headers={"Cache-Control": "no-cache, no-store, must-revalidate", "Pragma": "no-cache"},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
