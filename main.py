"""
FastAPI Backend — Perplexity Clone
/api/search — web search
/api/ask — Ollama streaming inference
/api/cite — fetch + extract source snippets
"""
import asyncio
import json
import sqlite3
import uuid
from datetime import datetime
from typing import AsyncGenerator, List, Optional

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

# =============================================================================
# CONFIG
# =============================================================================
DATABASE = "/root/resistenza-perplexity/history.db"
OLLAMA_BASE = "http://localhost:11434"
DEFAULT_MODEL = "qwen2.5-4b"
SEARCH_ENDPOINT = "http://localhost:8765/search"  # local scraper

# =============================================================================
# DATABASE
# =============================================================================
def init_db():
    conn = sqlite3.connect(DATABASE)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS conversations (
            id TEXT PRIMARY KEY,
            created_at TEXT,
            title TEXT
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id TEXT PRIMARY KEY,
            conversation_id TEXT,
            role TEXT,
            content TEXT,
            model TEXT,
            citations TEXT,
            created_at TEXT,
            FOREIGN KEY (conversation_id) REFERENCES conversations(id)
        )
    """)
    conn.commit()
    conn.close()

init_db()

# =============================================================================
# MODELS
# =============================================================================
class SearchRequest(BaseModel):
    query: str
    num_results: int = 5

class SearchResult(BaseModel):
    title: str
    url: str
    snippet: str
    source: Optional[str] = None

class AskRequest(BaseModel):
    question: str
    model: str = DEFAULT_MODEL
    conversation_id: Optional[str] = None
    search_context: Optional[List[SearchResult]] = None

class AskStreamResponse(BaseModel):
    token: str
    done: bool
    citations: Optional[List[str]] = None

class CiteRequest(BaseModel):
    url: str
    query: Optional[str] = None

# =============================================================================
# FASTAPI APP
# =============================================================================
app = FastAPI(title="Resistenza Perplexity Clone API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =============================================================================
# SEARCH — uses local scraper at localhost:8765
# =============================================================================
async def search_web(query: str, num_results: int = 5) -> List[SearchResult]:
    """Search using local scraper or Brave Search fallback"""
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                SEARCH_ENDPOINT,
                json={"query": query, "num_results": num_results}
            )
            if resp.status_code == 200:
                data = resp.json()
                results = []
                for item in data.get("results", []):
                    results.append(SearchResult(
                        title=item.get("title", ""),
                        url=item.get("url", ""),
                        snippet=item.get("snippet", ""),
                        source=item.get("source", "web")
                    ))
                return results
    except Exception as e:
        print(f"[SEARCH] Local scraper unavailable: {e}")

    # Fallback: Brave Search API (free tier: 2000 searches/month)
    brave_key = ""
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(
                "https://api.search.brave.com/res/v1/web/search",
                params={"q": query, "count": num_results},
                headers={"X-Subscription-Token": brave_key, "Accept": "application/json"}
            )
            if resp.status_code == 200:
                data = resp.json()
                results = []
                for item in data.get("web", {}).get("results", []):
                    results.append(SearchResult(
                        title=item.get("title", ""),
                        url=item.get("url", ""),
                        snippet=item.get("description", ""),
                        source="brave"
                    ))
                return results
    except Exception as e:
        print(f"[SEARCH] Brave fallback failed: {e}")

    return []

@app.post("/api/search")
async def api_search(req: SearchRequest):
    results = await search_web(req.query, req.num_results)
    return {"results": [r.model_dump() for r in results]}

# =============================================================================
# OLLAMA ASK — streaming
# =============================================================================
async def ask_ollama_stream(
    question: str,
    model: str,
    context: Optional[str] = None
) -> AsyncGenerator[str, None]:
    """Stream tokens from Ollama with optional search context"""
    import ollama

    # Build prompt with context
    if context:
        prompt = f"""السؤال: {question}

سياق من البحث:
{context}

أجب بشكل مختصر ودقيق مع ذكر المصادر."""
    else:
        prompt = question

    try:
        # Use ollama python package streaming
        stream = ollama.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            stream=True,
            options={"temperature": 0.7, "num_ctx": 4096}
        )
        for chunk in stream:
            token = chunk.get("message", {}).get("content", "")
            if token:
                yield f"data: {json.dumps({'token': token, 'done': False})}\n\n"
        yield f"data: {json.dumps({'token': '', 'done': True})}\n\n"
    except Exception as e:
        yield f"data: {json.dumps({'token': '', 'done': True, 'error': str(e)})}\n\n"

@app.post("/api/ask")
async def api_ask(req: AskRequest):
    """Streaming endpoint for Ollama inference"""
    conversation_id = req.conversation_id or str(uuid.uuid4())

    # Build search context string
    context_str = ""
    if req.search_context:
        context_str = "\n".join([
            f"- {r.title}: {r.snippet} ({r.url})"
            for r in req.search_context
        ])

    return StreamingResponse(
        ask_ollama_stream(req.question, req.model, context_str),
        media_type="text/event-stream"
    )

# =============================================================================
# CITATIONS — fetch + extract snippet
# =============================================================================
async def fetch_source(url: str, query: Optional[str] = None) -> dict:
    """Fetch URL and extract relevant snippet"""
    try:
        async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
            headers = {
                "User-Agent": "Mozilla/5.0 (compatible; PerplexityBot/1.0)"
            }
            resp = await client.get(url, headers=headers)
            text = resp.text

            # Simple extraction — get first ~500 chars of body text
            # In production you'd use readability-lxml or similar
            snippet = text[:800] if len(text) > 800 else text

            return {
                "url": url,
                "title": url.split("/")[-1][:100],
                "snippet": snippet,
                "status": "ok"
            }
    except Exception as e:
        return {"url": url, "error": str(e), "status": "error"}

@app.post("/api/cite")
async def api_cite(req: CiteRequest):
    result = await fetch_source(req.url, req.query)
    return result

# =============================================================================
# CONVERSATION HISTORY
# =============================================================================
@app.get("/api/conversations")
async def list_conversations():
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    c.execute("SELECT id, title, created_at FROM conversations ORDER BY created_at DESC LIMIT 50")
    rows = c.fetchall()
    conn.close()
    return {"conversations": [dict(r) for r in rows]}

@app.get("/api/conversation/{conv_id}")
async def get_conversation(conv_id: str):
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    c.execute("SELECT * FROM messages WHERE conversation_id=? ORDER BY created_at", (conv_id,))
    rows = c.fetchall()
    conn.close()
    return {"messages": [dict(r) for r in rows]}

# =============================================================================
# HEALTH
# =============================================================================
@app.get("/health")
async def health():
    return {"status": "ok", "time": datetime.now().isoformat()}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
