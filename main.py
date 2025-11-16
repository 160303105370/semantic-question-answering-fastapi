import os
import re
import math
import asyncio
from typing import List, Dict, Any, Optional

import httpx
from fastapi import FastAPI, Query, HTTPException
from pydantic import BaseModel
from datetime import datetime, timezone

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rapidfuzz import process, fuzz
import dateparser

API_BASE = os.getenv("N7_API", "https://november7-730026606190.europe-west1.run.app")
PAGE_SIZE = 100

app = FastAPI(title="November7 QA", version="0.1.0")

# ---- In-memory cache ----
class Message(BaseModel):
    id: str
    user_id: str
    user_name: str
    timestamp: str
    message: str

class MessagesCache:
    def __init__(self):
        self.items: List[Message] = []
        self.tfidf = None
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.user_names: List[str] = []
        self.last_loaded: Optional[datetime] = None

    def as_docs(self) -> List[str]:
        return [f"{m.user_name}: {m.message}" for m in self.items]

CACHE = MessagesCache()

# ---- Utilities ----
async def fetch_all_messages(max_pages: Optional[int] = None, start_skip: int = 0, page_size: int = PAGE_SIZE) -> List[Message]:
    """Fetch messages robustly: tolerate 404/405 beyond the last page and transient upstream errors.
    - Stops on empty page OR non-200 after a small retry.
    - Optional max_pages safety cap.
    """
    url = f"{API_BASE}/messages/"
    out: List[Message] = []
    skip = start_skip
    pages = 0

    async with httpx.AsyncClient(timeout=30) as client:
        while True:
            # Safety cap
            if max_pages is not None and pages >= max_pages:
                break
            try:
                resp = await client.get(url, params={"skip": skip, "limit": page_size})
            except httpx.HTTPError:
                # transient client-side issue; stop gracefully with what we have
                break

            # Handle common upstream behaviors
            if resp.status_code == 200:
                data = resp.json()
                items = data.get("items", [])
                if not items:
                    break
                for it in items:
                    out.append(Message(**it))
                skip += page_size
                pages += 1
                continue

            if resp.status_code in (404, 405):
                # Many paginated APIs return 404/405 when skip passes the end.
                # Treat as end-of-data.
                break

            # Other non-200: retry once
            try:
                retry = await client.get(url, params={"skip": skip, "limit": page_size})
                if retry.status_code == 200:
                    data = retry.json()
                    items = data.get("items", [])
                    if not items:
                        break
                    for it in items:
                        out.append(Message(**it))
                    skip += page_size
                    pages += 1
                    continue
            except httpx.HTTPError:
                pass
            break

    return out

async def ensure_cache_loaded(force: bool = False, max_pages: Optional[int] = None):
    if not CACHE.items or force:
        fetched = await fetch_all_messages(max_pages=max_pages)
        if not fetched:
            return
        CACHE.items = fetched
        CACHE.user_names = sorted(list({m.user_name for m in CACHE.items}))
        docs = CACHE.as_docs()
        CACHE.vectorizer = TfidfVectorizer(ngram_range=(1,2), min_df=2) if len(docs) >= 10 else TfidfVectorizer()
        CACHE.tfidf = CACHE.vectorizer.fit_transform(docs)
        CACHE.last_loaded = datetime.now(timezone.utc)
        if not CACHE.items or force:
            CACHE.items = await fetch_all_messages()
            CACHE.user_names = sorted(list({m.user_name for m in CACHE.items}))
            # Build TF-IDF index over user_name + message
            docs = CACHE.as_docs()
            CACHE.vectorizer = TfidfVectorizer(ngram_range=(1,2), min_df=2)
            if len(docs) < 2:
                # Avoid vectorizer edge cases
                CACHE.vectorizer = TfidfVectorizer()
            CACHE.tfidf = CACHE.vectorizer.fit_transform(docs)
            CACHE.last_loaded = datetime.now(timezone.utc)


def fuzzy_match_user(query: str, choices: List[str]) -> Optional[str]:
    if not choices:
        return None
    match, score, _ = process.extractOne(query, choices, scorer=fuzz.WRatio)
    return match if score >= 80 else None


def top_k_similar(query: str, k: int = 8, user_filter: Optional[str] = None) -> List[int]:
    if CACHE.tfidf is None or CACHE.vectorizer is None:
        return []
    q_vec = CACHE.vectorizer.transform([query])
    sims = cosine_similarity(q_vec, CACHE.tfidf).flatten()
    # Apply user filter
    indices = list(range(len(CACHE.items)))
    if user_filter:
        indices = [i for i, m in enumerate(CACHE.items) if m.user_name == user_filter]
        sims = sims[indices]
    # get top-k
    if len(sims) == 0:
        return []
    top = sorted(range(len(sims)), key=lambda i: sims[i], reverse=True)[:k]
    if user_filter:
        return [indices[i] for i in top]
    return top


def extract_numbers(text: str) -> List[int]:
    return [int(x) for x in re.findall(r"\b\d+\b", text)]


def extract_dates(text: str, ref: Optional[datetime] = None) -> List[str]:
    ref_time = ref or datetime.now(timezone.utc)
    candidates = []
    # naive split to run dateparser on chunks
    for chunk in re.split(r"[.;] |\n|, ", text):
        dt = dateparser.parse(chunk, settings={"RELATIVE_BASE": ref_time, "PREFER_DATES_FROM": "future"})
        if dt:
            candidates.append(dt.isoformat())
    return candidates


def answer_question(q: str) -> str:
    q_lower = q.lower()

    # Try to detect a user by fuzzy matching the longest capitalized bigram from the question
    name_candidates = re.findall(r"([A-Z][a-z]+\s+[A-Z][a-z\-']+)", q)
    user: Optional[str] = None
    for cand in name_candidates:
        m = fuzzy_match_user(cand, CACHE.user_names)
        if m:
            user = m
            break

    # Retrieve top messages (filtered by user if known)
    idxs = top_k_similar(q, k=10, user_filter=user)
    if not idxs:
        return "I couldn't find any relevant messages to answer that."

    hits = [CACHE.items[i] for i in idxs]

    # Heuristic intents
    if any(w in q_lower for w in ["how many", "count", "number of"]):
        # try to find a stable count in user messages
        for m in hits:
            nums = extract_numbers(m.message)
            if nums:
                return f"Closest match: '{m.message}' (by {m.user_name} on {m.timestamp})."  # keeps spec simple
        return "I couldn't find a number in member messages for that."

    if any(w in q_lower for w in ["when", "what date", "which day"]):
        for m in hits:
            dts = extract_dates(m.message)
            if dts:
                return f"Likely date: {dts[0]} (from '{m.message}' by {m.user_name})."
        # fallback: return best snippet
        m0 = hits[0]
        return f"Best match: '{m0.message}' (by {m0.user_name} on {m0.timestamp})."

    if "favorite" in q_lower and ("restaurant" in q_lower or "restaurants" in q_lower):
        # collect restaurant-like proper nouns around reservation keywords
        restaurants = []
        for m in hits:
            if any(k in m.message.lower() for k in ["reserve", "reservation", "book", "table", "dinner"]):
                restaurants.append(m.message)
        if restaurants:
            # Keep it simple: return top 1-2 snippets
            return "; ".join(restaurants[:2])
        else:
            m0 = hits[0]
            return f"Best match: '{m0.message}' (by {m0.user_name} on {m0.timestamp})."

    # Generic fallback: return the most similar snippet
    best = hits[0]
    return f"{best.message} (by {best.user_name} on {best.timestamp})."


# ---- FastAPI models ----
class AskResponse(BaseModel):
    answer: str


# ---- Routes ----
@app.on_event("startup")
async def _startup():
    # Be defensive: cap initial pages to avoid upstream quirks
    try:
        max_pages_env = os.getenv("N7_MAX_PAGES")
        max_pages = int(max_pages_env) if max_pages_env else None
    except ValueError:
        max_pages = None
    try:
        await ensure_cache_loaded(max_pages=max_pages)
    except Exception:
        # Do not crash app on startup; endpoints like /refresh can be used later
        pass

@app.get("/health")
def health():
    return {"status": "ok", "loaded": len(CACHE.items), "last_loaded": CACHE.last_loaded}

@app.post("/refresh")
async def refresh(max_pages: Optional[int] = Query(None, ge=1, description="Optional page cap for reload")):
    await ensure_cache_loaded(force=True, max_pages=max_pages)
    return {"ok": True, "loaded": len(CACHE.items)}

@app.get("/peek")
async def peek(limit: int = Query(5, ge=1, le=50)):
    return {"sample": [CACHE.items[i].dict() for i in range(min(limit, len(CACHE.items)))]}

@app.get("/ask", response_model=AskResponse)
async def ask(q: str = Query(..., description="Natural-language question")):
    if not q or not q.strip():
        raise HTTPException(status_code=400, detail="Provide a non-empty 'q' query parameter.")
    ans = answer_question(q.strip())
    return AskResponse(answer=ans)

