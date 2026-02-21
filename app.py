import os
import json
import time
import uuid
import queue
import threading
import contextlib
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional
from fastapi import FastAPI, HTTPException, status, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse, StreamingResponse
from pydantic import BaseModel, Field
import mimetypes
# Your modules
import crawler  # crawler.py
import productExtraction  # productExtraction.py

# ---------------------- Config ----------------------
BASE_OUT = Path("out")  # base directory for all jobs
BASE_OUT.mkdir(exist_ok=True, parents=True)
app = FastAPI(
    title="Product Crawler & Extractor",
    version="1.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------- .env helpers ----------------------
def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    raw = raw.strip().lower()
    return raw in ("1", "true", "yes", "y", "on")

def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    try:
        return int(raw) if raw is not None else default
    except Exception:
        return default

def now_iso() -> str:
    return datetime.utcnow().isoformat() + "Z"

def gen_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"

def safe_subpath(base: Path, subpath: str) -> Path:
    """Prevent path traversal in /files route."""
    full = (base / subpath).resolve()
    if not str(full).startswith(str(base.resolve())):
        raise PermissionError("Invalid path")
    return full

# ---------------------- Pricing helpers ----------------------
import re
# Robust price pattern:
# - currency symbol or word
# - amount with optional commas
# - optional periodicity hints
PRICE_RE = re.compile(
    r'(?i)\s*(₹|\$|£|€|rs\.?|inr|usd|eur|gbp|aud)\s*'
    r'([0-9]{1,3}(?:[, \s]?[0-9]{3})*(?:\.[0-9]+)?)'
    r'(?:\s*(?:/\bper\b)\s*(month|mo|year|yr|annum|annual))?'
)
CURRENCY_RE = re.compile(r'(?i)\b(USD|AUD|EUR|GBP|INR)\b|[₹$£€]')
PERIOD_RE   = re.compile(r'(?i)\b(monthly|per month|annual|yearly|per year|per annum|p\.?a\.?|pa|mo)\b')
SYM_TO_CODE = {"₹":"INR", "$":"USD", "£":"GBP", "€":"EUR"}
WORD_TO_CODE = {"rs":"INR","inr":"INR","usd":"USD","eur":"EUR","gbp":"GBP","aud":"AUD"}

def _ensure_pricing_fields(container: dict) -> dict:
    """
    Ensure every product has a 'pricing' array and common catalog fields.
    Do not remove existing keys; only add missing ones.
    """
    data = container.get("data") or {}
    items = data.get("items") or []
    for it in items:
        pricing = it.setdefault("pricing", [])
        if not pricing:
            pricing.append({
                "price_type": "recurring",
                "amount": None,
                "currency": None,
                "periodicity": None,
                "effective_start_date": None,
                "effective_end_date": None,
                "billing_unit": "per subscription",
                "tax_included": False,
                "discounts": [],
                "tiers": [],
                "fees": [],
                "notes": None,
            })
        # optional catalog fields
        it.setdefault("sku", None)
        it.setdefault("msrp", None)
        it.setdefault("sale_price", None)
        it.setdefault("price_region", None)
        it.setdefault("price_channel", None)
        it.setdefault("availability", {"in_stock": None, "lead_time_days": None})
    return container

def _extract_pricing_from_pages(job_dir: Path, item_name: str) -> dict:
    """
    Scan .txt pages under job_dir for pricing hints.
    """
    best = {}
    candidates = []
    for p in job_dir.glob("*.txt"):
        txt = p.read_text(encoding="utf-8", errors="ignore")
        lc = txt.lower()
        # Preference scoring (no hard gating)
        score = 0
        nm = (item_name or "").lower().strip()
        if nm:
            if nm in lc:
                score += 2
        # If title line overlaps on first two tokens, boost
        lines = txt.splitlines()
        title = lines[1] if len(lines) > 1 and lines[1].startswith("TITLE:") else ""
        tval = title.split("TITLE:", 1)[1].strip().lower() if "TITLE:" in title else ""
        tokens = [t for t in nm.split() if t]
        if tval and len(tokens) >= 2 and all(t in tval for t in tokens[:2]):
            score += 2
        m = PRICE_RE.search(txt)
        if not m:
            continue
        cur_raw, amt_raw, per_raw = m.group(1), m.group(2), (m.group(3) or "")
        try:
            amt = float(amt_raw.replace(",", "").replace(" ", ""))
        except Exception:
            amt = None
        # Normalize currency
        if cur_raw in SYM_TO_CODE:
            cur = SYM_TO_CODE[cur_raw]
        else:
            cr = cur_raw.lower().strip(".")
            cur = WORD_TO_CODE.get(cr.upper(), WORD_TO_CODE.get(cr, cr.upper()))
        # Periodicity
        per = None
        if per_raw:
            v = per_raw.lower()
            per = "monthly" if v in ("month", "mo") else ("annual" if v in ("year","yr","annum","annual") else None)
        if not per:
            mp = PERIOD_RE.search(lc)
            if mp:
                val = mp.group(1).lower()
                per = "monthly" if ("month" in val or val == "mo") else "annual"
        hints = {}
        if amt is not None: hints["amount"] = amt
        if cur: hints["currency"] = cur
        if per: hints["periodicity"] = per
        candidates.append((score, hints))
    if candidates:
        candidates.sort(key=lambda x: x[0], reverse=True)
        best = candidates[0][1]
    return best

def _populate_pricing_values_from_pages(container: dict, job_dir: Path) -> dict:
    data = container.get("data") or {}
    items = data.get("items") or []
    for it in items:
        name = (it.get("name") or "").strip()
        if not name:
            continue
        pricing = it.get("pricing") or []
        if not pricing:
            continue
        hints = _extract_pricing_from_pages(job_dir, item_name=name)
        if hints:
            entry = pricing[0]
            for k, v in hints.items():
                if entry.get(k) in (None, "", []):
                    entry[k] = v
    return container

# ---------------------- Log capture (QueueTee) ----------------------
class QueueTee:
    """A file-like writer that tees writes to a Queue (for SSE), a file, and keeps an in-memory tail."""
    def __init__(self, q: queue.Queue, file_path: Path, tail_size: int = 200):
        self.q = q
        self.file_path = file_path
        self.tail = deque(maxlen=tail_size)
        self._buffer = ""
        self._lock = threading.Lock()
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = open(self.file_path, "a", encoding="utf-8")

    def write(self, s: str):
        with self._lock:
            self._buffer += s
            while "\n" in self._buffer:
                line, self._buffer = self._buffer.split("\n", 1)
                self._emit_line(line)

    def flush(self):
        with self._lock:
            if self._buffer:
                self._emit_line(self._buffer)
            self._buffer = ""
            self._fp.flush()

    def _emit_line(self, line: str):
        line = line.rstrip("\r")
        ts_line = f"[{datetime.utcnow().strftime('%H:%M:%S')}] {line}"
        self._fp.write(ts_line + "\n")  # file
        self.tail.append(ts_line)       # tail
        try:
            self.q.put_nowait(ts_line)  # SSE queue
        except queue.Full:
            pass

    def close(self):
        try:
            self._fp.close()
        except Exception:
            pass

# ---------------------- Jobs & Registry ----------------------
class CrawlJob:
    def __init__(self, params: Dict[str, Any]):
        self.id = gen_id("c")
        self.params = params
        self.status = "queued"
        self.created_at = now_iso()
        self.started_at: Optional[str] = None
        self.ended_at: Optional[str] = None
        self.output_dir = BASE_OUT / self.id
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logs_q: queue.Queue[str] = queue.Queue(maxsize=10000)
        self.logger = QueueTee(self.logs_q, self.output_dir / "crawl.log")
        self.pages_crawled = 0
        self.error: Optional[str] = None
        self._thread: Optional[threading.Thread] = None
        # cancellation support
        self.cancel_event = threading.Event()
        self.cancelled_at: Optional[str] = None

    def artifacts(self) -> Dict[str, Any]:
        idx = self.output_dir / "index.csv"
        edges = self.output_dir / "edges.csv"
        pages = sorted([p.name for p in self.output_dir.glob("*.txt")])
        return {
            "index_csv": f"/files/{self.id}/index.csv" if idx.exists() else None,
            "edges_csv": f"/files/{self.id}/edges.csv" if edges.exists() else None,
            "pages": [f"/files/{self.id}/{name}" for name in pages],
        }

    def logs_tail(self, n: int = 50):
        return list(self.logger.tail)[-n:]

class ExtractJob:
    def __init__(self, crawl_id: str, params: Dict[str, Any]):
        self.id = gen_id("e")
        self.crawl_id = crawl_id
        self.params = params
        self.status = "queued"
        self.created_at = now_iso()
        self.started_at: Optional[str] = None
        self.ended_at: Optional[str] = None
        self.input_dir = BASE_OUT / crawl_id
        self.logs_q: queue.Queue[str] = queue.Queue(maxsize=10000)
        self.logger = QueueTee(self.logs_q, self.input_dir / "extract.log")
        self.products_count: Optional[int] = None
        self.error: Optional[str] = None
        self._thread: Optional[threading.Thread] = None

    def artifacts(self) -> Dict[str, Any]:
        products = self.input_dir / "products.json"
        per_page = self.input_dir / "per_page_extractions.json"
        return {
            "products_json": f"/files/{self.crawl_id}/products.json" if products.exists() else None,
            "per_page_json": f"/files/{self.crawl_id}/per_page_extractions.json" if per_page.exists() else None,
        }

    def logs_tail(self, n: int = 50):
        return list(self.logger.tail)[-n:]

class Registry:
    def __init__(self):
        self._lock = threading.Lock()
        self.crawls: Dict[str, CrawlJob] = {}
        self.extracts: Dict[str, ExtractJob] = {}

    def add_crawl(self, job: CrawlJob):
        with self._lock:
            self.crawls[job.id] = job

    def add_extract(self, job: ExtractJob):
        with self._lock:
            self.extracts[job.id] = job

    def get_crawl(self, jid: str) -> Optional[CrawlJob]:
        with self._lock:
            return self.crawls.get(jid)

    def get_extract(self, jid: str) -> Optional[ExtractJob]:
        with self._lock:
            return self.extracts.get(jid)

REG = Registry()

# ---------------------- .env defaults for EXTRACT ----------------------
ENV_EXTRACT_INFER = _env_bool("EXTRACT_INFER_PRICING_FROM_PAGES", True)
ENV_EXTRACT_MAXCH = _env_int("EXTRACT_MAX_CHARS", 8000)
ENV_EXTRACT_OVERLAP = _env_int("EXTRACT_OVERLAP", 500)
ENV_EXTRACT_PPDUMP = _env_bool("EXTRACT_PER_PAGE_DUMP", False)

# ---------------------- Worker functions ----------------------
def _count_pages_in_index(index_csv: Path) -> int:
    try:
        if not index_csv.exists():
            return 0
        with open(index_csv, "r", encoding="utf-8", errors="ignore") as f:
            return max(0, sum(1 for _ in f) - 1)  # minus header
    except Exception:
        return 0

def run_crawl_worker(job: CrawlJob):
    job.status = "running"
    job.started_at = now_iso()
    job.logger.write(f"Start crawl {job.id} → {job.output_dir}\n")
    job.logger.write(
        "Params: "
        f"seed_url={job.params.get('seed_url')} "
        f"depth={job.params.get('depth', 1)} "
        f"same_domain_only={job.params.get('same_domain_only', True)} "
        f"max_pages={job.params.get('max_pages', 100)} "
        f"delay={job.params.get('delay', 1.0)} "
        f"headless={job.params.get('headless', True)} "
        f"strategy={job.params.get('strategy')} "
        f"focus_link_index={job.params.get('focus_link_index')} "
        f"focus_link_url={job.params.get('focus_link_url')}\n"
    )
    job.logger.flush()

    pages_counter_stop = threading.Event()
    def _pages_counter():
        while not pages_counter_stop.is_set():
            try:
                job.pages_crawled = _count_pages_in_index(job.output_dir / "index.csv")
            except Exception:
                pass
            time.sleep(2.0)

    counter_thread = threading.Thread(target=_pages_counter, daemon=True)
    counter_thread.start()

    try:
        with contextlib.redirect_stdout(job.logger), contextlib.redirect_stderr(job.logger):
            crawler.run_crawler(
                seed_url=job.params["seed_url"],
                output_dir=str(job.output_dir),
                depth=int(job.params.get("depth", 1)),
                same_domain_only=bool(job.params.get("same_domain_only", True)),
                max_pages=int(job.params.get("max_pages", 100)),
                delay=float(job.params.get("delay", 1.0)),
                headless=bool(job.params.get("headless", True)),
                debug=bool(job.params.get("debug", False)),
                quiet=False,
                user_data_dir=job.params.get("user_data_dir"),
                stop_event=job.cancel_event,
                strategy=str(job.params.get("strategy")) if job.params.get("strategy") is not None else None,
                focus_link_index=job.params.get("focus_link_index"),
                focus_link_url=job.params.get("focus_link_url"),
            )
    except Exception as e:
        job.status = "failed"
        job.error = f"{type(e).__name__}: {e}"
        job.logger.write(f"ERROR: {job.error}\n")
    finally:
        pages_counter_stop.set()
        counter_thread.join(timeout=2.0)
        job.pages_crawled = _count_pages_in_index(job.output_dir / "index.csv")
        job.ended_at = now_iso()
        if job.cancel_event.is_set() and job.status != "failed":
            job.status = "cancelled"
            job.cancelled_at = job.ended_at
            job.logger.write("⏹️ Cancelled by user request\n")
        elif job.status != "failed":
            job.status = "succeeded"
            job.logger.write(f"Done crawl {job.id} (status={job.status}, pages={job.pages_crawled})\n")
        job.logger.flush()
        job.logger.close()

def run_extract_worker(job: ExtractJob):
    job.status = "running"
    job.started_at = now_iso()
    job.logger.write(f"Start extract {job.id} for crawl={job.crawl_id} from {job.input_dir}\n")
    job.logger.flush()
    try:
        if not job.input_dir.exists():
            raise FileNotFoundError(f"Input dir missing: {job.input_dir}")

        per_page_dump = bool(job.params.get("per_page_dump")) if job.params.get("per_page_dump") is not None else ENV_EXTRACT_PPDUMP
        max_chars     = int(job.params.get("max_chars"))         if job.params.get("max_chars") is not None else ENV_EXTRACT_MAXCH
        overlap       = int(job.params.get("overlap"))           if job.params.get("overlap") is not None else ENV_EXTRACT_OVERLAP
        infer_price   = bool(job.params.get("infer_pricing_from_pages")) if job.params.get("infer_pricing_from_pages") is not None else ENV_EXTRACT_INFER

        job.logger.write(
            f"Extractor params → per_page_dump={per_page_dump} max_chars={max_chars} overlap={overlap} infer_pricing_from_pages={infer_price}\n"
        )
        job.logger.flush()

        with contextlib.redirect_stdout(job.logger), contextlib.redirect_stderr(job.logger):
            productExtraction.run(
                per_page_dump=per_page_dump,
                max_chars=max_chars,
                overlap=overlap,
                input_dir=str(job.input_dir),
            )
            
            products_path = job.input_dir / "products.json"
            if products_path.exists():
                try:
                    container = json.loads(products_path.read_text(encoding="utf-8"))
                    before = json.dumps(container, sort_keys=True)
                    container = _ensure_pricing_fields(container)
                    
                    if infer_price:
                        data = container.get("data", {}) or {}
                        items = data.get("items", []) or []
                        needs_infer = False
                        for it in items:
                            pr = (it.get("pricing") or [])
                            if pr and (pr[0].get("amount") in (None, "") or pr[0].get("currency") in (None, "")):
                                needs_infer = True
                                break
                        if needs_infer:
                            container = _populate_pricing_values_from_pages(container, job.input_dir)
                    
                    after = json.dumps(container, sort_keys=True)
                    if before != after:
                        products_path.write_text(json.dumps(container, ensure_ascii=False, indent=2), encoding="utf-8")
                        job.logger.write("🔧 Normalized/inferred pricing fields into products.json\n")
                    else:
                        job.logger.write("ℹ️ Pricing normalization found nothing to change\n")
                except Exception as e:
                    job.logger.write(f"⚠️ Pricing enrichment failed: {e}\n")

            if products_path.exists():
                try:
                    data = json.loads(products_path.read_text(encoding="utf-8"))
                    items = (data or {}).get("data", {}).get("items", [])
                    job.products_count = len(items) if isinstance(items, list) else 0
                except Exception:
                    job.products_count = None
    except Exception as e:
        job.status = "failed"
        job.error = f"{type(e).__name__}: {e}"
        job.logger.write(f"ERROR: {job.error}\n")
    finally:
        job.ended_at = now_iso()
        if job.status != "failed":
            job.status = "succeeded"
            job.logger.write(f"✅ Successfully extracted (products={job.products_count})\n")
        job.logger.write(f"Done extract {job.id} (status={job.status}, products={job.products_count})\n")
        job.logger.flush()
        job.logger.close()

# ---------------------- SSE stream generator ----------------------
def sse_stream(q: queue.Queue):
    yield ": connected\n\n"
    while True:
        try:
            line = q.get(timeout=10.0)
            yield f"data: {line}\n\n"
        except queue.Empty:
            yield ": keep-alive\n\n"

# ---------------------- Schemas ----------------------
class CrawlRequest(BaseModel):
    seed_url: str = Field(..., description="Seed URL to start crawling from")
    depth: int = 1
    same_domain_only: bool = True
    max_pages: int = 100
    delay: float = 1.0
    headless: bool = True
    debug: bool = False
    user_data_dir: Optional[str] = None
    strategy: Optional[str] = Field(default=None, description='Traversal mode: "dfs" or "bfs"')
    focus_link_index: Optional[int] = Field(default=None, description="0-based index of the seed link to crawl exclusively")
    focus_link_url: Optional[str] = Field(default=None, description="Exact or substring match of the seed link to crawl exclusively")

class CrawlCreateResponse(BaseModel):
    crawl_id: str
    status: str = "queued"

class ExtractRequest(BaseModel):
    crawl_id: str
    per_page_dump: Optional[bool] = None
    max_chars: Optional[int] = None
    overlap: Optional[int] = None
    infer_pricing_from_pages: Optional[bool] = None

class ExtractCreateResponse(BaseModel):
    extract_id: str
    status: str = "queued"
    crawl_id: str

# ---------------------- Routes ----------------------
@app.get("/")
def home():
    index_path = Path("index.html")
    if not index_path.exists():
        return JSONResponse({"message": "index.html not found at project root"}, status_code=404)
    return FileResponse(index_path)

@app.get("/health")
def health():
    return {"status": "ok", "time": now_iso()}

@app.post("/crawl", response_model=CrawlCreateResponse, status_code=status.HTTP_202_ACCEPTED)
def create_crawl(payload: CrawlRequest):
    params = payload.model_dump()
    job = CrawlJob(params=params)
    REG.add_crawl(job)
    t = threading.Thread(target=run_crawl_worker, args=(job,), daemon=True)
    job._thread = t
    t.start()
    return {"crawl_id": job.id, "status": "queued"}

@app.get("/crawl/{crawl_id}")
def get_crawl(crawl_id: str):
    job = REG.get_crawl(crawl_id)
    if not job:
        raise HTTPException(status_code=404, detail="crawl not found")
    return {
        "crawl_id": job.id,
        "status": job.status,
        "created_at": job.created_at,
        "started_at": job.started_at,
        "ended_at": job.ended_at,
        "params": job.params,
        "pages_crawled": job.pages_crawled,
        "output_dir": str(job.output_dir),
        "artifacts": job.artifacts(),
        "logs_tail": job.logs_tail(50),
    }

@app.get("/crawl/{crawl_id}/logs")
def crawl_logs(crawl_id: str):
    job = REG.get_crawl(crawl_id)
    if not job:
        raise HTTPException(status_code=404, detail="crawl not found")
    headers = {
        "Cache-Control": "no-cache, no-transform",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
    }
    return StreamingResponse(sse_stream(job.logs_q), media_type="text/event-stream", headers=headers)

@app.post("/extract", response_model=ExtractCreateResponse, status_code=status.HTTP_202_ACCEPTED)
def create_extract(payload: ExtractRequest):
    crawl_id = payload.crawl_id
    crawl = REG.get_crawl(crawl_id)
    base = BASE_OUT / crawl_id
    if crawl is None and not base.exists():
        raise HTTPException(status_code=404, detail="crawl not found")
    job = ExtractJob(crawl_id=crawl_id, params=payload.model_dump())
    REG.add_extract(job)
    t = threading.Thread(target=run_extract_worker, args=(job,), daemon=True)
    job._thread = t
    t.start()
    return {"extract_id": job.id, "status": "queued", "crawl_id": crawl_id}

@app.get("/extract/{extract_id}")
def get_extract(extract_id: str):
    job = REG.get_extract(extract_id)
    if not job:
        raise HTTPException(status_code=404, detail="extract not found")
    return {
        "extract_id": job.id,
        "crawl_id": job.crawl_id,
        "status": job.status,
        "created_at": job.created_at,
        "started_at": job.started_at,
        "ended_at": job.ended_at,
        "params": job.params,
        "products_count": job.products_count,
        "artifacts": job.artifacts(),
        "logs_tail": job.logs_tail(50),
    }

@app.get("/files/{crawl_id}/{subpath:path}")
def get_file(crawl_id: str, subpath: str, download: bool = False):
    base = BASE_OUT / crawl_id
    if not base.exists():
        raise HTTPException(status_code=404, detail="crawl not found")
    try:
        full = safe_subpath(base, subpath)
    except PermissionError:
        raise HTTPException(status_code=400, detail="invalid path")
    if not full.exists():
        raise HTTPException(status_code=404, detail="file not found")
    media_type, _ = mimetypes.guess_type(str(full))
    if download:
        return FileResponse(full, media_type=media_type or "application/octet-stream", filename=full.name)
    return FileResponse(full, media_type=media_type or "application/octet-stream")

@app.get("/files/{crawl_id}")
def list_files(
    crawl_id: str,
    exts: str = Query("csv,json", description="Comma-separated list of extensions to include (no dots)"),
    recursive: bool = True,
):
    base = BASE_OUT / crawl_id
    if not base.exists():
        raise HTTPException(status_code=404, detail="crawl not found")
    allowed = {e.strip().lower().lstrip(".") for e in exts.split(",") if e.strip()}
    results = []
    iterator = base.rglob("*") if recursive else base.glob("*")
    for p in iterator:
        if not p.is_file():
            continue
        ext = p.suffix.lower().lstrip(".")
        if ext not in allowed:
            continue
        rel = p.relative_to(base).as_posix()
        st = p.stat()
        results.append({
            "name": p.name,
            "relpath": rel,
            "size_bytes": st.st_size,
            "modified_utc": datetime.utcfromtimestamp(st.st_mtime).isoformat() + "Z",
            "url": f"/files/{crawl_id}/{rel}",
            "download_url": f"/files/{crawl_id}/{rel}?download=1",
            "ext": ext,
        })
    results.sort(key=lambda x: (x["ext"], x["name"].lower()))
    return {"crawl_id": crawl_id, "count": len(results), "files": results}

@app.post("/crawl/{crawl_id}/stop")
def stop_crawl(crawl_id: str):
    job = REG.get_crawl(crawl_id)
    if not job:
        raise HTTPException(status_code=404, detail="crawl not found")
    if job.status in ("succeeded", "failed", "cancelled"):
        return {"crawl_id": job.id, "status": job.status, "message": "crawl already finished"}
    job.logger.write("Stop requested…\n")
    job.logger.flush()
    job.cancel_event.set()