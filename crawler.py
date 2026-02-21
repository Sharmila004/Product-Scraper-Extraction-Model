"""
crawler.py — Robust hybrid crawler with adaptive delay scaling
Features:
• Driver pool with recycling (Selenium) for long runs
• Retries with exponential backoff for dynamic fetch
• Adaptive delays: back off on errors/rate-limits, decay on success
• Scrolling + explicit waits for JS-heavy pages
• Hybrid static (aiohttp) + dynamic (Selenium)
• Parallel execution
• Structured logs (human + JSON)
• Preserves run_crawler(...) signature and index.csv + edges.csv outputs
# === PATCH SUMMARY (visit_no + DFS parallel) ===
# 1) visit_no counter (your existing change retained)
# 2) NEW: Allow multiple drivers in DFS:
#    - Env: CRAWLER_DFS_WORKERS (default 1)
#    - Optional run_crawler(dfs_workers=...) override
#    - If user_data_dir is provided → still 1 driver (safety)
#    - DFS batch_cap = worker_count to enable parallel DFS
"""
import asyncio
import aiohttp
import csv
import os
import re
import time
import json
import random
import shutil
import tempfile
from contextlib import suppress
from datetime import datetime
from urllib.parse import urlparse, urljoin, urldefrag
from concurrent.futures import ThreadPoolExecutor, as_completed
from signal import signal, SIGINT
from typing import Optional
from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.common.exceptions import WebDriverException, TimeoutException
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
import threading
import hashlib

# ---- Config ----
QUIET = False
MAX_WORKERS = 10  # Selenium driver pool size
MAX_FAILURES = 3  # recycle driver after this many failures
PAGES_BEFORE_RECYCLE = 40  # recycle driver after this usage count
STATIC_TIMEOUT = 30  # aiohttp GET seconds
DYN_PAGELOAD_TIMEOUT = 45  # Selenium page load timeout
WAIT_READY_TIMEOUT = 40  # readyState wait
DELAY_MIN = 0.5  # base sleep min
DELAY_MAX = 2.0  # base sleep max
SAFE = re.compile(r"[^a-zA-Z0-9._\-]+")
RATE_LIMIT_STATUSES = {429, 403, 503}  # treat as soft-ban / rate-limit hints

# Adaptive delay constants (tunable via env)
ADAPTIVE_MIN = float(os.getenv("CRAWLER_ADAPTIVE_MIN", "1.0"))
ADAPTIVE_MAX = float(os.getenv("CRAWLER_ADAPTIVE_MAX", "8.0"))
ADAPTIVE_DECAY = float(os.getenv("CRAWLER_ADAPTIVE_DECAY", "0.9"))  # success → factor *= 0.9
ADAPTIVE_BOOST = float(os.getenv("CRAWLER_ADAPTIVE_BOOST", "1.5"))  # error → factor *= 1.5

# NEW: allow multiple drivers in DFS via env (default 1 = strict DFS)
DFS_WORKERS_DEFAULT = int(os.getenv("CRAWLER_DFS_WORKERS", "8"))

# Hard cap for per-attempt Selenium work (prevents hangs on a single page)
PER_ATTEMPT_BUDGET_S = int(os.getenv("CRAWLER_PER_PAGE_TIMEOUT",
                                     os.getenv("CRAWLER_PER_ATTEMPT_BUDGET_S", "75")))

# Optional: if no pages saved for this window, recycle the entire pool (0 = disabled)
CRAWLER_STALL_THRESHOLD = int(os.getenv("CRAWLER_STALL_THRESHOLD", "0"))

# Page load strategy: "eager" (default) or "none"
PAGELOAD_STRATEGY = os.getenv("CRAWLER_PAGELOAD_STRATEGY", "eager").strip().lower()

# Optional CSS selectors to wait for (comma-separated)
CSS_WAIT = [s.strip() for s in os.getenv("CRAWLER_CSS_WAIT", "body").split(",") if s.strip()]

# === NEW (pricing) === Price scraping CSS selectors (configurable via env)
PRICE_SELECTORS = [s.strip() for s in os.getenv(
    "CRAWLER_PRICE_SELECTORS",
    ".price,[class*=price],.tariff,.cost,.plan-price,.monthly-cost,.package-price,"
    ".bundle-price,.price__amount,.pricing__amount,.amount,.fee,.rate"
).split(",") if s.strip()]

# === Traversal strategy & focus-one-link (env defaults) ===
ENV_CRAWL_STRATEGY = os.getenv(
    "CRAWL_STRATEGY",
    os.getenv("CRAWLER_STRATEGY", "bfs")
).strip().lower()

ENV_FOCUS_LINK_INDEX = os.getenv("FOCUS_LINK_INDEX")
try:
    ENV_FOCUS_LINK_INDEX = int(ENV_FOCUS_LINK_INDEX) if ENV_FOCUS_LINK_INDEX not in (None, "") else None
except Exception:
    ENV_FOCUS_LINK_INDEX = None

ENV_FOCUS_LINK_URL = os.getenv("FOCUS_LINK_URL")  # exact or substring

from urllib.parse import urlunparse

def _normalize_for_focus(u: str) -> str:
    """Normalize a URL for focus matching: drop fragment/query; lower scheme/host; normalize trailing slash."""
    if not u:
        return ""
    p = urlparse(u)
    p = p._replace(query="", fragment="")
    scheme = (p.scheme or "").lower()
    netloc = (p.netloc or "").lower()
    path = p.path or "/"
    if not path.endswith("/") and "." not in path.split("/")[-1]:
        path = path + "/"
    return urlunparse((scheme, netloc, path, "", "", ""))

# ---- Logging ----
def log(*a, level="INFO", event=None, **kv):
    if QUIET and level not in ("ERROR", "FATAL"):
        return
    badge = {
        "START": "🚀", "FETCH": "🌐", "DYN": "⚙️", "SAVE": "✅", "SKIP": "⏭️",
        "WARN": "⚠️", "ERROR": "❌", "DONE": "🏁", "RATE": "🕒"
    }.get(event or level, "•")
    ts = datetime.utcnow().strftime("%H:%M:%S")
    head = f"[{ts}] {badge} [{event or level}]"
    text = " ".join(str(x) for x in a) if a else ""
    details = " ".join([f"{k}={repr(v)}" for k, v in kv.items()]) if kv else ""
    line = f"{head} {text} {details}".rstrip()
    print(line, flush=True)
    try:
        payload = {"ts": datetime.utcnow().isoformat() + "Z", "level": level, "event": event or level}
        for k, v in kv.items():
            payload[k] = v
        if a:
            payload["msg"] = " ".join(str(x) for x in a)
        print(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), flush=True)
    except Exception:
        pass

# ---- Utilities ----
def slugify(value: str, fallback: str = "page") -> str:
    value = (value or "").strip().lower()
    if not value: value = fallback
    value = SAFE.sub("-", value)
    return re.sub(r"-{2,}", "-", value).strip("-") or fallback

def short_name(url: str, counter: int) -> str:
    """Windows-safe basename like 'p_12_a1b2c3d4' using 8-char SHA1 hash."""
    h8 = hashlib.sha1(url.encode("utf-8")).hexdigest()[:8]
    return f"p_{counter}_{h8}"

def is_http_url(url: str) -> bool:
    try:
        return urlparse(url).scheme in ("http", "https")
    except Exception:
        return False

def same_domain(a: str, b: str) -> bool:
    with suppress(Exception):
        return urlparse(a).netloc.lower() == urlparse(b).netloc.lower()
    return False

def absolutize(href: str, base_url: str) -> str:
    if not href: return ""
    href, _ = urldefrag(href)
    return urljoin(base_url, href)

def save_text(output_dir: str, basename: str, text: str) -> str:
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"{basename}.txt")
    i = 2
    while os.path.exists(path):
        path = os.path.join(output_dir, f"{basename}-{i}.txt")
        i += 1
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path

# === NEW (pricing) === sidecar meta writer
def _write_page_meta(output_dir: str, base_name: str, final_url: str, title: str, prices: list):
    """
    Writes out/<crawl_id>/<base_name>.meta.json with price hits.
    """
    meta = {
        "final_url": final_url,
        "title": title,
        "prices": prices or [],
        "ts_utc": datetime.utcnow().isoformat() + "Z",
        "source": "crawler",
    }
    meta_path = os.path.join(output_dir, f"{base_name}.meta.json")
    try:
        with open(meta_path, "w", encoding="utf-8") as fp:
            json.dump(meta, fp, ensure_ascii=False, indent=2)
        log("meta-saved", event="SAVE", file=meta_path, prices=len(prices))
    except Exception as e:
        log(f"[meta] Failed to write: {meta_path} → {e}", level="ERROR")

# ---- Adaptive delay ----
class AdaptiveDelay:
    """Multiplicative delay factor ∈ [ADAPTIVE_MIN, ADAPTIVE_MAX]."""
    def __init__(self, start_factor: float = 1.0):
        self.factor = max(ADAPTIVE_MIN, min(ADAPTIVE_MAX, start_factor))
    def success(self):
        self.factor = max(ADAPTIVE_MIN, self.factor * ADAPTIVE_DECAY)
    def backoff(self):
        self.factor = min(ADAPTIVE_MAX, self.factor * ADAPTIVE_BOOST)
    def jitter(self, base_min: float = DELAY_MIN, base_max: float = DELAY_MAX) -> float:
        return random.uniform(base_min, base_max) * self.factor

# ---- Static Fetch ----
def _extract_visible_bs(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    return soup.get_text(separator="\n", strip=True)

def _extract_links_bs(html: str, base_url: str):
    soup = BeautifulSoup(html, "html.parser")
    out, seen = [], set()
    for a in soup.find_all("a", href=True):
        href_abs = absolutize(a["href"], base_url)
        if is_http_url(href_abs) and href_abs not in seen:
            seen.add(href_abs)
            out.append((a.get_text(strip=True), href_abs))
    return out

async def _is_dynamic_page(html: str) -> bool:
    soup = BeautifulSoup(html or "", "html.parser")
    body = soup.body
    if not body or not body.get_text(strip=True):
        return True
    if soup.find("script"):
        return True
    return False

async def fetch_static(session: aiohttp.ClientSession, url: str):
    """
    Returns either:
    - dict {final_url,title,text,links,html} # <-- html added
    - dict {"__rate_limited__": True, "status": <status>} if 429/403/503
    - None (fallback to dynamic)
    """
    try:
        async with session.get(url, timeout=STATIC_TIMEOUT) as resp:
            status = resp.status
            html = await resp.text()
            if status in RATE_LIMIT_STATUSES:
                log("rate/ban hinted by static", event="RATE", url=url, status=status)
                return {"__rate_limited__": True, "status": status}
            if not html.strip():
                return None
            if await _is_dynamic_page(html):
                return None
            text = _extract_visible_bs(html)
            soup = BeautifulSoup(html, "html.parser")
            title = soup.title.get_text(strip=True) if soup.title else ""
            links = _extract_links_bs(html, url)
            # === NEW (pricing) === include html for static price scraping
            return {"final_url": url, "title": title, "text": text, "links": links, "html": html}
    except Exception as e:
        log(f"[static] Failed: {url} → {e}", level="ERROR")
        return None

# ---- Selenium Setup ----
def _build_options(headless: bool) -> Options:
    o = Options()
    if headless:
        o.add_argument("--headless=new")
    o.add_argument("--disable-gpu")
    o.add_argument("--no-sandbox")
    o.add_argument("--disable-dev-shm-usage")
    o.add_argument("--window-size=1920,1080")
    # Use env-provided strategy
    o.page_load_strategy = "none" if PAGELOAD_STRATEGY == "none" else "eager"
    return o

def start_driver(headless: bool = True, user_data_dir: Optional[str] = None):
    temp_profile_dir = tempfile.mkdtemp(prefix="selenium-profile-")
    service = Service()
    options = _build_options(headless)
    options.add_argument(f"--user-data-dir={user_data_dir or temp_profile_dir}")
    # Hardening & stability
    options.add_argument("--disable-blink-features=AutomationControlled")
    options.add_argument("--disable-extensions")
    options.add_argument("--disable-features=IsolateOrigins,site-per-process")
    options.add_argument("--no-first-run")
    options.add_argument("--dns-prefetch-disable")
    driver = webdriver.Chrome(service=service, options=options)
    driver.set_page_load_timeout(DYN_PAGELOAD_TIMEOUT)
    driver.set_script_timeout(30)  # prevent long-running JS hangs
    return driver, temp_profile_dir

def wait_page_ready(driver, timeout=WAIT_READY_TIMEOUT):
    WebDriverWait(driver, timeout).until(
        lambda d: d.execute_script("return document.readyState") in ("interactive", "complete")
    )
    WebDriverWait(driver, timeout).until(EC.presence_of_element_located((By.TAG_NAME, "body")))

def wait_network_quiet(driver, quiet_s=2.0, max_wait_s=15.0):
    try:
        driver.execute_script("performance.clearResourceTimings && performance.clearResourceTimings()")
    except Exception:
        pass
    import time as _t
    start = _t.time()
    last_change = start
    try:
        last_len = driver.execute_script(
            "return (performance.getEntriesByType('resource')||[]).length"
        ) or 0
    except Exception:
        last_len = 0
    while _t.time() - start < max_wait_s:
        _t.sleep(0.25)
        try:
            cur_len = driver.execute_script(
                "return (performance.getEntriesByType('resource')||[]).length"
            ) or 0
        except Exception:
            cur_len = last_len
        if cur_len != last_len:
            last_len = cur_len
            last_change = _t.time()
        if _t.time() - last_change >= quiet_s:
            return True
    return False

def _extract_visible_text(driver):
    driver.execute_script("""
    for (let tag of ['script','style','noscript']) {
      document.querySelectorAll(tag).forEach(e => e.remove());
    }
    """)
    body = driver.find_element(By.TAG_NAME, "body")
    return (body.text or "").strip()

def _collect_links(driver):
    base_url = driver.current_url
    out, seen = [], set()
    for a in driver.find_elements(By.XPATH, "//a[@href]"):
        with suppress(Exception):
            text = (a.text or "").strip()
            href_abs = absolutize(a.get_attribute("href") or "", base_url)
            if is_http_url(href_abs) and href_abs not in seen:
                seen.add(href_abs)
                out.append((text, href_abs))
    return out

# === NEW (pricing) — STRICT: currency + monthly required ===
def _extract_prices_dynamic(driver) -> list:
    """Return a list of {text, selector} for visible price-like elements (dynamic DOM),
    but only when text contains a currency (symbol or word) AND a monthly hint."""
    items = []
    for sel in PRICE_SELECTORS:
        try:
            elems = driver.find_elements(By.CSS_SELECTOR, sel)
            for e in elems:
                try:
                    txt = (e.text or "").strip()
                    if not txt:
                        continue
                    s = txt.lower()
                    has_cur = any(sym in s for sym in ["£","$","€","₹"]) or any(w in s for w in ["gbp","usd","eur","inr","rs"])
                    has_per = any(x in s for x in ["per month","/month","/mo","monthly"])
                    if has_cur and has_per:
                        items.append({"text": txt, "selector": sel})
                except Exception:
                    continue
        except Exception:
            continue
    seen, out = set(), []
    for it in items:
        key = (it["text"], it["selector"])
        if key not in seen:
            seen.add(key)
            out.append(it)
    return out

def _extract_prices_static(html: str) -> list:
    """Collect price-like element texts via BeautifulSoup from static HTML,
    but only when text contains a currency (symbol or word) AND a monthly hint."""
    try:
        soup = BeautifulSoup(html or "", "html.parser")
    except Exception:
        return []
    items = []
    for sel in PRICE_SELECTORS:
        try:
            for el in soup.select(sel):
                txt = (el.get_text(strip=True) or "").strip()
                if not txt:
                    continue
                s = txt.lower()
                has_cur = any(sym in s for sym in ["£","$","€","₹"]) or any(w in s for w in ["gbp","usd","eur","inr","rs"])
                has_per = any(x in s for x in ["per month","/month","/mo","monthly"])
                if has_cur and has_per:
                    items.append({"text": txt, "selector": sel})
        except Exception:
            continue
    seen, out = set(), []
    for it in items:
        key = (it["text"], it["selector"])
        if key not in seen:
            seen.add(key)
            out.append(it)
    return out

def fetch_dynamic_with_retries(driver, url, attempts=3, delay_factor: float = 1.0):
    for attempt in range(attempts):
        start_t = time.time()
        try:
            driver.get(url)
            wait_page_ready(driver)
            # Progressive scrolling with budget guard
            last_height = driver.execute_script("return document.body.scrollHeight")
            for _ in range(10):
                if time.time() - start_t > PER_ATTEMPT_BUDGET_S * delay_factor:
                    raise TimeoutException("Per-attempt budget exceeded")
                driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
                time.sleep(random.uniform(2, 4) * delay_factor)
                new_height = driver.execute_script("return document.body.scrollHeight")
                if new_height == last_height:
                    break
                last_height = new_height
            WebDriverWait(driver, int(15 * delay_factor)).until(
                EC.presence_of_element_located((By.CSS_SELECTOR, "body"))
            )
            # Wait for any CSS_WAIT selectors, best effort
            if CSS_WAIT:
                try:
                    WebDriverWait(driver, int(12 * delay_factor)).until(
                        lambda d: any(
                            d.execute_script("return !!document.querySelector(arguments[0]);", sel)
                            for sel in CSS_WAIT
                        )
                    )
                except Exception:
                    pass
            try:
                wait_network_quiet(driver, quiet_s=2.0 * delay_factor, max_wait_s=15.0 * delay_factor)
            except Exception:
                pass
            time.sleep(random.uniform(1.5, 3.5) * delay_factor)
            title = (driver.title or "").strip()
            text = _extract_visible_text(driver)
            links = _collect_links(driver)
            return {"final_url": driver.current_url, "title": title, "text": text, "links": links}
        except (TimeoutException, WebDriverException) as e:
            sleep_s = min(30, (2 ** attempt) + random.random())
            log(f"[dynamic] Retry {attempt+1}/{attempts}: {url} → {e}", level="ERROR")
            time.sleep(sleep_s * delay_factor)
        except Exception as e:
            log(f"[dynamic] Error: {url} → {e}", level="ERROR")
            time.sleep((1 + random.random()) * delay_factor)
    return None

# ---- Main Runner ----
def run_crawler(
    seed_url: str,
    output_dir: str,
    depth: int = 1,
    same_domain_only: bool = True,
    max_pages: int = 100,
    delay: float = 1.0,
    headless: bool = True,
    debug: bool = False,
    quiet: bool = False,
    user_data_dir: Optional[str] = None,
    stop_event: Optional[threading.Event] = None,  # external cancel signal
    # traversal mode & focus-one-link controls
    strategy: str = None,  # "dfs" or "bfs"; env default if None
    focus_link_index: Optional[int] = None,  # pick N-th link (0-based) from seed
    focus_link_url: Optional[str] = None,  # or pick by URL/substring
    # NEW: optionally override DFS worker count per call (None → env default)
    dfs_workers: Optional[int] = None,
):
    """
    Robust hybrid crawler:
    • Tries fast static fetch first (aiohttp + BeautifulSoup),
    • Falls back to dynamic fetch (Selenium) with retries, scrolling & waits,
    • Writes index.csv, edges.csv, and per-page text files under output_dir,
    • Adaptive delays/backoff to be polite on errors & rate-limits,
    • Honors external stop_event and SIGINT to cancel gracefully.
    """
    global QUIET
    QUIET = quiet
    # Resolve strategy & focus from env if not provided
    strategy = (strategy or ENV_CRAWL_STRATEGY or "bfs").strip().lower()
    dfs_mode = (strategy == "dfs")
    if focus_link_index is None:
        focus_link_index = ENV_FOCUS_LINK_INDEX
    if not focus_link_url:
        focus_link_url = ENV_FOCUS_LINK_URL
    log("crawler start (robust hybrid + driver pool + adaptive)",
        event="START", seed=seed_url, depth=depth, max_pages=max_pages,
        strategy=strategy, focus_index=focus_link_index, focus_url=focus_link_url)
    os.makedirs(output_dir, exist_ok=True)
    idx_path = os.path.join(output_dir, "index.csv")
    edges_path = os.path.join(output_dir, "edges.csv")
    visited = set()
    queue = [(seed_url, 0)]
    visit_no = 0  # visit counter
    pages_crawled = 0
    seed_host = urlparse(seed_url).netloc
    # Open writers for index & edges
    idx_file = open(idx_path, "w", newline="", encoding="utf-8")
    edge_file = open(edges_path, "w", newline="", encoding="utf-8")
    idx_writer = csv.writer(idx_file)
    edge_writer = csv.writer(edge_file)
    # Header with visit_no first
    idx_writer.writerow([
        "visit_no", "timestamp", "depth", "source_url", "final_url",
        "saved_as", "title", "chars", "num_outgoing_links"
    ])
    edge_writer.writerow(["timestamp", "from_url", "to_url", "depth_from", "anchor_text"])
    idx_file.flush(); edge_file.flush()
    # Internal stop flag for SIGINT, plus external stop_event
    stop_flag = {"flag": False}
    def _sigint_handler(_sig, _frm):
        stop_flag["flag"] = True
        log("Received interrupt. Will stop after current batch…", level="ERROR", event="WARN")
    with suppress(Exception):
        signal(SIGINT, _sigint_handler)
    def should_stop() -> bool:
        """Check both internal SIGINT flag and external stop_event."""
        return stop_flag["flag"] or (stop_event.is_set() if stop_event else False)
    
    # Adaptive delay starts at 'delay'
    adaptive = AdaptiveDelay(start_factor=max(ADAPTIVE_MIN, float(delay)))
    # Build Selenium driver pool (DFS can be >1 unless a persistent profile is used)
    driver_pool = []
    if dfs_mode:
        # If a persistent Chrome profile is provided, keep 1 driver for safety
        if user_data_dir is not None and str(user_data_dir).strip() != "":
            worker_count = 1
        else:
            # Take per-call override else env default
            desired = dfs_workers if dfs_workers is not None else DFS_WORKERS_DEFAULT
            worker_count = max(1, int(desired))
    else:
        # BFS: multiple only if no persistent profile
        worker_count = MAX_WORKERS if (user_data_dir is None or str(user_data_dir).strip() == "") else 1
    
    for i in range(worker_count):
        drv, tmp = start_driver(headless=headless, user_data_dir=user_data_dir if i == 0 else None)
        driver_pool.append({
            "driver": drv,
            "temp_profile": tmp if (user_data_dir is None or i != 0) else None,
            "failures": 0,
            "pages": 0
        })
    rr_index = 0  # round-robin index over driver_pool
    # Visibility: how many drivers were created
    log("driver-pool-initialized", event="DYN", pool_size=len(driver_pool), dfs_mode=dfs_mode)
    # Stall watchdog state (optional)
    last_save_ts = time.time()
    
    async def crawl_loop():
        nonlocal pages_crawled, rr_index, last_save_ts, visit_no
        headers = {"User-Agent": "Mozilla/5.0"}
        timeout = aiohttp.ClientTimeout(total=None, sock_connect=STATIC_TIMEOUT, sock_read=STATIC_TIMEOUT)
        async with aiohttp.ClientSession(headers=headers, timeout=timeout) as session:
            def _enqueue_children(parent_url: str, parent_depth: int, children_pairs):
                """children_pairs: List[(anchor_text, href)]"""
                to_add = []
                for link_text, href in children_pairs:
                    if not is_http_url(href):
                        continue
                    if same_domain_only and not same_domain(seed_url, href):
                        continue
                    edge_writer.writerow([datetime.utcnow().isoformat(), parent_url, href, parent_depth, link_text])
                    if href not in visited:
                        to_add.append((href, parent_depth + 1))
                if dfs_mode:
                    for item in reversed(to_add):
                        queue.append(item)  # push so first child is popped first (LIFO)
                else:
                    for item in to_add:
                        queue.append(item)
            
            while queue and pages_crawled < max_pages and not should_stop():
                # Optional stall watchdog recycle
                if CRAWLER_STALL_THRESHOLD > 0 and (time.time() - last_save_ts) > CRAWLER_STALL_THRESHOLD:
                    log(f"Stall watchdog: recycling driver pool (idle {int(time.time()-last_save_ts)}s)",
                        level="ERROR", event="WARN")
                    for st in driver_pool:
                        with suppress(Exception):
                            st["driver"].quit()
                        drv, tmp = start_driver(headless=headless, user_data_dir=user_data_dir)
                        st["driver"] = drv
                        st["temp_profile"] = tmp if (user_data_dir is None or str(user_data_dir).strip() == "") else None
                        st["failures"] = 0
                        st["pages"] = 0
                    last_save_ts = time.time()
                
                # DFS → batch of N drivers (parallel DFS) ; BFS → pool_size*3
                batch = []
                batch_cap = (worker_count if dfs_mode else (worker_count * 3))
                while queue and len(batch) < batch_cap and pages_crawled + len(batch) < max_pages:
                    url, d = (queue.pop() if dfs_mode else queue.pop(0))
                    if url in visited:
                        continue
                    if same_domain_only and urlparse(url).netloc != seed_host:
                        visited.add(url)
                        continue
                    visited.add(url)
                    batch.append((url, d))
                
                if not batch:
                    break
                
                log("batch-built", event="FETCH", batch_size=len(batch), queue_size=len(queue))
                for (u, dd) in batch:
                    log("visiting", event="FETCH", url=u, depth=dd)
                
                # ---------- Static phase (fast) ----------
                static_tasks = [fetch_static(session, url) for (url, _) in batch]
                static_results = await asyncio.gather(*static_tasks, return_exceptions=False)
                dynamic_batch = []
                rate_flags = []  # True if static hinted rate-limit
                for (url, d), result in zip(batch, static_results):
                    if should_stop():
                        break
                    if result is None:
                        dynamic_batch.append((url, d))
                        rate_flags.append(False)
                        continue
                    if result.get("__rate_limited__"):
                        adaptive.backoff()
                        log("adaptive backoff (rate-limited)", event="RATE", url=url, factor=adaptive.factor)
                        dynamic_batch.append((url, d))
                        rate_flags.append(True)
                        continue
                    
                    # ---- Static success ----
                    adaptive.success()
                    final_url = result["final_url"]
                    title = result["title"]
                    text = result["text"]
                    links = result["links"]
                    base_name = short_name(final_url, pages_crawled + 1)
                    content = f"URL: {final_url}\nTITLE: {title}\n\n{text}"
                    saved_path = save_text(output_dir, base_name, content)
                    # visit counter
                    visit_no += 1
                    log("saved", event="SAVE", file=saved_path, depth=d, url=final_url, links=len(links), visit_no=visit_no)
                    last_save_ts = time.time()
                    idx_writer.writerow([
                        visit_no, datetime.utcnow().isoformat(), d, url, final_url,
                        os.path.basename(saved_path), title, len(content), len(links)
                    ])
                    pages_crawled += 1
                    # === NEW (pricing) === write sidecar meta from static HTML
                    try:
                        base_name_only = os.path.splitext(os.path.basename(saved_path))[0]
                        prices = _extract_prices_static(result.get("html", ""))
                        _write_page_meta(output_dir, base_name_only, final_url, title, prices)
                    except Exception:
                        pass
                    
                    # Smart focus + enqueue (seed only)
                    if d < depth:
                        children = links
                        if d == 0 and (focus_link_index is not None or (focus_link_url and focus_link_url.strip())):
                            norm_focus = _normalize_for_focus(focus_link_url or "")
                            norm_links = [(tx, href, _normalize_for_focus(href)) for (tx, href) in links]
                            selected = []
                            if focus_link_index is not None:
                                if 0 <= focus_link_index < len(norm_links):
                                    selected = [norm_links[focus_link_index][:2]]
                                else:
                                    log(f"focus_link_index {focus_link_index} out of range (0..{len(links)-1})",
                                        level="ERROR", event="SKIP")
                            else:
                                match = next((lk for lk in norm_links
                                              if urlparse(lk[2]).path == urlparse(norm_focus).path), None)
                                if not match:
                                    path_focus = urlparse(norm_focus).path
                                    match = next((lk for lk in norm_links
                                                  if path_focus in urlparse(lk[1]).path), None)
                                if match:
                                    selected = [match[:2]]
                                else:
                                    log(f"focus_link_url not found on seed page (matching path only): {focus_link_url}",
                                        level="ERROR", event="SKIP")
                            
                            def _is_valid(href: str) -> bool:
                                return (
                                    is_http_url(href)
                                    and (not same_domain_only or same_domain(seed_url, href))
                                    and href not in visited
                                    and _normalize_for_focus(href) != _normalize_for_focus(url)
                                )
                            if selected and not _is_valid(selected[0][1]):
                                selected = []
                            if not selected:
                                for (tx, href) in links:
                                    if _is_valid(href):
                                        selected = [(tx, href)]
                                        log("focus child invalid/missing; falling back to first valid child",
                                            event="FETCH", depth=d+1)
                                        break
                            if selected:
                                child_text, child_url = selected[0]
                                log("focus child selected", event="FETCH",
                                    child_text=child_text, child_url=child_url, depth=d+1)
                                children = selected
                            else:
                                children = []
                        _enqueue_children(url, d, children)
                        log("enqueued-children", event="FETCH", count=len(children), queue_size=len(queue))
                
                # ---------- Dynamic phase (Selenium) ----------
                if dynamic_batch and not should_stop():
                    with ThreadPoolExecutor(max_workers=len(driver_pool)) as executor:
                        future_map = {}
                        for i, (url, d) in enumerate(dynamic_batch):
                            driver_id = rr_index % len(driver_pool)
                            state = driver_pool[driver_id]
                            rr_index += 1
                            log("visiting", event="FETCH", url=url, depth=d, driver_id=driver_id)
                            fut = executor.submit(
                                fetch_dynamic_with_retries,
                                state["driver"], url, 3, adaptive.factor
                            )
                            future_map[fut] = {
                                "url": url, "depth": d, "state": state,
                                "rate_hint": rate_flags[i], "driver_id": driver_id
                            }
                        for fut in as_completed(future_map):
                            if should_stop():
                                break
                            ctx = future_map[fut]
                            url = ctx["url"]
                            d = ctx["depth"]
                            state = ctx["state"]
                            result = fut.result()
                            if result is None:
                                # dynamic failed -> backoff + maybe recycle
                                adaptive.backoff()
                                log("adaptive backoff (dynamic failure)", event="RATE", url=url,
                                    factor=adaptive.factor, driver_id=ctx.get("driver_id"))
                                state["failures"] += 1
                                if state["failures"] >= MAX_FAILURES or state["pages"] >= PAGES_BEFORE_RECYCLE:
                                    log("Recycling driver due to failures/usage...", level="ERROR")
                                    with suppress(Exception):
                                        state["driver"].quit()
                                    drv, tmp = start_driver(headless=headless, user_data_dir=user_data_dir)
                                    state["driver"] = drv
                                    state["temp_profile"] = tmp if (user_data_dir is None or str(user_data_dir).strip() == "") else None
                                    state["failures"] = 0
                                    state["pages"] = 0
                                continue
                            
                            # ---- Dynamic success ----
                            adaptive.success()
                            final_url = result["final_url"]
                            title = result["title"]
                            text = result["text"]
                            links = result["links"]
                            base_name = short_name(final_url, pages_crawled + 1)
                            content = f"URL: {final_url}\nTITLE: {title}\n\n{text}"
                            saved_path = save_text(output_dir, base_name, content)
                            visit_no += 1
                            log("saved", event="SAVE", file=saved_path, depth=d, url=final_url, links=len(links), visit_no=visit_no)
                            last_save_ts = time.time()
                            idx_writer.writerow([
                                visit_no, datetime.utcnow().isoformat(), d, url, final_url,
                                os.path.basename(saved_path), title, len(content), len(links)
                            ])
                            pages_crawled += 1
                            state["pages"] += 1
                            state["failures"] = 0
                            # === NEW (pricing) === write sidecar meta from dynamic DOM
                            try:
                                base_name_only = os.path.splitext(os.path.basename(saved_path))[0]
                                prices = _extract_prices_dynamic(state["driver"])
                                _write_page_meta(output_dir, base_name_only, final_url, title, prices)
                            except Exception:
                                pass
                            
                            # Smart focus + enqueue (seed only)
                            if d < depth:
                                children = links
                                if d == 0 and (focus_link_index is not None or (focus_link_url and focus_link_url.strip())):
                                    norm_focus = _normalize_for_focus(focus_link_url or "")
                                    norm_links = [(tx, href, _normalize_for_focus(href)) for (tx, href) in links]
                                    selected = []
                                    if focus_link_index is not None:
                                        if 0 <= focus_link_index < len(norm_links):
                                            selected = [norm_links[focus_link_index][:2]]
                                        else:
                                            log(f"focus_link_index {focus_link_index} out of range (0..{len(links)-1})",
                                                level="ERROR", event="SKIP")
                                    else:
                                        match = next((lk for lk in norm_links
                                                      if urlparse(lk[2]).path == urlparse(norm_focus).path), None)
                                        if not match:
                                            path_focus = urlparse(norm_focus).path
                                            match = next((lk for lk in norm_links
                                                          if path_focus in urlparse(lk[1]).path), None)
                                        if match:
                                            selected = [match[:2]]
                                        else:
                                            log(f"focus_link_url not found on seed page (matching path only): {focus_link_url}",
                                                level="ERROR", event="SKIP")
                                    
                                    def _is_valid(href: str) -> bool:
                                        return (
                                            is_http_url(href)
                                            and (not same_domain_only or same_domain(seed_url, href))
                                            and href not in visited
                                            and _normalize_for_focus(href) != _normalize_for_focus(url)
                                        )
                                    if selected and not _is_valid(selected[0][1]):
                                        selected = []
                                    if not selected:
                                        for (tx, href) in links:
                                            if _is_valid(href):
                                                selected = [(tx, href)]
                                                log("focus child invalid/missing; falling back to first valid child",
                                                    event="FETCH", depth=d+1)
                                                break
                                    if selected:
                                        child_text, child_url = selected[0]
                                        log("focus child selected", event="FETCH",
                                            child_text=child_text, child_url=child_url, depth=d+1)
                                        children = selected
                                    else:
                                        children = []
                                _enqueue_children(url, d, children)
                                log("enqueued-children", event="FETCH", count=len(children), queue_size=len(queue))
                            
                            # usage-based recycle
                            if state["pages"] >= PAGES_BEFORE_RECYCLE:
                                log("Recycling driver after usage threshold...")
                                with suppress(Exception):
                                    state["driver"].quit()
                                drv, tmp = start_driver(headless=headless, user_data_dir=user_data_dir)
                                state["driver"] = drv
                                state["temp_profile"] = tmp if (user_data_dir is None or str(user_data_dir).strip() == "") else None
                                state["pages"] = 0
                                state["failures"] = 0
                
                # Flush files
                idx_file.flush(); edge_file.flush()
                # Polite sleep between batches (jittered & adaptive)
                sleep_s = adaptive.jitter()
                log(f"sleep {sleep_s:.2f}s", event="RATE", factor=adaptive.factor)
                if should_stop():  # don't sleep if cancellation requested
                    break
                await asyncio.sleep(sleep_s)
    
    try:
        asyncio.run(crawl_loop())
    finally:
        # Cleanup drivers and any ephemeral temp profiles
        for state in driver_pool:
            with suppress(Exception):
                state["driver"].quit()
            if state.get("temp_profile"):
                with suppress(Exception):
                    shutil.rmtree(state["temp_profile"], ignore_errors=True)
        with suppress(Exception): idx_file.close()
        with suppress(Exception): edge_file.close()
        log(f"Crawled {pages_crawled} page(s).", event="DONE", index=idx_path, edges=edges_path)