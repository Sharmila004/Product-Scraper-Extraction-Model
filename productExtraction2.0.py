# -*- coding: utf-8 -*-
"""
productExtraction.py
Zero-config product extractor for your crawler outputs.
- Reads all *.txt from ./out
- Uses Azure OpenAI (settings from .env)
- Extracts product objects from each page
- Deduplicates
- Writes ./out/products.json in the requested envelope:
 {
  "success": true,
  "status": 200,
  "data": {
    "items": [
      {
        "id": "...",
        "name": "...",
        "description": "...",
        "valid_for_start_date_time": null,
        "valid_for_end_date_time": null,
        "related_party": null,
        "place": null,
        "creation_date": "2025-08-08T15:47:22.906883+00:00",
        "last_updated_date": "2025-08-08T15:47:22.906883+00:00",
        "user_id": "env:EXTRACTOR_USER_ID or null",
        "product_offering_ids": [],
        "bundle_type": "",
        "version_id": "...",
        "version_number": 1,
        "lifecycle_status": "draft",
        "market": null,
        "brand": null,
        "channel": null
      }
    ]
  }
 }
- Optional per-page debug JSON: ./out/per_page_extractions.json
- You can set EXTRACTOR_USER_ID in env to populate `user_id`.
Run:
  python productExtraction.py
Optional flags:
  --per-page-dump   Save per-page extracted JSON for inspection
  --max-chars 8000  Chunk size (chars) if pages are long
  --overlap 500     Overlap between chunks
"""
import os
import re
import json
import time
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from datetime import datetime, timezone
import uuid
from dotenv import load_dotenv
from tenacity import retry, wait_exponential, stop_after_attempt

# --------------------- Azure OpenAI client (uses .env only) -------------------
load_dotenv()  # loads env from .env

@dataclass
class LLMConfig:
    api_key: str
    endpoint: str
    api_version: str
    deployment: str
    temperature: float = 0.1
    max_output_tokens: int = 2000  # not all SDK paths use this param, but kept for clarity

class LLMClient:
    def __init__(self, cfg: LLMConfig):
        try:
            from openai import AzureOpenAI
        except Exception as e:
            raise RuntimeError(
                "OpenAI SDK is missing. Install it with: pip install openai"
            ) from e
        if not (cfg.api_key and cfg.endpoint and cfg.api_version and cfg.deployment):
            raise RuntimeError(
                "Missing Azure OpenAI env vars. Ensure .env has:\n"
                " AZURE_OPENAI_API_KEY, AZURE_OPENAI_ENDPOINT,\n"
                " AZURE_OPENAI_API_VERSION, AZURE_OPENAI_CHAT_DEPLOYMENT_NAME"
            )
        self.client = AzureOpenAI(
            api_key=cfg.api_key,
            api_version=cfg.api_version,
            azure_endpoint=cfg.endpoint,
        )
        self.model = cfg.deployment
        self.temperature = cfg.temperature

    @retry(wait=wait_exponential(multiplier=1, min=1, max=20), stop=stop_after_attempt(5))
    def extract(self, system_prompt: str, user_prompt: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return resp.choices[0].message.content.strip()

# ---------------------------------- Helpers -----------------------------------
def read_page_header_and_body(text: str) -> Tuple[Optional[str], Optional[str], str]:
    """
    Your crawler wrote:
      URL: <...>
      TITLE: <...>
    Return (url, title, body).
    """
    url = None
    title = None
    lines = text.splitlines()
    if lines and lines[0].startswith("URL:"):
        url = lines[0].split("URL:", 1)[1].strip()
    if len(lines) > 1 and lines[1].startswith("TITLE:"):
        title = lines[1].split("TITLE:", 1)[1].strip()
    # Body starts after the blank line (if present)
    body_start = 2
    if len(lines) > 2 and lines[2].strip() == "":
        body_start = 3
    body = "\n".join(lines[body_start:]).strip()
    return url, title, body

def chunk_text(s: str, max_chars: int = 8000, overlap: int = 500) -> List[str]:
    s = s.strip()
    if len(s) <= max_chars:
        return [s]
    chunks, start = [], 0
    while start < len(s):
        end = min(len(s), start + max_chars)
        chunks.append(s[start:end])
        if end == len(s):
            break
        start = end - overlap
    return chunks

def normalize_str(x: Optional[Any]) -> Optional[str]:
    """
    Return a trimmed single-line string or None.
    - str -> collapsed whitespace, stripped
    - int/float -> str(x)
    - dict/list/others -> None (skip)
    """
    if x is None:
        return None
    if isinstance(x, str):
        x = re.sub(r"\s+", " ", x).strip()
        return x or None
    if isinstance(x, (int, float)):
        return str(x)
    # For dict/list/others we skip instead of raising
    return None

def normalize_str_list(xs: Any) -> List[str]:
    """
    Return a list of clean strings from a possibly messy iterable (skip non-strings).
    Accept scalar -> single-element list; list/tuple -> flatten one level of strings.
    """
    out: List[str] = []
    if xs is None:
        return out
    if isinstance(xs, (str, int, float)):
        val = normalize_str(xs)
        if val:
            out.append(val)
        return out
    if isinstance(xs, (list, tuple)):
        for x in xs:
            s = normalize_str(x)
            if s:
                out.append(s)
        return out
    return out

def product_key(prod: Dict[str, Any]) -> str:
    name = (prod.get("product_name") or "").lower().strip()
    src = prod.get("source_url") or ""
    domain = re.sub(r"^https?://", "", src).split("/")[0].lower() if src else "unknown"
    return f"{domain}::{name}" if name else f"{domain}::(unnamed)"

def merge_lists(a: Optional[List[Any]], b: Optional[List[Any]]) -> List[Any]:
    out, seen = [], set()
    for lst in (a or []), (b or []):
        for item in lst:
            key = json.dumps(item, sort_keys=True, ensure_ascii=False) if isinstance(item, (dict, list)) else str(item)
            if key not in seen:
                seen.add(key)
                out.append(item)
    return out

def merge_product(base: Dict[str, Any], inc: Dict[str, Any]) -> Dict[str, Any]:
    for k in ["category", "summary", "pricing_notes", "audience", "contact"]:
        if not base.get(k) and inc.get(k):
            base[k] = inc[k]
    for k in ["features", "benefits", "requirements"]:
        base[k] = merge_lists(base.get(k), inc.get(k))
    for k in ["plans", "faqs", "ctas"]:
        base[k] = merge_lists(base.get(k), inc.get(k))
    if not base.get("source_url") and inc.get("source_url"):
        base["source_url"] = inc["source_url"]
    if not base.get("page_title") and inc.get("page_title"):
        base["page_title"] = inc["page_title"]
    if not base.get("product_name") and inc.get("product_name"):
        base["product_name"] = inc["product_name"]
    return base

# ---------------- NEW: Pricing parsing from LLM 'plans' -----------------------
_CURRENCY_SYMBOLS = {"₹":"INR", "$":"USD", "£":"GBP", "€":"EUR"}
_CURRENCY_WORDS   = {"inr":"INR", "rs":"INR", "usd":"USD", "eur":"EUR", "gbp":"GBP", "aud":"AUD"}

def _parse_price_fields(price: str, contract: str = None, details: str = None):
    """
    Accepts strings like '₹ 1,499/mo', 'INR 999 per month', '$49 monthly'.
    Returns (amount: float|None, currency: str|None, periodicity: 'monthly'|'annual'|None).
    """
    if not isinstance(price, str):
        return None, None, None
    s = " ".join([price or "", contract or "", details or ""]).lower()

    # Currency detection
    cur = None
    for sym, code in _CURRENCY_SYMBOLS.items():
        if sym in s:
            cur = code; break
    if not cur:
        for w, code in _CURRENCY_WORDS.items():
            if f" {w} " in f" {s} ":
                cur = code; break

    # Amount
    m = re.search(r'([0-9]{1,3}(?:[,\s]?[0-9]{3})*(?:\.[0-9]+)?)', s)
    amt = None
    if m:
        try:
            amt = float(m.group(1).replace(",", "").replace(" ", ""))
        except Exception:
            amt = None

    # Periodicity
    per = None
    if any(x in s for x in [" per month", "/mo", "/month", " monthly", " mo "]):
        per = "monthly"
    elif any(x in s for x in [" per year", "/yr", "/year", " yearly", " annual", " per annum", " p.a", " pa "]):
        per = "annual"

    return amt, cur, per

def _plans_to_pricing(plans):
    """
    Convert LLM 'plans' (name, price, contract, details) into TMF 'pricing' array.
    """
    pricing = []
    if not isinstance(plans, list):
        return pricing
    for p in plans:
        if not isinstance(p, dict):
            # Allow "plan name - $9.99/mo" typed as a string
            s = normalize_str(p)
            entry = {
                "price_type": "recurring",
                "amount": None, "currency": None, "periodicity": None,
                "effective_start_date": None, "effective_end_date": None,
                "billing_unit": "per subscription",
                "tax_included": False,
                "discounts": [], "tiers": [], "fees": [],
                "notes": s
            }
            pricing.append(entry)
            continue

        name     = p.get("name")
        price_s  = p.get("price")
        contract = p.get("contract")
        details  = p.get("details")
        amt, cur, per = _parse_price_fields(price_s or "", contract, details)

        entry = {
            "price_type": "recurring",
            "amount": amt,
            "currency": cur,
            "periodicity": per,
            "effective_start_date": None,
            "effective_end_date": None,
            "billing_unit": "per subscription",
            "tax_included": False,
            "discounts": [],
            "tiers": [],
            "fees": [],
            "notes": None,
        }
        if not (amt and cur):
            # keep raw text so nothing is lost
            entry["notes"] = " | ".join([x for x in [name, price_s, contract, details] if x])
        elif name:
            # annotate which plan this refers to
            entry["notes"] = f"{name}"
        pricing.append(entry)
    return pricing

# ---------------------------------- Prompts -----------------------------------
SYSTEM_PROMPT = """You are an expert product information extractor.
Return ONLY strict JSON (no markdown, no comments).
If unknown, use null or empty arrays. Do not invent prices or terms.
Prefer structured numeric fields for prices when present.
"""

USER_PROMPT_TEMPLATE = """
Extract product information from the following page text.
Page context:
- Source URL: {url}
- Page Title: {title}
Instructions:
- Identify each distinct PRODUCT mentioned (often 1 per page).
- For each product, return an object with fields exactly:
  product_name (string, required),
  category (string \n null),
  summary (string \n null),
  features (string[]),
  benefits (string[]),
  plans (array of objects: {{name, price, contract, details}}; keep price as seen in text),
  pricing_notes (string \n null),
  requirements (string[]),
  audience (string \n null),
  faqs (array of objects: {{q, a}}; omit if none),
  ctas (array of objects: {{text, url}}),
  contact (string \n null)
Constraints:
- Output a JSON object: {{ "products": [ ... ] }}
- Keep text concise; paraphrase long marketing copy into crisp items.
- If it's a category/landing page, still list products if names are explicit.
- Preserve currency symbols and periodicity phrases in `plans[].price`/`contract`/`details` so they can be parsed.
- JSON only. No markdown.
Page text (chunk {chunk_no}/{chunk_total}):
{chunk_text}
"""

def build_user_prompt(url: str, title: str, chunk_text: str, chunk_no: int, chunk_total: int) -> str:
    return USER_PROMPT_TEMPLATE.format(
        url=url or "",
        title=title or "",
        chunk_text=chunk_text,
        chunk_no=chunk_no,
        chunk_total=chunk_total,
    )

def ensure_product_shape(prod: Dict[str, Any], url: Optional[str], title: Optional[str]) -> Dict[str, Any]:
    out = {
        "source_url": url,
        "page_title": title,
        "product_name": normalize_str(prod.get("product_name")),
        "category": normalize_str(prod.get("category")),
        "summary": normalize_str(prod.get("summary")),
        "features": normalize_str_list(prod.get("features")),
        "benefits": normalize_str_list(prod.get("benefits")),
        "plans": [],
        "pricing_notes": normalize_str(prod.get("pricing_notes")),
        "requirements": normalize_str_list(prod.get("requirements")),
        "audience": normalize_str(prod.get("audience")),
        "faqs": [],
        "ctas": [],
        "contact": normalize_str(prod.get("contact")),
    }

    # plans: dict or string allowed
    for plan in (prod.get("plans") or []):
        if isinstance(plan, dict):
            out["plans"].append({
                "name":     normalize_str(plan.get("name")),
                "price":    normalize_str(plan.get("price")),
                "contract": normalize_str(plan.get("contract")),
                "details":  normalize_str(plan.get("details")),
            })
        else:
            s = normalize_str(plan)
            if s:
                out["plans"].append({"name": None, "price": None, "contract": None, "details": s})

    # faqs: dict {q,a} or a single string
    for faq in (prod.get("faqs") or []):
        if isinstance(faq, dict):
            q = normalize_str(faq.get("q"))
            a = normalize_str(faq.get("a"))
        else:
            q = normalize_str(faq)
            a = None
        if q or a:
            out["faqs"].append({"q": q, "a": a})

    # ctas: dict {text,url} or a single string (URL or text)
    for cta in (prod.get("ctas") or []):
        if isinstance(cta, dict):
            text = normalize_str(cta.get("text"))
            href = normalize_str(cta.get("url"))
        else:
            text = normalize_str(cta)
            href = normalize_str(cta)
        if text or href:
            out["ctas"].append({"text": text, "url": href})

    return out

def parse_llm_json(s: str) -> Dict[str, Any]:
    s = s.strip()
    if s.startswith("```"):
        s = s.strip("`")
        s = re.sub(r"^json\s*", "", s, flags=re.IGNORECASE)
    try:
        return json.loads(s)
    except Exception:
        return {}

# -------- Mapping to requested envelope (with PRICING from plans) -------------
def to_tmforum_item(prod: Dict[str, Any], created_at_iso: str, user_id: Optional[str]) -> Dict[str, Any]:
    """
    Map our internal product shape to the requested {items[]} schema.
    - name <- product_name
    - description <- summary
    - pricing <- parsed from LLM 'plans'
    """
    item = {
        "id": str(uuid.uuid4()),
        "name": prod.get("product_name"),
        "description": prod.get("summary"),
        "valid_for_start_date_time": None,
        "valid_for_end_date_time": None,
        "related_party": None,
        "place": None,
        "creation_date": created_at_iso,
        "last_updated_date": created_at_iso,
        "user_id": user_id,  # from env EXTRACTOR_USER_ID or None
        "product_offering_ids": [],
        "bundle_type": "",
        "version_id": str(uuid.uuid4()),
        "version_number": 1,
        "lifecycle_status": "draft",
        "market": None,
        "brand": None,
        "channel": None,
    }
    # Map plans -> pricing
    plans = prod.get("plans") or []
    pricing = _plans_to_pricing(plans)
    if pricing:
        item["pricing"] = pricing
    return item

# ------------------------------------ Run -------------------------------------
def run(per_page_dump: bool, max_chars: int, overlap: int, input_dir: str = "out"):
    # 1) Build config from .env
    cfg = LLMConfig(
        api_key=os.getenv("AZURE_OPENAI_API_KEY", ""),
        endpoint=os.getenv("AZURE_OPENAI_ENDPOINT", ""),
        api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-15-preview"),
        deployment=os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT_NAME", ""),
        temperature=0.1,
        max_output_tokens=2000,
    )
    client = LLMClient(cfg)

    # 2) IO paths (fixed to ./out)
    input_dir_path = Path(input_dir)
    out_file = input_dir_path / "products.json"
    per_page_path = input_dir_path / "per_page_extractions.json"

    # 3) Collect *.txt from crawl
    txt_files = sorted([p for p in input_dir_path.glob("*.txt") if not p.name.endswith("-debug.txt")])
    if not txt_files:
        print(f"No .txt files found in {input_dir_path.resolve()}. Did you run the crawler?", flush=True)
        return

    aggregated: Dict[str, Dict[str, Any]] = {}
    per_page_outputs: Dict[str, Any] = {}

    # 4) Process each page
    for i, path in enumerate(txt_files, 1):
        print(f"[{i}/{len(txt_files)}] {path.name}", flush=True)
        text = path.read_text(encoding="utf-8", errors="ignore")
        url, title, body = read_page_header_and_body(text)
        chunks = chunk_text(body, max_chars=max_chars, overlap=overlap)
        page_products: List[Dict[str, Any]] = []

        for ci, chunk in enumerate(chunks, 1):
            user_prompt = build_user_prompt(url or "", title or path.stem, chunk, ci, len(chunks))
            raw = client.extract(SYSTEM_PROMPT, user_prompt)
            data = parse_llm_json(raw)
            prods = data.get("products") if isinstance(data, dict) else None
            if not isinstance(prods, list):
                continue
            for prod in prods:
                shaped = ensure_product_shape(prod, url, title)
                if not shaped.get("product_name"):
                    continue
                page_products.append(shaped)

        if per_page_dump:
            per_page_outputs[path.stem] = page_products

        for prod in page_products:
            key = product_key(prod)
            if key in aggregated:
                aggregated[key] = merge_product(aggregated[key], prod)
            else:
                aggregated[key] = prod

    # 5) Write outputs (formatted to requested envelope)
    created_at_iso = datetime.now(timezone.utc).isoformat()  # e.g., "2025-08-08T15:47:22.906883+00:00"
    user_id_env = os.getenv("EXTRACTOR_USER_ID") or None
    items: List[Dict[str, Any]] = []
    for prod in aggregated.values():
        items.append(to_tmforum_item(prod, created_at_iso, user_id_env))

    final = {
        "success": True,
        "status": 200,
        "data": {
            "items": items
        }
    }
    out_file.write_text(json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nWrote {len(items)} item(s) → {out_file.resolve()}")
    if per_page_dump:
        per_page_path.write_text(json.dumps(per_page_outputs, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Wrote per-page debug → {per_page_path.resolve()}")

def main():
    ap = argparse.ArgumentParser(description="LLM extractor for crawler outputs in ./out (Azure OpenAI via .env)")
    ap.add_argument("--per-page-dump", action="store_true", help="Also write ./out/per_page_extractions.json")
    ap.add_argument("--max-chars", type=int, default=8000, help="Max chars per chunk")
    ap.add_argument("--overlap", type=int, default=500, help="Chunk overlap (chars)")
    ap.add_argument("--input-dir", default="out", help="Directory containing crawl outputs (default: ./out)")
    args = ap.parse_args()
    run(per_page_dump=args.per_page_dump, max_chars=args.max_chars, overlap=args.overlap, input_dir=args.input_dir)

if __name__ == "__main__":
    main()