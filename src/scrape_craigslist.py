"""Politely scrape public NYC Craigslist apartment search pages.

Ethics / robots.txt (see README for the full statement):
- Checks https://newyork.craigslist.org/robots.txt first and only requests
  public search pages, which are not disallowed. Never requests /reply,
  /fb/, /suggest, /flag, /mf, /mailflag, /eaf or /sitemap/ (all disallowed),
  and collects no contact details or other personal data.
- One search page per NYC borough subarea (5 requests total), an
  identifiable User-Agent, and a random 3-6 second pause between requests.
- Stops immediately on HTTP 403/429 or any block. No proxies, no CAPTCHA
  solving, no circumvention of any kind.
- Collected for academic / portfolio analysis; a robots.txt check is not
  legal permission, so check Craigslist's current terms before reuse.

What a search page contains (verified 2026-12-22): an embedded JSON-LD block
<script id="ld_searchpage_results"> with bedrooms, bathrooms, locality and
approximate coordinates, plus static HTML cards (li.cl-static-search-result)
with title, price, neighbourhood label and listing URL, in the same order.
Neither source carries sqft or posting date, so sqft is extracted from the
title when a poster includes it and scrape_date records the snapshot date. Detail pages are deliberately not visited: fetching
~1,000 of them would be a much heavier load for a marginal gain.
"""
from __future__ import annotations

import csv
import json
import random
import re
import sys
import time
import urllib.robotparser
from datetime import date
from html import unescape
from pathlib import Path

import requests

try:  # Preferred parser when available (see requirements.txt).
    from bs4 import BeautifulSoup
except ImportError:  # Stdlib fallback so the scraper runs anywhere.
    BeautifulSoup = None

BASE = "https://newyork.craigslist.org"
ROBOTS_URL = f"{BASE}/robots.txt"
USER_AGENT = (
    "Mozilla/5.0 (compatible; AcademicRentalResearch/1.0; "
    "portfolio project; contact via GitHub Norasco25)"
)
# One public search page per borough subarea: stratified coverage of NYC in
# five requests, instead of hammering pagination on a single citywide page.
BOROUGHS = {
    "mnh": "Manhattan",
    "brk": "Brooklyn",
    "que": "Queens",
    "brx": "Bronx",
    "stn": "Staten Island",
}
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"


def check_robots(session: requests.Session) -> str:
    """Fetch robots.txt, record it, and confirm our paths are allowed."""
    resp = session.get(ROBOTS_URL, timeout=30)
    resp.raise_for_status()
    text = resp.text
    parser = urllib.robotparser.RobotFileParser()
    parser.parse(text.splitlines())
    for code in BOROUGHS:
        path = f"/search/{code}/apa"
        if not parser.can_fetch("AcademicRentalResearch", BASE + path):
            raise SystemExit(f"robots.txt disallows {path}; not scraping.")
    return text


def parse_json_ld(html: str) -> list[dict]:
    """Extract the embedded structured results block, if present."""
    if BeautifulSoup is not None:
        soup = BeautifulSoup(html, "html.parser")
        tag = soup.find("script", id="ld_searchpage_results")
        raw = tag.get_text() if tag else ""
    else:
        m = re.search(r'id="ld_searchpage_results"[^>]*>(.*?)</script>', html, re.S)
        raw = m.group(1) if m else ""
    if not raw.strip():
        return []
    data = json.loads(raw)
    return [entry.get("item", {}) for entry in data.get("itemListElement", [])]


def parse_cards(html: str) -> list[dict]:
    """Extract title / price / location / URL from the static result cards."""
    cards = []
    if BeautifulSoup is not None:
        soup = BeautifulSoup(html, "html.parser")
        for li in soup.select("li.cl-static-search-result"):
            a = li.find("a", href=True)
            price = li.select_one(".price")
            loc = li.select_one(".location")
            cards.append(
                {
                    "title": li.get("title", "").strip(),
                    "price_text": price.get_text(strip=True) if price else "",
                    "location": loc.get_text(" ", strip=True) if loc else "",
                    "url": a["href"] if a else "",
                }
            )
    else:
        pattern = re.compile(
            r'<li class="cl-static-search-result" title="(?P<title>[^"]*)">\s*'
            r'<a href="(?P<url>[^"]+)">.*?<div class="price">(?P<price>[^<]*)</div>'
            r'\s*<div class="location">\s*(?P<loc>.*?)\s*</div>',
            re.S,
        )
        for m in pattern.finditer(html):
            cards.append(
                {
                    "title": unescape(m.group("title")).strip(),
                    "price_text": m.group("price").strip(),
                    "location": re.sub(r"\s+", " ", unescape(m.group("loc"))).strip(),
                    "url": m.group("url"),
                }
            )
    return cards


def scrape() -> list[dict]:
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    robots_text = check_robots(session)
    print("robots.txt:\n" + robots_text.strip() + "\n")

    rows: list[dict] = []
    scrape_date = date.today().isoformat()
    for i, (code, borough) in enumerate(BOROUGHS.items()):
        if i:  # polite pause between requests (also after robots.txt below)
            time.sleep(random.uniform(3, 6))
        else:
            time.sleep(random.uniform(3, 6))
        url = f"{BASE}/search/{code}/apa"
        try:
            resp = session.get(url, timeout=45)
        except requests.Timeout:
            # One retry after a longer pause for a transient timeout only.
            # Blocks (403/429) are never retried - see below.
            print(f"{borough}: timeout, pausing 15s and retrying once")
            time.sleep(15)
            resp = session.get(url, timeout=45)
        if resp.status_code in (403, 429):
            raise SystemExit(
                f"HTTP {resp.status_code} from {url} - blocked/rate-limited. "
                "Stopping; not attempting to circumvent."
            )
        resp.raise_for_status()
        structured = parse_json_ld(resp.text)
        cards = parse_cards(resp.text)
        print(f"{borough:14s} {url} -> {len(cards)} cards, "
              f"{len(structured)} JSON-LD items")
        # Cards and JSON-LD entries were in the same order on the verified
        # page. If counts differ, do not risk misaligning structured fields.
        if structured and len(structured) != len(cards):
            raise SystemExit(
                f"{borough}: {len(cards)} cards but {len(structured)} JSON-LD "
                "items; refusing to merge possibly misaligned records."
            )
        for pos, card in enumerate(cards):
            item = structured[pos] if pos < len(structured) else {}
            address = item.get("address", {}) or {}
            rows.append(
                {
                    "listing_id": card["url"].rstrip("/").split("/")[-1],
                    "title": card["title"],
                    "price_text": card["price_text"],
                    "location": card["location"],
                    "borough_searched": borough,
                    "locality": address.get("addressLocality", ""),
                    "bedrooms": item.get("numberOfBedrooms", ""),
                    "bathrooms": item.get("numberOfBathroomsTotal", ""),
                    "latitude": item.get("latitude", ""),
                    "longitude": item.get("longitude", ""),
                    "url": card["url"],
                    "scrape_date": scrape_date,
                }
            )
    return rows


def main() -> int:
    rows = scrape()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out = RAW_DIR / f"nyc_rentals_raw_{date.today().isoformat()}.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {len(rows)} raw listings to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
