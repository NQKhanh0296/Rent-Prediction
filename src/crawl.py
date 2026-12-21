"""Crawler for Hanoi rental room listings on phongtro123.com.

Runs in two resumable phases:
1. Collect listing URLs from pagination pages into ``data/raw/links.txt``.
2. Fetch each listing detail page and append one JSON record per line to
   ``data/raw/listings.jsonl``.

Usage:
    python src/crawl.py --max-pages 1 --limit 5
    python src/crawl.py --step links --max-pages 200
    python src/crawl.py --step details
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import logging
from pathlib import Path
import re
import sys
import time
from typing import Any
from urllib.parse import urljoin, urlsplit

import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

# Allow running both as `python src/crawl.py` and `python -m src.crawl`.
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

_LISTING_ID_RE = re.compile(r"-pr(\d+)\.html")
_PAGE_PARAM_RE = re.compile(r"[?&]page=(\d+)")
_AREA_RE = re.compile(r"([\d.,]+)\s*m\s*[2²]", re.IGNORECASE)
_ALLOWED_HOST = urlsplit(config.BASE_URL).netloc.lower()


# ---------------------------------------------------------------------------
# Polite HTTP & robots.txt helpers
# ---------------------------------------------------------------------------


def parse_disallow(robots_text: str, agent: str = "*") -> list[str]:
    """Return Disallow patterns from robots.txt for the given user-agent."""
    rules: list[str] = []
    active = False
    for raw_line in robots_text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        key, value = (part.strip() for part in line.split(":", 1))
        lower_key = key.lower()
        if lower_key == "user-agent":
            active = value == agent
        elif lower_key == "disallow" and active and value:
            rules.append(value)
    return rules


def is_disallowed(url: str, rules: list[str]) -> bool:
    """Return True if the URL path/query matches any robots.txt Disallow rule."""
    parts = urlsplit(url)
    path_and_query = parts.path or "/"
    if parts.query:
        path_and_query = f"{path_and_query}?{parts.query}"

    for rule in rules:
        pattern = re.escape(rule).replace(r"\*", ".*")
        if re.match(pattern, path_and_query):
            return True
    return False


def fetch_html(
    session: requests.Session,
    url: str,
    delay: float,
    max_retries: int = 3,
) -> str | None:
    """Fetch a URL politely with retries and a mandatory delay after each request."""
    for attempt in range(max_retries):
        try:
            resp = session.get(url, timeout=config.REQUEST_TIMEOUT)
            status = resp.status_code
        except requests.RequestException as exc:
            logger.warning("Request error for %s (attempt %d/%d): %s", url, attempt + 1, max_retries, exc)
            sleep_time = delay * (2 ** attempt)
            time.sleep(sleep_time)
            continue

        time.sleep(delay)

        if status == 200:
            return resp.text
        if status in (404, 410):
            logger.warning("Listing gone (HTTP %d): %s", status, url)
            return None
        if status in (429, 500, 502, 503, 504):
            backoff = delay * (2 ** attempt)
            logger.warning(
                "Transient HTTP %d for %s (attempt %d/%d), waiting %.1fs",
                status,
                url,
                attempt + 1,
                max_retries,
                backoff,
            )
            time.sleep(backoff)
            continue

        logger.warning("Unexpected HTTP %d for %s, skipping.", status, url)
        return None

    logger.warning("Failed to fetch %s after %d attempts.", url, max_retries)
    return None


def fetch_robots_rules(session: requests.Session, delay: float) -> list[str]:
    """Download and parse robots.txt rules for User-agent: *."""
    robots_url = f"{config.BASE_URL}/robots.txt"
    text = fetch_html(session, robots_url, delay=delay)
    if text is None:
        logger.warning("Could not fetch %s; proceeding with empty disallow list.", robots_url)
        return []
    rules = parse_disallow(text, agent="*")
    logger.info("Loaded %d Disallow rules from %s", len(rules), robots_url)
    return rules


# ---------------------------------------------------------------------------
# Phase 1: Collect listing URLs
# ---------------------------------------------------------------------------


def _is_valid_listing_url(url: str) -> bool:
    """Check that a URL uses http(s) and points to the configured host."""
    parts = urlsplit(url)
    host = parts.netloc.lower()
    return (
        parts.scheme in ("http", "https")
        and (host == _ALLOWED_HOST or host.endswith(f".{_ALLOWED_HOST}"))
    )


def parse_listing_urls(html: str, base_url: str) -> tuple[list[str], int | None]:
    """Extract listing URLs from the main listing grid and detect max page number."""
    soup = BeautifulSoup(html, "lxml")
    urls: list[str] = []

    # Only read the main listing container to avoid sidebar ads from other cities.
    for li in soup.select("ul.post__listing > li"):
        candidate: str | None = None

        ld_tag = li.select_one('script[type="application/ld+json"]')
        if ld_tag and ld_tag.string:
            try:
                ld_data = json.loads(ld_tag.string)
                if isinstance(ld_data, dict) and isinstance(ld_data.get("url"), str):
                    candidate = ld_data["url"].strip()
            except json.JSONDecodeError:
                pass

        if not candidate:
            link = li.select_one("h3 a[href]")
            if link and link.get("href"):
                candidate = urljoin(base_url, str(link["href"]).strip())

        if candidate:
            clean_url = candidate.split("#", 1)[0]
            if _is_valid_listing_url(clean_url):
                urls.append(clean_url)

    page_numbers: list[int] = []
    for anchor in soup.select("a[href]"):
        href = str(anchor.get("href", ""))
        match = _PAGE_PARAM_RE.search(href)
        if match:
            page_numbers.append(int(match.group(1)))

    detected_max_page = max(page_numbers) if page_numbers else None
    return urls, detected_max_page


def load_existing_links(path: Path) -> list[str]:
    """Load non-empty listing URLs from disk in original order."""
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def collect_links(
    session: requests.Session,
    rules: list[str],
    start_page: int,
    max_pages: int,
    delay: float,
) -> list[str]:
    """Crawl pagination pages and append newly discovered URLs to LINKS_FILE."""
    config.ensure_dirs()
    links = load_existing_links(config.LINKS_FILE)
    seen = set(links)
    new_count = 0

    with config.LINKS_FILE.open("a", encoding="utf-8") as f:
        for page in tqdm(range(start_page, max_pages + 1), desc="Collecting links", unit="page"):
            page_url = config.LIST_URL if page == 1 else f"{config.LIST_URL}?page={page}"
            if is_disallowed(page_url, rules):
                logger.warning("Skipping disallowed listing URL: %s", page_url)
                continue

            html = fetch_html(session, page_url, delay=delay)
            if html is None:
                logger.warning("Skipping page %d due to fetch failure.", page)
                continue

            page_urls, detected_max_page = parse_listing_urls(html, config.BASE_URL)
            if not page_urls:
                logger.info("No listings found on page %d; stopping pagination.", page)
                break

            for url in page_urls:
                if url not in seen:
                    seen.add(url)
                    links.append(url)
                    f.write(f"{url}\n")
                    new_count += 1
            f.flush()

            if detected_max_page is not None and page >= detected_max_page:
                logger.info("Reached detected last page (%d).", detected_max_page)
                break

    logger.info("Link collection complete: %d new, %d total.", new_count, len(links))
    return links


# ---------------------------------------------------------------------------
# Phase 2: Crawl listing detail pages
# ---------------------------------------------------------------------------


def extract_json_ld(soup: BeautifulSoup) -> dict[str, dict[str, Any]]:
    """Parse JSON-LD script blocks and index objects by their @type."""
    by_type: dict[str, dict[str, Any]] = {}
    for script in soup.select('script[type="application/ld+json"]'):
        if not script.string:
            continue
        try:
            payload = json.loads(script.string)
        except json.JSONDecodeError:
            continue

        items = payload if isinstance(payload, list) else [payload]
        for item in items:
            if isinstance(item, dict):
                schema_type = item.get("@type")
                if isinstance(schema_type, str) and schema_type not in by_type:
                    by_type[schema_type] = item
    return by_type


def _find_section_parent(soup: BeautifulSoup, heading_text: str, exact: bool = False) -> Any:
    """Find the parent container of an h2 heading matching heading_text."""
    for h2 in soup.select("h2"):
        text = h2.get_text(" ", strip=True)
        if (exact and text == heading_text) or (not exact and heading_text in text):
            return h2.parent
    return None


def parse_detail_page(html: str, url: str) -> dict[str, Any]:
    """Extract raw structured fields from a phongtro123 detail page (no PII)."""
    soup = BeautifulSoup(html, "lxml")
    ld_by_type = extract_json_ld(soup)
    webpage = ld_by_type.get("WebPage", {})
    hostel = ld_by_type.get("Hostel", {})

    # Note: deliberately ignore `telephone` and `author` from JSON-LD (PII).
    id_match = _LISTING_ID_RE.search(url)
    listing_id = id_match.group(1) if id_match else None

    h1 = soup.select_one("h1")
    title = (
        h1.get_text(" ", strip=True)
        if h1
        else (hostel.get("name") or webpage.get("name"))
    )

    price_el = soup.select_one("span.text-green.fs-5")
    if price_el is None and h1 is not None and h1.parent is not None:
        price_el = h1.parent.select_one("span.text-green")
    price_text = price_el.get_text(" ", strip=True) if price_el else None

    price_range = hostel.get("priceRange")
    price_vnd_raw = str(price_range).strip() if price_range is not None else None

    area_text: str | None = None
    if price_el is not None and price_el.parent is not None:
        # Use empty separator so "<span>35 m<sup>2</sup></span>" stays "35 m2".
        compact_text = price_el.parent.get_text("", strip=True)
        area_match = _AREA_RE.search(compact_text)
        if area_match:
            area_text = f"{area_match.group(1)} m2"

    district_raw: str | None = None
    breadcrumb_items = soup.select("ol.breadcrumb li")
    if len(breadcrumb_items) >= 3:
        district_raw = breadcrumb_items[2].get_text(" ", strip=True) or None
    if not district_raw:
        bc_ld = webpage.get("breadcrumb", {})
        if isinstance(bc_ld, dict):
            for entry in bc_ld.get("itemListElement", []):
                if isinstance(entry, dict) and entry.get("position") == 3:
                    name = entry.get("name")
                    if isinstance(name, str) and name.strip():
                        district_raw = name.strip()
                    break

    address_raw: str | None = None
    address_ld = hostel.get("address")
    if isinstance(address_ld, dict) and isinstance(address_ld.get("streetAddress"), str):
        address_raw = address_ld["streetAddress"].strip() or None
    if not address_raw:
        loc_parent = _find_section_parent(soup, "Vị trí & bản đồ", exact=False)
        if loc_parent is not None:
            p_tag = loc_parent.select_one("p")
            if p_tag is not None:
                raw_addr = p_tag.get_text(" ", strip=True)
                raw_addr = re.sub(r"^Địa chỉ:\s*", "", raw_addr)
                raw_addr = re.sub(r"\s*Xem bản đồ lớn\s*$", "", raw_addr)
                address_raw = raw_addr.strip() or None

    description: str | None = None
    desc_parent = _find_section_parent(soup, "Thông tin mô tả", exact=False)
    if desc_parent is not None:
        paragraphs = [p.get_text(" ", strip=True) for p in desc_parent.select("p")]
        paragraphs = [p for p in paragraphs if p]
        if paragraphs:
            description = "\n".join(paragraphs)
        else:
            lines = [
                line.strip()
                for line in desc_parent.get_text("\n", strip=True).splitlines()
                if line.strip() and "Thông tin mô tả" not in line
            ]
            description = "\n".join(lines) if lines else None
    if not description and isinstance(hostel.get("description"), str):
        description = hostel["description"].strip() or None

    amenities: list[str] = []
    highlight_parent = _find_section_parent(soup, "Nổi bật", exact=True)
    if highlight_parent is not None:
        for item in highlight_parent.select("div.d-flex"):
            icon = item.select_one("i")
            icon_classes = icon.get("class") or [] if icon is not None else []
            # Unchecked items use "light" instead of "green" and must be excluded.
            if "green" in icon_classes:
                label = item.get_text(" ", strip=True)
                if label:
                    amenities.append(label)

    return {
        "url": url,
        "listing_id": listing_id,
        "title": title,
        "price_text": price_text,
        "price_vnd_raw": price_vnd_raw,
        "area_text": area_text,
        "district_raw": district_raw,
        "address_raw": address_raw,
        "description": description,
        "amenities": amenities,
        "posted_at": webpage.get("datePublished"),
        "updated_at": webpage.get("dateModified"),
        "crawled_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def load_crawled_urls(path: Path) -> set[str]:
    """Load already-crawled listing URLs from a JSONL file."""
    done: set[str] = set()
    if not path.exists():
        return done
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                if isinstance(record, dict) and isinstance(record.get("url"), str):
                    done.add(record["url"])
            except json.JSONDecodeError:
                logger.warning("Skipping corrupted JSONL line %d in %s", line_no, path)
    return done


def crawl_details(
    session: requests.Session,
    rules: list[str],
    urls: list[str],
    delay: float,
    limit: int | None,
) -> int:
    """Fetch detail pages for unseen URLs and append records to RAW_LISTINGS_FILE."""
    config.ensure_dirs()
    done_urls = load_crawled_urls(config.RAW_LISTINGS_FILE)
    pending = [u for u in urls if u not in done_urls]
    if limit is not None:
        pending = pending[:limit]

    logger.info(
        "Detail crawl starting: %d already done, %d scheduled in this run.",
        len(done_urls),
        len(pending),
    )

    saved = 0
    with config.RAW_LISTINGS_FILE.open("a", encoding="utf-8") as f:
        for url in tqdm(pending, desc="Crawling details", unit="listing"):
            if is_disallowed(url, rules):
                logger.warning("Skipping disallowed detail URL: %s", url)
                continue

            html = fetch_html(session, url, delay=delay)
            if html is None:
                continue

            try:
                record = parse_detail_page(html, url)
            except Exception as exc:
                logger.warning("Parse error for %s: %s", url, exc)
                continue

            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            saved += 1

    return saved


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Crawl Hanoi rental room listings from phongtro123.com."
    )
    parser.add_argument(
        "--step",
        choices=("all", "links", "details"),
        default="all",
        help="Which phase to run (default: all).",
    )
    parser.add_argument(
        "--start-page",
        type=int,
        default=1,
        help="First listing page number to crawl (default: 1).",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=config.DEFAULT_MAX_PAGES,
        help=f"Last listing page number to crawl (default: {config.DEFAULT_MAX_PAGES}).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of new detail listings to crawl in this run.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=config.CRAWL_DELAY,
        help=f"Delay in seconds between HTTP requests (default: {config.CRAWL_DELAY}).",
    )
    return parser.parse_args()


def main() -> None:
    """Run the requested crawl step(s)."""
    args = parse_args()
    config.ensure_dirs()

    with requests.Session() as session:
        session.headers.update(config.REQUEST_HEADERS)
        rules = fetch_robots_rules(session, delay=args.delay)

        links: list[str]
        if args.step in ("all", "links"):
            links = collect_links(
                session,
                rules,
                start_page=args.start_page,
                max_pages=args.max_pages,
                delay=args.delay,
            )
        else:
            links = load_existing_links(config.LINKS_FILE)

        new_records = 0
        if args.step in ("all", "details"):
            new_records = crawl_details(
                session,
                rules,
                urls=links,
                delay=args.delay,
                limit=args.limit,
            )

    total_records = len(load_crawled_urls(config.RAW_LISTINGS_FILE))
    logger.info(
        "Summary: %d total links | %d newly crawled details | %d total records in %s",
        len(links),
        new_records,
        total_records,
        config.RAW_LISTINGS_FILE.relative_to(config.PROJECT_ROOT),
    )


if __name__ == "__main__":
    main()
