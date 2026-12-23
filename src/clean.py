"""Clean raw Hanoi rental listings into interim and processed CSV datasets.

Implements the one-way data pipeline:
    data/raw/listings.jsonl -> data/interim/rent_interim.csv -> data/processed/rent_clean.csv

Steps:
1. Parse price and area text into numeric values, normalize district names to
   canonical Hanoi divisions, and mask phone numbers (interim output, no rows dropped).
2. Drop records with missing core fields (price, area, district).
3. Deduplicate by URL, non-empty listing_id, and normalized (title, price, area).
4. Filter unrealistic values using domain bounds from ``config.py`` and IQR bounds.

Usage:
    python src/clean.py
    python src/clean.py --iqr-factor 1.5
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np
import pandas as pd
from unidecode import unidecode

# Allow running both as `python src/clean.py` and `python -m src.clean`.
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

# ---------------------------------------------------------------------------
# Regex patterns and lookup tables
# ---------------------------------------------------------------------------

# Match Vietnamese mobile (03/05/07/08/09 + 8 digits) and landline (02x + 8 digits),
# with optional +84/0 prefix. Using [.\- ]? avoids matching across newlines and prevents
# false positives on price ranges like "3.000.000 - 4.300.000".
_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+?84|0)[.\- ]?(?:[35789](?:[.\- ]?\d){8}|2\d(?:[.\- ]?\d){8})(?!\d)"
)

_PRICE_TR_SHORT_RE = re.compile(r"(\d+)\s*(?:trieu|tr)\s*(\d+)\b")
_PRICE_TRIEU_RE = re.compile(r"([\d.,]+)\s*(?:trieu|tr)\b")
_PRICE_K_RE = re.compile(r"([\d.,]+)\s*(?:nghin|ngan|k)\b")
_PRICE_DONG_RE = re.compile(r"([\d.,]+)\s*(?:dong|vnd|d)\b")

_AREA_RE = re.compile(r"([\d.,]+)\s*m\s*[2²]?", re.IGNORECASE)
_DISTRICT_PREFIX_RE = re.compile(r"^(?:quan|huyen|thi xa|tp\.?|thanh pho)\s+")

_DISTRICT_CANONICAL_MAP: dict[str, str] = {
    unidecode(name).lower(): name for name in config.HANOI_DISTRICTS
}
_DISTRICT_SEARCH_ORDER: list[tuple[str, str]] = sorted(
    _DISTRICT_CANONICAL_MAP.items(), key=lambda kv: len(kv[0]), reverse=True
)
_DISTRICT_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(rf"\b{re.escape(norm_name)}\b"), canonical)
    for norm_name, canonical in _DISTRICT_SEARCH_ORDER
]
_URBAN_DISTRICTS: set[str] = set(config.HANOI_URBAN_DISTRICTS)

INTERIM_COLUMNS: list[str] = [
    "listing_id",
    "url",
    "title",
    "district",
    "is_urban",
    "address_raw",
    "price_vnd",
    "area_m2",
    "price_text",
    "area_text",
    "district_raw",
    "amenities_raw",
    "description",
    "posted_at",
    "updated_at",
    "crawled_at",
]

PROCESSED_COLUMNS: list[str] = [
    "listing_id",
    "url",
    "title",
    "district",
    "is_urban",
    "address_raw",
    "price_vnd",
    "price_million",
    "area_m2",
    "price_per_m2",
    "amenities_raw",
    "description",
    "posted_at",
    "updated_at",
    "crawled_at",
]


# ---------------------------------------------------------------------------
# Field-level parsing and privacy helpers
# ---------------------------------------------------------------------------


def load_raw_listings(path: Path) -> pd.DataFrame:
    """Load raw JSONL listing records into a DataFrame, skipping bad lines."""
    records: list[dict[str, Any]] = []
    skipped = 0
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                logger.warning("Skipping corrupted JSONL line %d in %s", line_no, path)
                skipped += 1
                continue
            if isinstance(obj, dict):
                records.append(obj)
            else:
                logger.warning("Skipping non-object JSONL line %d in %s", line_no, path)
                skipped += 1

    logger.info("Loaded %d raw records from %s (skipped %d bad lines).", len(records), path, skipped)
    return pd.DataFrame(records)


def mask_phone_numbers(text: Any) -> str:
    """Remove Vietnamese phone numbers while preserving line breaks."""
    if not isinstance(text, str):
        return ""
    masked = _PHONE_RE.sub(" ", text)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in masked.splitlines()]
    return "\n".join(line for line in lines if line).strip()


def _parse_decimal_str(raw: str) -> float | None:
    """Parse a number string with Vietnamese/English decimal separators."""
    s = raw.strip().strip(".,")
    if not s:
        return None
    if "." in s and "," in s:
        # Assume the last separator is the decimal point.
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif s.count(".") > 1:
        s = s.replace(".", "")
    elif s.count(",") > 1:
        s = s.replace(",", "")
    else:
        s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


def parse_price_vnd(price_text: Any, price_vnd_raw: Any = None) -> float:
    """Parse rental price text into monthly VND, returning NaN when invalid."""
    if isinstance(price_text, str) and price_text.strip():
        norm = unidecode(price_text).lower().strip()
        # Reject negotiable or per-m2 prices instead of falling back to price_vnd_raw.
        if "thoa thuan" in norm or "/m2" in norm or "/m^2" in norm:
            return np.nan

        match = _PRICE_TR_SHORT_RE.search(norm)
        if match:
            whole = int(match.group(1))
            frac = match.group(2)
            return float(round((whole + int(frac) / (10 ** len(frac))) * 1_000_000))

        match = _PRICE_TRIEU_RE.search(norm)
        if match:
            val = _parse_decimal_str(match.group(1))
            if val is not None and val > 0:
                return float(round(val * 1_000_000))

        match = _PRICE_K_RE.search(norm)
        if match:
            val = _parse_decimal_str(match.group(1))
            if val is not None and val > 0:
                return float(round(val * 1_000))

        match = _PRICE_DONG_RE.search(norm)
        if match:
            digits = re.sub(r"[.,]", "", match.group(1))
            if digits.isdigit() and int(digits) > 0:
                return float(int(digits))

        return np.nan

    # Fallback to numeric JSON-LD price only when price_text is missing/empty.
    if price_vnd_raw is not None and not pd.isna(price_vnd_raw):
        try:
            val = float(str(price_vnd_raw).strip())
            if val > 0:
                return float(round(val))
        except ValueError:
            return np.nan
    return np.nan


def parse_area_m2(area_text: Any) -> float:
    """Parse area text (e.g. '25 m2', '22,5 m²') into a positive float."""
    if not isinstance(area_text, str):
        return np.nan
    match = _AREA_RE.search(area_text)
    if not match:
        return np.nan
    val = _parse_decimal_str(match.group(1))
    if val is None or val <= 0:
        return np.nan
    return round(val, 2)


def normalize_district(district_raw: Any, address_raw: Any = None) -> str | None:
    """Map raw district or address text to a canonical Hanoi division name."""
    if isinstance(district_raw, str) and district_raw.strip():
        norm = unidecode(district_raw).lower().strip()
        norm = _DISTRICT_PREFIX_RE.sub("", norm).strip()
        if norm in _DISTRICT_CANONICAL_MAP:
            return _DISTRICT_CANONICAL_MAP[norm]

    if isinstance(address_raw, str) and address_raw.strip():
        norm_addr = unidecode(address_raw).lower()
        for pattern, canonical in _DISTRICT_PATTERNS:
            if pattern.search(norm_addr):
                return canonical

    return None


def format_amenities(amenities: Any) -> str:
    """Join a list of amenity labels into a single pipe-separated string."""
    if not isinstance(amenities, list):
        return ""
    cleaned = [str(item).strip() for item in amenities if str(item).strip()]
    return " | ".join(cleaned)


def _normalize_title_key(title: Any) -> str:
    """Normalize a listing title for duplicate detection."""
    if not isinstance(title, str):
        return ""
    return re.sub(r"\s+", " ", unidecode(title).lower()).strip()


# ---------------------------------------------------------------------------
# Pipeline stages
# ---------------------------------------------------------------------------


def build_interim_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Parse fields and mask phone numbers without dropping any rows."""
    interim = pd.DataFrame(index=raw_df.index)

    interim["listing_id"] = raw_df.get("listing_id")
    interim["url"] = raw_df.get("url")
    interim["title"] = raw_df.get("title", pd.Series("", index=raw_df.index)).map(mask_phone_numbers)
    interim["address_raw"] = raw_df.get("address_raw", pd.Series("", index=raw_df.index)).map(
        mask_phone_numbers
    )
    interim["description"] = raw_df.get("description", pd.Series("", index=raw_df.index)).map(
        mask_phone_numbers
    )

    price_text_col = raw_df.get("price_text", pd.Series(np.nan, index=raw_df.index))
    price_raw_col = raw_df.get("price_vnd_raw", pd.Series(np.nan, index=raw_df.index))
    interim["price_vnd"] = [
        parse_price_vnd(p_text, p_raw)
        for p_text, p_raw in zip(price_text_col, price_raw_col)
    ]

    interim["area_m2"] = raw_df.get("area_text", pd.Series(np.nan, index=raw_df.index)).map(
        parse_area_m2
    )

    district_raw_col = raw_df.get("district_raw", pd.Series(None, index=raw_df.index))
    interim["district"] = [
        normalize_district(d_raw, addr)
        for d_raw, addr in zip(district_raw_col, interim["address_raw"])
    ]
    interim["is_urban"] = pd.array(
        [
            pd.NA if d is None else (1 if d in _URBAN_DISTRICTS else 0)
            for d in interim["district"]
        ],
        dtype="Int64",
    )

    interim["price_text"] = raw_df.get("price_text")
    interim["area_text"] = raw_df.get("area_text")
    interim["district_raw"] = raw_df.get("district_raw")
    interim["amenities_raw"] = (
        raw_df["amenities"].map(format_amenities)
        if "amenities" in raw_df.columns
        else ""
    )
    interim["posted_at"] = raw_df.get("posted_at")
    interim["updated_at"] = raw_df.get("updated_at")
    interim["crawled_at"] = raw_df.get("crawled_at")

    return interim[INTERIM_COLUMNS].copy()


def deduplicate_listings(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Remove duplicate listings by URL, non-empty listing_id, and normalized content."""
    result = df.copy()

    before_url = len(result)
    result = result.drop_duplicates(subset=["url"], keep="first")
    dup_url = before_url - len(result)

    before_id = len(result)
    id_series = result["listing_id"].astype("string").str.strip()
    has_id = id_series.notna() & (id_series != "")
    is_dup_id = has_id & id_series.duplicated(keep="first")
    result = result.loc[~is_dup_id].copy()
    dup_listing_id = before_id - len(result)

    before_content = len(result)
    result["_title_norm"] = result["title"].map(_normalize_title_key)
    result = result.drop_duplicates(subset=["_title_norm", "price_vnd", "area_m2"], keep="first")
    result = result.drop(columns=["_title_norm"])
    dup_content = before_content - len(result)

    stats = {
        "dup_url": dup_url,
        "dup_listing_id": dup_listing_id,
        "dup_content": dup_content,
    }
    return result, stats


def filter_outliers(
    df: pd.DataFrame,
    iqr_factor: float = 1.5,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Filter unrealistic listings using domain bounds followed by IQR bounds."""
    before_domain = len(df)
    domain_mask = (
        df["price_vnd"].between(config.MIN_PRICE_VND, config.MAX_PRICE_VND)
        & df["area_m2"].between(config.MIN_AREA_M2, config.MAX_AREA_M2)
    )
    bounded = df.loc[domain_mask].copy()
    dropped_domain = before_domain - len(bounded)

    bounded["price_million"] = (bounded["price_vnd"] / 1_000_000).round(3)
    bounded["price_per_m2"] = (bounded["price_vnd"] / bounded["area_m2"]).round(0)

    # Compute IQR fences on the post-domain-bounds DataFrame before dropping any row.
    combined_iqr_mask = pd.Series(True, index=bounded.index)
    iqr_details: dict[str, dict[str, float | int]] = {}

    for col in ("price_vnd", "area_m2", "price_per_m2"):
        q1, q3 = bounded[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower = float(q1 - iqr_factor * iqr)
        upper = float(q3 + iqr_factor * iqr)
        col_mask = bounded[col].between(lower, upper)
        col_dropped = int((~col_mask).sum())
        logger.info(
            "IQR filter on %s (k=%.2f): [%.1f, %.1f] -> %d outliers",
            col,
            iqr_factor,
            lower,
            upper,
            col_dropped,
        )
        iqr_details[col] = {
            "q1": float(q1),
            "q3": float(q3),
            "lower": lower,
            "upper": upper,
            "dropped": col_dropped,
        }
        combined_iqr_mask &= col_mask

    filtered = bounded.loc[combined_iqr_mask].copy()
    dropped_iqr_total = len(bounded) - len(filtered)

    stats: dict[str, Any] = {
        "dropped_domain_bounds": dropped_domain,
        "dropped_iqr_total": dropped_iqr_total,
        "iqr_factor": iqr_factor,
        "iqr_details": iqr_details,
    }
    return filtered, stats


def clean_dataset(
    interim_df: pd.DataFrame,
    iqr_factor: float = 1.5,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Produce the final cleaned DataFrame from the interim DataFrame."""
    before_missing = len(interim_df)
    valid = interim_df.dropna(subset=["price_vnd", "area_m2", "district"]).copy()
    dropped_missing = before_missing - len(valid)

    deduped, dedup_stats = deduplicate_listings(valid)
    filtered, outlier_stats = filter_outliers(deduped, iqr_factor=iqr_factor)

    filtered["price_vnd"] = filtered["price_vnd"].round(0).astype("int64")
    filtered["price_per_m2"] = filtered["price_per_m2"].round(0).astype("int64")
    filtered["is_urban"] = filtered["is_urban"].astype("int64")
    filtered["area_m2"] = filtered["area_m2"].astype("float64").round(2)

    cleaned = filtered[PROCESSED_COLUMNS].reset_index(drop=True)

    stats: dict[str, Any] = {
        "raw_rows": len(interim_df),
        "dropped_missing": dropped_missing,
        **dedup_stats,
        **outlier_stats,
        "final_rows": len(cleaned),
    }
    return cleaned, stats


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Clean raw Hanoi rental listings into interim and processed CSVs."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=config.RAW_LISTINGS_FILE,
        help="Path to raw listings JSONL file.",
    )
    parser.add_argument(
        "--interim-output",
        type=Path,
        default=config.INTERIM_DATA_FILE,
        help="Path to output interim CSV file.",
    )
    parser.add_argument(
        "--processed-output",
        type=Path,
        default=config.PROCESSED_DATA_FILE,
        help="Path to output processed CSV file.",
    )
    parser.add_argument(
        "--iqr-factor",
        type=float,
        default=1.5,
        help="IQR multiplier for outlier filtering (default: 1.5).",
    )
    return parser.parse_args()


def main() -> None:
    """Run the full raw -> interim -> processed cleaning pipeline."""
    args = parse_args()
    config.ensure_dirs()
    args.interim_output.parent.mkdir(parents=True, exist_ok=True)
    args.processed_output.parent.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw_listings(args.input)
    interim_df = build_interim_dataframe(raw_df)
    interim_df.to_csv(args.interim_output, index=False, encoding="utf-8-sig")
    logger.info("Saved interim dataset (%d rows) to %s", len(interim_df), args.interim_output)

    cleaned_df, stats = clean_dataset(interim_df, iqr_factor=args.iqr_factor)
    cleaned_df.to_csv(args.processed_output, index=False, encoding="utf-8-sig")
    logger.info("Saved processed dataset (%d rows) to %s", len(cleaned_df), args.processed_output)

    logger.info(
        "Summary: raw=%d | -missing=%d | -dup_url=%d | -dup_id=%d | -dup_content=%d | "
        "-domain_bounds=%d | -iqr=%d | final=%d",
        stats["raw_rows"],
        stats["dropped_missing"],
        stats["dup_url"],
        stats["dup_listing_id"],
        stats["dup_content"],
        stats["dropped_domain_bounds"],
        stats["dropped_iqr_total"],
        stats["final_rows"],
    )


if __name__ == "__main__":
    main()
