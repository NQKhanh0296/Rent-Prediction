"""Extract binary amenity features from cleaned Hanoi rental listings.

Reads ``data/processed/rent_clean.csv``, matches the 10 amenity regex patterns
defined in ``config.AMENITY_KEYWORDS`` against normalized listing text
(``title``, ``description``, and ``amenities_raw``), computes ``amenity_count``,
writes the enriched table back to ``data/processed/rent_clean.csv``, and
generates ``data/processed/data_dictionary.md``.

Usage:
    python src/features.py
    python src/features.py --input data/processed/rent_clean.csv --output data/processed/rent_clean.csv
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import re
import sys
from typing import Any

import pandas as pd
from unidecode import unidecode

# Allow running both as `python src/features.py` and `python -m src.features`.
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
# Amenity regex patterns and metadata
# ---------------------------------------------------------------------------

AMENITY_COLUMNS: list[str] = list(config.AMENITY_KEYWORDS.keys())

_COMPILED_PATTERNS: dict[str, re.Pattern[str]] = {
    name: re.compile(pattern) for name, pattern in config.AMENITY_KEYWORDS.items()
}

# Skip negation scrubbing for flags whose own definition is already negative/autonomous.
_SKIP_NEGATION: set[str] = {"khong_chung_chu", "gio_tu_do"}


def _strip_outer_word_boundaries(pattern: str) -> str:
    """Strip leading/trailing \\b tokens so a pattern can be embedded safely."""
    inner = pattern
    if inner.startswith(r"\b"):
        inner = inner[2:]
    if inner.endswith(r"\b"):
        inner = inner[:-2]
    return inner


_NEGATION_PATTERNS: dict[str, re.Pattern[str]] = {
    name: re.compile(
        rf"\b(?:khong|ko|k|chua)\s+(?:co\s+)?(?:{_strip_outer_word_boundaries(pattern)})\b"
    )
    for name, pattern in config.AMENITY_KEYWORDS.items()
    if name not in _SKIP_NEGATION
}

COLUMN_METADATA: dict[str, tuple[str, str]] = {
    "listing_id": ("Định danh", "Mã tin đăng gốc trên phongtro123.com (nếu trích được từ URL)."),
    "url": ("Định danh", "Đường dẫn trang chi tiết tin đăng."),
    "title": ("Văn bản", "Tiêu đề tin đăng (đã xóa số điện thoại)."),
    "district": ("Vị trí", "Tên quận/huyện/thị xã chuẩn hóa thuộc Hà Nội (24 đơn vị có dữ liệu)."),
    "is_urban": ("Vị trí", "Cờ nội thành: 1 = 12 quận nội thành, 0 = huyện/thị xã ngoại thành."),
    "address_raw": ("Vị trí", "Địa chỉ chi tiết của phòng trọ (đã xóa số điện thoại)."),
    "price_vnd": ("Mục tiêu", "Giá thuê hàng tháng (đơn vị: VNĐ)."),
    "price_million": ("Mục tiêu", "Giá thuê hàng tháng (đơn vị: triệu đồng) — biến mục tiêu chính."),
    "area_m2": ("Đặc trưng số", "Diện tích phòng (đơn vị: m²)."),
    "price_per_m2": ("Dẫn xuất", "Đơn giá thuê theo diện tích = price_vnd / area_m2 (VNĐ/m², không dùng làm feature khi dự đoán giá để tránh rò rỉ dữ liệu)."),
    "khep_kin": ("Tiện ích (nhị phân)", "1 nếu phòng khép kín / vệ sinh riêng, 0 nếu không đề cập hoặc phủ định."),
    "dieu_hoa": ("Tiện ích (nhị phân)", "1 nếu có điều hòa / máy lạnh, 0 nếu không đề cập hoặc phủ định."),
    "nong_lanh": ("Tiện ích (nhị phân)", "1 nếu có bình nóng lạnh, 0 nếu không đề cập hoặc phủ định."),
    "gac_xep": ("Tiện ích (nhị phân)", "1 nếu có gác xép / gác lửng / có gác, 0 nếu không đề cập hoặc phủ định."),
    "noi_that": ("Tiện ích (nhị phân)", "1 nếu có nội thất (đầy đủ / full đồ / cơ bản), 0 nếu không đề cập hoặc phủ định."),
    "may_giat": ("Tiện ích (nhị phân)", "1 nếu có máy giặt, 0 nếu không đề cập hoặc phủ định."),
    "khong_chung_chu": ("Tiện ích (nhị phân)", "1 nếu không chung chủ / riêng chủ, 0 nếu không đề cập."),
    "gio_tu_do": ("Tiện ích (nhị phân)", "1 nếu giờ giấc tự do, 0 nếu không đề cập."),
    "thang_may": ("Tiện ích (nhị phân)", "1 nếu có thang máy, 0 nếu không đề cập hoặc phủ định."),
    "ban_cong": ("Tiện ích (nhị phân)", "1 nếu có ban công / logia, 0 nếu không đề cập hoặc phủ định."),
    "amenity_count": ("Đặc trưng số", "Tổng số tiện ích được ghi nhận trong 10 cờ tiện ích (từ 0 đến 10)."),
    "amenities_raw": ("Văn bản", "Các thẻ tiện ích nổi bật (tích xanh) cào trực tiếp từ trang chi tiết, nối bằng ' | '."),
    "description": ("Văn bản", "Nội dung mô tả chi tiết tin đăng (đã xóa số điện thoại)."),
    "posted_at": ("Thời gian", "Thời điểm đăng tin (định dạng ISO 8601 từ JSON-LD)."),
    "updated_at": ("Thời gian", "Thời điểm cập nhật gần nhất (định dạng ISO 8601 từ JSON-LD)."),
    "crawled_at": ("Thời gian", "Thời điểm thu thập tin đăng."),
}

_TRAILING_COLUMNS: list[str] = [
    "amenities_raw",
    "description",
    "posted_at",
    "updated_at",
    "crawled_at",
]


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------


def normalize_text(text: Any) -> str:
    """Lowercase, remove Vietnamese accents, and collapse whitespace."""
    if text is None or (not isinstance(text, str) and pd.isna(text)):
        return ""
    return re.sub(r"\s+", " ", unidecode(str(text)).lower()).strip()


def _order_columns(df: pd.DataFrame) -> list[str]:
    """Place extracted amenity columns right after price_per_m2, keeping extras."""
    new_cols = [*AMENITY_COLUMNS, "amenity_count"]
    existing_without_new = [c for c in df.columns if c not in new_cols]

    if "price_per_m2" in existing_without_new:
        insert_idx = existing_without_new.index("price_per_m2") + 1
        ordered = (
            existing_without_new[:insert_idx]
            + new_cols
            + existing_without_new[insert_idx:]
        )
    else:
        head = [c for c in existing_without_new if c not in _TRAILING_COLUMNS]
        tail = [c for c in _TRAILING_COLUMNS if c in existing_without_new]
        ordered = head + new_cols + tail

    return ordered


def extract_amenity_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Add or overwrite the 10 binary amenity flags and amenity_count."""
    result = df.copy()

    title_series = result["title"] if "title" in result.columns else pd.Series("", index=result.index)
    desc_series = (
        result["description"] if "description" in result.columns else pd.Series("", index=result.index)
    )
    tag_series = (
        result["amenities_raw"] if "amenities_raw" in result.columns else pd.Series("", index=result.index)
    )

    free_texts = [
        normalize_text(f"{'' if pd.isna(t) else t} {'' if pd.isna(d) else d}")
        for t, d in zip(title_series, desc_series)
    ]
    tag_texts = [normalize_text(tag) for tag in tag_series]

    for col in AMENITY_COLUMNS:
        pattern = _COMPILED_PATTERNS[col]
        neg_pattern = _NEGATION_PATTERNS.get(col)
        values: list[int] = []

        for free_text, tag_text in zip(free_texts, tag_texts):
            # Only scrub negations in free text; amenities_raw stores checked tags only.
            cleaned_free = neg_pattern.sub(" ", free_text) if neg_pattern is not None else free_text
            matched = bool(pattern.search(cleaned_free) or pattern.search(tag_text))
            values.append(1 if matched else 0)

        result[col] = pd.Series(values, index=result.index, dtype="int64")

    result["amenity_count"] = result[AMENITY_COLUMNS].sum(axis=1).astype("int64")

    return result[_order_columns(result)].copy()


# ---------------------------------------------------------------------------
# Data dictionary generation
# ---------------------------------------------------------------------------


def _escape_md_cell(value: str) -> str:
    """Escape pipe characters so strings render safely inside Markdown tables."""
    return value.replace("|", r"\|")


def build_data_dictionary(df: pd.DataFrame) -> str:
    """Build a Vietnamese Markdown data dictionary for the processed dataset."""
    lines: list[str] = [
        "# Từ điển dữ liệu (`rent_clean.csv`)",
        "",
        "## Tổng quan",
        "",
        "- **Nguồn dữ liệu:** `phongtro123.com` (tin cho thuê phòng trọ khu vực Hà Nội).",
        f"- **Quy mô:** **{len(df):,}** dòng × **{len(df.columns)}** cột.",
        "- **Luồng tạo dữ liệu:** `src/crawl.py` (`data/raw/listings.jsonl`) → `src/clean.py` (`data/interim/rent_interim.csv` → `data/processed/rent_clean.csv`) → `src/features.py` (trích đặc trưng tiện ích và sinh tài liệu này).",
        "",
        "## 1. Mô tả các cột dữ liệu",
        "",
        "| Tên cột | Kiểu dữ liệu | Nhóm | Giá trị thiếu | Mô tả |",
        "|---|---|---|---:|---|",
    ]

    for col in df.columns:
        dtype_str = str(df[col].dtype)
        missing_count = int(df[col].isna().sum())
        group, desc = COLUMN_METADATA.get(col, ("Khác", "Cột dữ liệu bổ sung."))
        lines.append(
            f"| `{col}` | `{dtype_str}` | {group} | {missing_count} | {_escape_md_cell(desc)} |"
        )

    lines.extend(
        [
            "",
            "## 2. Thống kê 10 đặc trưng tiện ích",
            "",
            "| Đặc trưng | Số tin có (`=1`) | Tỷ lệ (%) | Giá TB khi có (triệu) | Giá TB khi không (triệu) | Regex (`config.py`) |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )

    has_price = "price_million" in df.columns
    n_rows = len(df)

    for col in AMENITY_COLUMNS:
        if col not in df.columns:
            continue
        series = df[col]
        pos_count = int((series == 1).sum())
        pos_pct = (pos_count / n_rows * 100.0) if n_rows > 0 else 0.0
        if has_price:
            p1 = df.loc[series == 1, "price_million"].mean()
            p0 = df.loc[series == 0, "price_million"].mean()
            p1_str = f"{p1:.2f}" if pd.notna(p1) else "N/A"
            p0_str = f"{p0:.2f}" if pd.notna(p0) else "N/A"
        else:
            p1_str = "N/A"
            p0_str = "N/A"
        regex_str = _escape_md_cell(config.AMENITY_KEYWORDS[col])
        lines.append(
            f"| `{col}` | {pos_count:,} | {pos_pct:.1f}% | {p1_str} | {p0_str} | `{regex_str}` |"
        )

    lines.extend(
        [
            "",
            "## 3. Lưu ý tái lập và quyền riêng tư",
            "",
            "- Toàn bộ số điện thoại trong `title`, `address_raw`, `description` đã được xóa ở bước `src/clean.py`; thông tin liên hệ (`telephone`, `author`) bị bỏ qua ngay từ `src/crawl.py`.",
            "- Dữ liệu đã được **loại trùng trước khi chia train/test** (theo `url`, `listing_id` khác rỗng và bộ tiêu đề chuẩn hóa + giá + diện tích).",
            "- Không sử dụng `price_vnd` hay `price_per_m2` làm đặc trưng đầu vào khi dự đoán `price_million` để tránh rò rỉ dữ liệu mục tiêu (*target leakage*).",
            "- Khi mô tả tự do (`title` + `description`) chứa cụm phủ định như *\"không thang máy\"*, *\"ko có điều hòa\"*, cụm phủ định được loại trước khi khớp regex; các thẻ tích xanh trong `amenities_raw` được giữ nguyên.",
            "",
        ]
    )

    return "\n".join(lines)


def write_data_dictionary(df: pd.DataFrame, path: Path) -> None:
    """Write the generated Markdown data dictionary using UTF-8 encoding."""
    content = build_data_dictionary(df)
    path.write_text(content, encoding="utf-8")
    logger.info("Saved data dictionary to %s", path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Extract binary amenity features and generate data_dictionary.md."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=config.PROCESSED_DATA_FILE,
        help="Path to cleaned input CSV file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=config.PROCESSED_DATA_FILE,
        help="Path to enriched output CSV file.",
    )
    parser.add_argument(
        "--dictionary-output",
        type=Path,
        default=config.DATA_DICTIONARY_FILE,
        help="Path to output Markdown data dictionary file.",
    )
    return parser.parse_args()


def main() -> None:
    """Run amenity feature extraction and write the data dictionary."""
    args = parse_args()
    config.ensure_dirs()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.dictionary_output.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.input, encoding="utf-8-sig")
    logger.info("Loaded %d rows x %d columns from %s", len(df), len(df.columns), args.input)

    enriched_df = extract_amenity_flags(df)
    enriched_df.to_csv(args.output, index=False, encoding="utf-8-sig")
    logger.info(
        "Saved enriched dataset (%d rows x %d columns) to %s",
        len(enriched_df),
        len(enriched_df.columns),
        args.output,
    )

    write_data_dictionary(enriched_df, args.dictionary_output)

    rates_summary = ", ".join(
        f"{col}={enriched_df[col].mean() * 100:.1f}%" for col in AMENITY_COLUMNS
    )
    logger.info(
        "Summary: mean amenity_count=%.2f | %s",
        enriched_df["amenity_count"].mean(),
        rates_summary,
    )


if __name__ == "__main__":
    main()
