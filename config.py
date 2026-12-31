"""Project-wide configuration: paths, random seed, crawler settings, and domain constants."""

from pathlib import Path

# ---------------------------------------------------------------------------
# Project directories (relative to repo root for cross-platform portability)
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
INTERIM_DATA_DIR: Path = DATA_DIR / "interim"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"

MODELS_DIR: Path = PROJECT_ROOT / "models"

RESULTS_DIR: Path = PROJECT_ROOT / "results"
FIGURES_DIR: Path = RESULTS_DIR / "figures"
TABLES_DIR: Path = RESULTS_DIR / "tables"

# ---------------------------------------------------------------------------
# Standard file paths (one-way data flow: raw -> interim -> processed)
# ---------------------------------------------------------------------------
LINKS_FILE: Path = RAW_DATA_DIR / "links.txt"
RAW_LISTINGS_FILE: Path = RAW_DATA_DIR / "listings.jsonl"
INTERIM_DATA_FILE: Path = INTERIM_DATA_DIR / "rent_interim.csv"
PROCESSED_DATA_FILE: Path = PROCESSED_DATA_DIR / "rent_clean.csv"
DATA_DICTIONARY_FILE: Path = PROCESSED_DATA_DIR / "data_dictionary.md"

BEST_MODEL_FILE: Path = MODELS_DIR / "best_model.joblib"
KMEANS_MODEL_FILE: Path = MODELS_DIR / "kmeans.joblib"

RESULTS_TABLE_FILE: Path = TABLES_DIR / "results.csv"
ABLATION_TABLE_FILE: Path = TABLES_DIR / "ablation.csv"

# ---------------------------------------------------------------------------
# Reproducibility & modeling settings
# ---------------------------------------------------------------------------
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.2
CV_FOLDS: int = 5

# ---------------------------------------------------------------------------
# Crawler settings (phongtro123.com - Hanoi rental rooms)
# ---------------------------------------------------------------------------
BASE_URL: str = "https://phongtro123.com"
LIST_URL: str = f"{BASE_URL}/tinh-thanh/ha-noi"
USER_AGENT: str = "Mozilla/5.0 (compatible; it3190-student-project/1.0; educational use)"
REQUEST_HEADERS: dict[str, str] = {
    "User-Agent": USER_AGENT,
    "Accept-Language": "vi",
}
CRAWL_DELAY: float = 1.5  # seconds between requests
REQUEST_TIMEOUT: int = 20  # seconds
DEFAULT_MAX_PAGES: int = 200  # ~20 listings/page -> ~4,000 listings

# ---------------------------------------------------------------------------
# Cleaning bounds (realistic Hanoi rental room ranges)
# ---------------------------------------------------------------------------
MIN_PRICE_VND: int = 500_000
MAX_PRICE_VND: int = 20_000_000
MIN_AREA_M2: float = 8.0
MAX_AREA_M2: float = 100.0

# ---------------------------------------------------------------------------
# Hanoi administrative divisions (12 urban districts, 17 rural districts, 1 town)
# Canonical names used after normalizing raw district/address strings.
# ---------------------------------------------------------------------------
HANOI_URBAN_DISTRICTS: list[str] = [
    "Ba Đình",
    "Bắc Từ Liêm",
    "Cầu Giấy",
    "Đống Đa",
    "Hà Đông",
    "Hai Bà Trưng",
    "Hoàn Kiếm",
    "Hoàng Mai",
    "Long Biên",
    "Nam Từ Liêm",
    "Tây Hồ",
    "Thanh Xuân",
]

HANOI_SUBURBAN_DISTRICTS: list[str] = [
    "Ba Vì",
    "Chương Mỹ",
    "Đan Phượng",
    "Đông Anh",
    "Gia Lâm",
    "Hoài Đức",
    "Mê Linh",
    "Mỹ Đức",
    "Phú Xuyên",
    "Phúc Thọ",
    "Quốc Oai",
    "Sóc Sơn",
    "Sơn Tây",
    "Thạch Thất",
    "Thanh Oai",
    "Thanh Trì",
    "Thường Tín",
    "Ứng Hòa",
]

HANOI_DISTRICTS: list[str] = HANOI_URBAN_DISTRICTS + HANOI_SUBURBAN_DISTRICTS

# ---------------------------------------------------------------------------
# Amenity regex patterns (applied on lowercased, unidecode-normalized text)
# ---------------------------------------------------------------------------
AMENITY_KEYWORDS: dict[str, str] = {
    "khep_kin": r"\b(khep kin|wc rieng|ve sinh rieng|nvs rieng|nha ve sinh rieng)\b",
    "dieu_hoa": r"\b(dieu hoa|may lanh)\b",
    "nong_lanh": r"\b(nong lanh|binh nong lanh)\b",
    "gac_xep": r"\b(gac xep|gac lung|co gac|phong lung)\b",
    "noi_that": r"\b(day du noi that|full noi that|full do|du do|co noi that|noi that co ban)\b",
    "may_giat": r"\b(may giat)\b",
    "khong_chung_chu": r"\b(khong chung chu|ko chung chu|k chung chu|rieng chu)\b",
    "gio_tu_do": r"\b(gio giac tu do|gio tu do|tu do gio giac|ra vao tu do)\b",
    "thang_may": r"\b(thang may)\b",
    "ban_cong": r"\b(ban cong|lo gia|logia)\b",
}

# ---------------------------------------------------------------------------
# Modeling columns (shared by train.py, evaluate.py and the Streamlit app)
# Excluded on purpose:
#   - price_vnd, price_per_m2 : derived from the target -> target leakage
#   - is_urban                : fully determined by district -> redundant
#   - amenity_count           : sum of the 10 amenity flags -> redundant
#   - url, listing_id, raw text and date columns : identifiers / unstructured
# ---------------------------------------------------------------------------
TARGET_COL: str = "price_million"
NUMERIC_FEATURES: list[str] = ["area_m2"]
CATEGORICAL_FEATURES: list[str] = ["district"]
BINARY_FEATURES: list[str] = list(AMENITY_KEYWORDS.keys())
FEATURE_COLS: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES

CLUSTER_FEATURES: list[str] = [
    "price_million",
    "area_m2",
    "amenity_count",
    "thang_may",
    "is_urban",
]

def ensure_dirs() -> None:
    """Create standard project output directories if they do not exist."""
    for directory in (
        RAW_DATA_DIR,
        INTERIM_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODELS_DIR,
        FIGURES_DIR,
        TABLES_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
