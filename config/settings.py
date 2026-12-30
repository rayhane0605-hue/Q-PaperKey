"""إعدادات نظام Q-PaperKey المركزية."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

APP_NAME = "Q-PaperKey"
APP_TITLE_AR = "كيُو بيبر كي — نظام التحقق التجريبي من بصمة ألياف الورق"
SYSTEM_VERSION = "1.0.0"
FINGERPRINT_ALGO_VERSION = "geo-stat-v1.0"
SIGNATURE_ALGORITHM = "ECDSA-SECP256R1-SHA256"

DATA_DIR = Path(os.getenv("QPAPERKEY_DATA_DIR", str(BASE_DIR / "data")))
SAMPLES_DIR = DATA_DIR / "samples"
CERTIFICATES_DIR = DATA_DIR / "certificates"
KEYS_DIR = Path(os.getenv("QPAPERKEY_KEYS_DIR", str(BASE_DIR / "keys")))
DB_PATH = Path(os.getenv("QPAPERKEY_DB_PATH", str(DATA_DIR / "qpaperkey_audit.db")))
ASSETS_DIR = BASE_DIR / "assets"
LOGO_PATH = ASSETS_DIR / "logo.png"
STYLE_PATH = ASSETS_DIR / "style.css"

PRIVATE_KEY_PATH = KEYS_DIR / "private_key.pem"
PUBLIC_KEY_PATH = KEYS_DIR / "public_key.pem"

ENV_PRIVATE_KEY_PEM = "QPAPERKEY_PRIVATE_KEY_PEM"
ENV_PUBLIC_KEY_PEM = "QPAPERKEY_PUBLIC_KEY_PEM"

DEFAULT_MODE = os.getenv("QPAPERKEY_MODE", "DEMO").upper()
if DEFAULT_MODE not in {"DEMO", "REAL"}:
    DEFAULT_MODE = "DEMO"

ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
MAX_UPLOAD_SIZE_MB = int(os.getenv("QPAPERKEY_MAX_UPLOAD_MB", "15"))
MAX_UPLOAD_SIZE_BYTES = MAX_UPLOAD_SIZE_MB * 1024 * 1024
MIN_IMAGE_DIM = 64
MAX_IMAGE_DIM = 6000

MIN_FIBER_LENGTH_PX = float(os.getenv("QPAPERKEY_MIN_FIBER_LENGTH_PX", "12.0"))
MIN_FIBER_AREA_PX = int(os.getenv("QPAPERKEY_MIN_FIBER_AREA_PX", "15"))
MIN_FIBERS_REQUIRED = int(os.getenv("QPAPERKEY_MIN_FIBERS_REQUIRED", "3"))

SIMILARITY_MATCH_THRESHOLD = float(os.getenv("QPAPERKEY_MATCH_THRESHOLD", "0.82"))
SIMILARITY_INCONCLUSIVE_LOW = float(os.getenv("QPAPERKEY_INCONCLUSIVE_LOW", "0.65"))

VERIFY_BASE_URL = os.getenv("QPAPERKEY_VERIFY_BASE_URL", "").strip()
DEFAULT_ISSUER = os.getenv("QPAPERKEY_DEFAULT_ISSUER", "Q-PaperKey Experimental Lab")
