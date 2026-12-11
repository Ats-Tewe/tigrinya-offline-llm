"""
============================================================
config.py
Project Configuration
============================================================
"""

from pathlib import Path

# ============================================================
# Directories
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_DIR = BASE_DIR / "input"
OUTPUT_DIR = BASE_DIR / "output"
CLEANED_DIR = BASE_DIR / "cleaned"
FAILED_DIR = BASE_DIR / "failed"
LOG_DIR = BASE_DIR / "logs"
TEMP_DIR = BASE_DIR / "temp"
DB_DIR = BASE_DIR / "db"

for folder in [
    INPUT_DIR,
    OUTPUT_DIR,
    CLEANED_DIR,
    FAILED_DIR,
    LOG_DIR,
    TEMP_DIR,
    DB_DIR,
]:
    folder.mkdir(exist_ok=True)

# ============================================================
# Google Authentication
# ============================================================

CREDENTIALS_FILE = BASE_DIR / "credentials.json"
TOKEN_FILE = BASE_DIR / "token.json"

# ============================================================
# Google Drive Folder IDs
# ============================================================

OCR_INPUT_FOLDER = "14KmCq1f0MTKq_H75Rjoz4oeix4r7XbBD"

OCR_OUTPUT_FOLDER = "1jta5oekWkviyiAYst4MP6v3YZGAUbSc2"

OCR_ARCHIVE_FOLDER = "1xVkGcv7ITaW506-oklTpstFlyvu5sVNj"