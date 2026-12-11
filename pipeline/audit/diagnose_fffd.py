"""
One-off diagnostic: does Python, running on THIS machine, actually find
U+FFFD in these files the same way it's expected to? Isolates whether
this is a file-reading/encoding issue specific to this environment.

Usage:
    python scripts/diagnose_fffd.py
"""

from pathlib import Path

ROOT = Path(__file__).parent.parent
FILES = {
    "hplt (known working)": ROOT / "data" / "Downloaded Datasets" / "Tigrinya_Native_Corpus" / "hplt" / "hplt_tigrinya.jsonl",
    "masakhanews (reports zero)": ROOT / "data" / "Downloaded Datasets" / "Tigrinya_Native_Corpus" / "masakhanews" / "masakhanews_tigrinya.jsonl",
    "wikipedia (reports zero)": ROOT / "data" / "Downloaded Datasets" / "Tigrinya_Native_Corpus" / "wikipedia" / "wikipedia_tigrinya.jsonl",
    "glocr_unsegmented (reports zero)": ROOT / "data" / "Downloaded Datasets" / "Tigrinya_Native_Corpus" / "glocr" / "glocr_unsegmented.jsonl",
}

FFFD = "\ufffd"

for label, path in FILES.items():
    print(f"=== {label} ===")
    print(f"  Path: {path}")
    print(f"  Exists: {path.exists()}")
    if not path.exists():
        continue

    # Method 1: read as raw bytes, check for the UTF-8 encoding of FFFD directly
    raw_bytes = path.read_bytes()
    fffd_utf8_bytes = FFFD.encode("utf-8")
    raw_count = raw_bytes.count(fffd_utf8_bytes)
    print(f"  Raw byte search for UTF-8-encoded FFFD: {raw_count} occurrences")

    # Method 2: open with explicit utf-8 encoding (same as the cleaning script)
    with open(path, encoding="utf-8") as f:
        content_utf8 = f.read()
    count_utf8 = content_utf8.count(FFFD)
    print(f"  open(encoding='utf-8').count(FFFD): {count_utf8}")

    # Method 3: open with NO explicit encoding (system default -- this is
    # the one most likely to differ on Windows, where the default can be
    # cp1252 rather than utf-8)
    try:
        with open(path) as f:
            content_default = f.read()
        count_default = content_default.count(FFFD)
        print(f"  open(default encoding).count(FFFD): {count_default}")
    except Exception as e:
        print(f"  open(default encoding) FAILED: {e}")

    print()

print("If 'Raw byte search' shows a nonzero count but 'utf-8' shows 0,")
print("something is altering the text between raw bytes and Python string --")
print("paste this full output back for diagnosis.")
