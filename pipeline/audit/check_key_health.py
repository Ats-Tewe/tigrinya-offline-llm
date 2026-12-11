"""
Check the health of every Gemini API key in .env individually.
=====================================================================
Standalone diagnostic, independent of key_manager.py's rotation state
(so a key marked "unavailable" from a previous run's cooldown doesn't
get skipped here -- every key gets tested fresh). Tests each key
SEQUENTIALLY with a minimal request and a small delay between calls,
specifically to get a clean, unambiguous read on each key's real
status rather than triggering more concurrent-load noise.

Categorizes each key as:
  OK                       -- responded successfully
  SERVICE_ACCOUNT_DISABLED -- 401, permanently dead, needs a new key
  PROJECT_DENIED           -- 403 "project denied access", permanently
                               dead, needs a new key/project
  QUOTA_ZERO                -- 429 with quota_limit_value=0, effectively
                               dead for this model/region until Google
                               grants real quota
  RATE_LIMITED              -- 429 WITHOUT quota_limit_value=0 -- a
                               genuine temporary per-minute throttle,
                               should recover
  OTHER_ERROR                -- anything else, printed in full for
                               manual inspection

Usage:
    python scripts/check_key_health.py
"""

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent
AI_CORPUS_EDITOR_DIR = ROOT / "AI_Corpus_Editor"
sys.path.insert(0, str(AI_CORPUS_EDITOR_DIR))

from dotenv import load_dotenv
load_dotenv(AI_CORPUS_EDITOR_DIR / ".env")

from google import genai
from google.genai import types
from config import STAGE1_MODEL


def load_keys():
    keys = []
    for i in range(1, 201):
        key = os.getenv(f"GEMINI_API_KEY_{i}")
        if key and key.strip():
            keys.append((i, key.strip()))
    return keys


def check_key(key_number, key):
    try:
        client = genai.Client(api_key=key)
        response = client.models.generate_content(
            model=STAGE1_MODEL,
            config=types.GenerateContentConfig(temperature=0.0),
            contents="Reply with exactly one word: OK",
        )
        text = getattr(response, "text", "") or ""
        return ("OK", text.strip()[:50])
    except Exception as e:
        error = str(e)
        lower = error.lower()
        if "401" in error and ("service account" in lower or "unauthenticated" in lower):
            return ("SERVICE_ACCOUNT_DISABLED", error[:200])
        if "403" in error and "denied" in lower:
            return ("PROJECT_DENIED", error[:200])
        if "429" in error and "'quota_limit_value': '0'" in error:
            return ("QUOTA_ZERO", error[:200])
        if "429" in error:
            return ("RATE_LIMITED", error[:200])
        return ("OTHER_ERROR", error[:200])


def main():
    keys = load_keys()
    print(f"Testing {len(keys)} keys sequentially (this will take a few minutes)...\n")

    results = {}
    for key_number, key in keys:
        status, detail = check_key(key_number, key)
        results.setdefault(status, []).append(key_number)
        print(f"  Key {key_number:>3}: {status}")
        time.sleep(1.5)  # small gap between checks, avoid adding its own burst load

    print("\n=== Summary ===")
    for status in ["OK", "RATE_LIMITED", "QUOTA_ZERO", "SERVICE_ACCOUNT_DISABLED", "PROJECT_DENIED", "OTHER_ERROR"]:
        nums = results.get(status, [])
        if nums:
            print(f"  {status}: {len(nums)} key(s) -- {nums}")

    healthy = len(results.get("OK", [])) + len(results.get("RATE_LIMITED", []))
    dead = len(results.get("SERVICE_ACCOUNT_DISABLED", [])) + len(results.get("PROJECT_DENIED", [])) + len(results.get("QUOTA_ZERO", []))
    print(f"\nUsable (OK or normally rate-limited): {healthy}/{len(keys)}")
    print(f"Effectively dead (permanent or zero-quota): {dead}/{len(keys)}")

    if dead > 0:
        print("\nThe dead keys' numbers are listed above. Their corresponding")
        print("GEMINI_API_KEY_N lines in .env can be removed or replaced --")
        print("the pipeline scripts will just load whatever's left.")


if __name__ == "__main__":
    main()
