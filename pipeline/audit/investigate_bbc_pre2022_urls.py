"""
Diagnostic: Why Is There No Archived BBC Tigrinya Content Before 2022?
=========================================================================
`clean_amharic_ocr`'s Wayback Machine CDX query found ZERO archived URLs for
bbc.com/tigrinya/* across every year from 2010 through 2021, then
suddenly found thousands starting in 2022. This script investigates
WHY, rather than assuming the gap means "no content existed."

Hypothesis being tested: BBC migrated most international-language
services from the bbc.co.uk domain to bbc.com as part of a rebrand,
plausibly around 2018-2019 (exact year not independently confirmed
here -- this script's job is to find out, not assume). If BBC
Tigrinya lived under bbc.co.uk/tigrinya/... before that migration,
querying only bbc.com/tigrinya/... would explain the 2010-2021 gap
completely -- it wouldn't mean no content existed, just that we were
looking at the wrong domain for those years.

This is READ-ONLY and does not touch, modify, or interfere with
`clean_amharic_ocr` or its output files in any way. Safe to run in a separate
terminal while `clean_amharic_ocr`'s main scrape is still in progress -- it
only makes small requests to the Wayback Availability API (a single
lightweight lookup per check), not the heavier CDX search endpoint
`clean_amharic_ocr` uses.

Usage:
    python scripts/investigate_bbc_pre2022_urls.py
"""

import requests
import time

AVAILABILITY_API = "http://archive.org/wayback/available"

# Candidate domain/path combinations to test -- covers the bbc.co.uk
# hypothesis plus a couple of plausible variants, without assuming
# any single one is correct.
CANDIDATES = [
    "bbc.co.uk/tigrinya",
    "www.bbc.co.uk/tigrinya",
    "bbc.co.uk/tigrinya/",
    "bbc.com/tigrinya",  # known-good control, for comparison
]

# Sample dates to probe -- spread across the "missing" 2010-2021 window,
# plus one known-good 2023 date as a sanity check on the API itself.
PROBE_DATES = [
    "20100101",
    "20130101",
    "20160101",
    "20180101",
    "20190101",
    "20200101",
    "20210101",
    "20230101",  # control: should find something, confirms API works
]


def check_availability(url: str, timestamp: str):
    try:
        r = requests.get(
            AVAILABILITY_API,
            params={"url": url, "timestamp": timestamp},
            timeout=20,
        )
        r.raise_for_status()
        data = r.json()
        snapshot = data.get("archived_snapshots", {}).get("closest")
        return snapshot
    except Exception as e:
        print(f"    [WARN] Request failed: {e}")
        return None


def main():
    print("=" * 70)
    print("Investigating: why no archived BBC Tigrinya content 2010-2021?")
    print("=" * 70)

    for candidate in CANDIDATES:
        print(f"\n--- {candidate} ---")
        for date in PROBE_DATES:
            snapshot = check_availability(candidate, date)
            if snapshot and snapshot.get("available"):
                actual_ts = snapshot.get("timestamp", "?")
                actual_url = snapshot.get("url", "?")
                status = snapshot.get("status", "?")
                print(f"  {date}: FOUND -> closest snapshot {actual_ts} "
                      f"(status {status})  {actual_url[:90]}")
            else:
                print(f"  {date}: nothing found near this date")
            time.sleep(0.5)  # polite delay, same convention as `clean_amharic_ocr`

    print("\n" + "=" * 70)
    print("Interpretation guide:")
    print("  - If bbc.co.uk/tigrinya shows real snapshots for 2013-2019 while")
    print("    bbc.com/tigrinya shows nothing until ~2022, that confirms the")
    print("    domain-migration hypothesis -- BBC Tigrinya existed earlier,")
    print("    just under the old domain. Worth adding bbc.co.uk as a second")
    print("    Wayback query target in `clean_amharic_ocr` for those years.")
    print("  - If ALL candidates show nothing before 2022, that's evidence")
    print("    BBC Tigrinya (in any form the Wayback Machine crawled) may")
    print("    genuinely not have existed, or existed but was never crawled")
    print("    by the Internet Archive, before that point -- a real, citable")
    print("    limitation of this data source rather than a bug to fix.")
    print("=" * 70)


if __name__ == "__main__":
    main()
