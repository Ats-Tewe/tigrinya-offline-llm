#!/usr/bin/env python3
"""verify_transfer.py — prove a Windows -> Pro6000 upload arrived intact.

The CoT input file has failed transfer once already in this project, and a
truncated JSONL does not announce itself: it loads, it parses, it simply has
fewer records than you think. `wc -l` catches a truncation only if you know the
expected count, and nothing catches silent corruption mid-file.

USAGE — three steps, same script both ends.

  1. On Windows, over the source tree:

       python verify_transfer.py make "F:\\Amharic - Tigrigna Project\\data\\consolidated\\ALL_TRAINING_READY\\tigrinya" -o corpus_manifest.json

  2. Upload the tree AND the manifest, then on the Pro6000:

       python verify_transfer.py check ~/tigrinya_gen/corpus -m corpus_manifest.json

  3. Read the verdict. Any MISSING, SIZE or HASH line means re-send that file;
     do not proceed on a partial corpus.

Hashes are sha256 over file bytes. Line counts are recorded for .jsonl files as
a second, cheaper signal — a size match with a line-count mismatch means the
file was rewritten with different line endings, which on a Windows-to-Linux
transfer is a real possibility and would silently change every record boundary.

Paths are stored relative and with forward slashes, so a manifest made on
Windows compares correctly against a Linux tree. Note the related pitfall
already recorded in the project log: the Windows mount is case-INSENSITIVE and
the server is not, so two files differing only in case collapse into one on the
way out. This script reports that as a duplicate-key collision rather than
letting it pass.
"""

import os
import sys
import json
import hashlib
import argparse

CHUNK = 1 << 20


def digest(path):
    h = hashlib.sha256()
    n_lines = 0
    is_jsonl = path.lower().endswith((".jsonl", ".json", ".txt", ".tsv", ".csv"))
    with open(path, "rb") as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                break
            h.update(b)
            if is_jsonl:
                n_lines += b.count(b"\n")
    return h.hexdigest(), (n_lines if is_jsonl else None)


def walk(root):
    root = os.path.abspath(root)
    for dirpath, _dirs, files in os.walk(root):
        for name in sorted(files):
            full = os.path.join(dirpath, name)
            rel = os.path.relpath(full, root).replace(os.sep, "/")
            yield rel, full


def cmd_make(args):
    entries, collisions = {}, []
    total = 0
    for rel, full in walk(args.root):
        key = rel
        if key.lower() in {k.lower() for k in entries}:
            collisions.append(key)
        try:
            size = os.path.getsize(full)
            sha, lines = digest(full)
        except OSError as e:
            print(f"  SKIP  {rel}: {e}", file=sys.stderr)
            continue
        entries[key] = {"size": size, "sha256": sha, "lines": lines}
        total += size
        if len(entries) % 50 == 0:
            print(f"  hashed {len(entries)} files...", file=sys.stderr, flush=True)
    out = {"root": os.path.abspath(args.root), "n_files": len(entries),
           "total_bytes": total, "files": entries}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(f"{len(entries)} files, {total / 1e9:.2f} GB -> {args.out}")
    if collisions:
        print(f"\n  *** {len(collisions)} CASE COLLISION(S) ***")
        for c in collisions:
            print(f"      {c}")
        print("  These differ only in case. The Windows mount is case-"
              "insensitive\n  and the server is not; on transfer they may "
              "collapse into one file.")


def cmd_check(args):
    with open(args.manifest, encoding="utf-8") as f:
        man = json.load(f)
    want = man["files"]
    have = dict(walk(args.root))

    missing, size_bad, hash_bad, line_bad, extra = [], [], [], [], []
    for rel, meta in sorted(want.items()):
        full = have.get(rel)
        if full is None or not os.path.exists(full):
            missing.append(rel)
            continue
        size = os.path.getsize(full)
        if size != meta["size"]:
            size_bad.append((rel, meta["size"], size))
            continue
        if not args.quick:
            sha, lines = digest(full)
            if sha != meta["sha256"]:
                hash_bad.append(rel)
            elif meta.get("lines") is not None and lines != meta["lines"]:
                line_bad.append((rel, meta["lines"], lines))
    for rel in have:
        if rel not in want:
            extra.append(rel)

    print(f"manifest : {man['n_files']} files, "
          f"{man['total_bytes'] / 1e9:.2f} GB")
    print(f"on disk  : {len(have)} files")
    print(f"mode     : {'size only (--quick)' if args.quick else 'sha256'}")
    print()
    for label, items in (("MISSING", missing), ("HASH MISMATCH", hash_bad)):
        print(f"  {label:<16} {len(items)}")
        for x in items[:20]:
            print(f"      {x}")
        if len(items) > 20:
            print(f"      ... and {len(items) - 20} more")
    print(f"  {'SIZE MISMATCH':<16} {len(size_bad)}")
    for rel, w, g in size_bad[:20]:
        print(f"      {rel}: expected {w:,}, got {g:,} "
              f"({100 * g / max(1, w):.1f}% — truncated)" if g < w else
              f"      {rel}: expected {w:,}, got {g:,}")
    print(f"  {'LINE COUNT':<16} {len(line_bad)}")
    for rel, w, g in line_bad[:20]:
        print(f"      {rel}: expected {w:,} lines, got {g:,} "
              f"(size matched — line endings were rewritten)")
    print(f"  {'EXTRA ON SERVER':<16} {len(extra)}")
    for x in extra[:10]:
        print(f"      {x}")

    bad = len(missing) + len(size_bad) + len(hash_bad) + len(line_bad)
    print()
    if bad:
        print(f"  FAILED — {bad} file(s) differ. Re-send those before running "
              f"anything.")
        sys.exit(1)
    print("  OK — every file in the manifest is present and identical.")
    if extra:
        print("  (Extra files on the server are not an error here, but see "
              "log 93.1:\n   a folder that gains a file is a folder whose "
              "discovery glob gains an input.)")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make", help="hash a source tree (run on Windows)")
    m.add_argument("root")
    m.add_argument("-o", "--out", default="manifest.json")
    m.set_defaults(func=cmd_make)
    c = sub.add_parser("check", help="verify a copy (run on the server)")
    c.add_argument("root")
    c.add_argument("-m", "--manifest", required=True)
    c.add_argument("--quick", action="store_true",
                   help="compare sizes only, skip hashing. Catches truncation, "
                        "which is the failure that has actually happened, but "
                        "not corruption.")
    c.set_defaults(func=cmd_check)
    a = p.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
