# Amharic–Tigrinya Bilingual LLM — Complete Preprocessing Documentation

## 1. Project Overview

| Item | Detail |
|------|--------|
| **Goal** | Bilingual Amharic–Tigrinya LLM for offline CPU deployment in Ethiopia |
| **Type** | Formal academic thesis at Mekelle University |
| **Target venues** | AfricaNLP, LREC-COLING, EMNLP |
| **CPT base model** | Gemma 4 E4B (`google/gemma-4-E4B-it`) — 7.47B trainable, 7.94B total, full fine-tune |
| **SFT base model** | Qwen 3 4B Instruct (2507) — planned after CPT completes |
| **Training hardware** | NVIDIA RTX 4090 (local development); Training server `pro6000-training` (~80 GB VRAM GPU, 75.94 GB peak observed during CPT) |
| **Deployment target** | Consumer CPU via llama.cpp (GGUF Q4_K_M) |
| **Working directory** | `F:\Amharic - Tigrigna Project\` |
| **Python env** | `.venv` — activate: `.venv\Scripts\activate` |

---

## 2. Novel Contributions (Thesis)

1. First bilingual Amharic–Tigrinya LLM corpus pipeline documented end-to-end, including CPT and SFT
2. Two-stage OCR cleaning pipeline with PUA/dingbat artifact handling specific to Ethiopic script
3. Cross-lingual deduplication across 2,800+ document pairs
4. Multi-source Tigrinya corpus assembly (20+ distinct sources including OCR books, web scrape, newspaper, laws, Wikipedia, Telegram, YouTube, machine-translated synthetic, and benchmark translation)
5. AI Corpus Editor: production-grade Gemini-API-backed pipeline with parallel chunk processing, 30-key rotation, quality gate, and graceful daily-quota shutdown
6. Offline deployment of a 4B parameter model on CPU hardware accessible in Ethiopia
7. Two-stage Continued Pre-Training (CPT) methodology: Stage 1 char-balanced 50/50 native+translated mix, Stage 2 native-only annealing — with automated weight-loading verification and pre-training loss sanity gate (`run_cpt`)
8. Grounded SFT generation pipeline (Script 55) with four zero-LLM deterministic task types (cloze fill-in-the-blank, sentence reorder, headline-to-body reconstruction, cross-lingual explanation), dual-backend local inference fallback (Ollama / vLLM) when Gemini API keys are exhausted, and a thinking-mode fix that prevents qwen3's native `<think>` reasoning tokens from contaminating training data

---

## 3. Raw Data Sources

### 3.1 Tigrinya Sources

| Source | Folder | Records / Files | Type | Status |
|--------|--------|----------------|------|--------|
| OCR scanned books (GoodTigrignaBooks) | `GoodTigrignaBooks_s2` | 54 files | Human-authored | ✅ Cleaned |
| InternetArchive books | `InternetArchive_s2` | 12 files | Human-authored | ✅ Cleaned |
| Orthodox religious books | `Orthodox_s2` | 11 files | Human-authored | ✅ Cleaned |
| left\_files/Orthodox (extra OCR) | `Orthodox_left_s2` | 6 files | Human-authored | ✅ Cleaned |
| Various books (textbooks, misc) | `Various_s2` | 72 files | Human-authored | ✅ Cleaned |
| left\_files/Various (Tigrinya portion) | `Various_left_s2` | 77 files | Human-authored | ✅ Cleaned |
| Word (.docx) files | `docx_s2` | 8 files | Human-authored | ✅ Cleaned |
| Telegram Tigrinya | `telegram_s2` | 198 files | Human-authored | ✅ Cleaned |
| Wikipedia Tigrinya | `Wikipedia_s2` | 187 files | Human-authored | ✅ Cleaned |
| BBC Tigrinya (original 80-article scrape) | `BBC_s2` | 82 files | Human-authored | ✅ Cleaned |
| VOA Tigrinya | `VOA_s2` | 1 file | Human-authored | ✅ Cleaned |
| Gemini Vision API extracted books | `GeminiFiles` | 32 files | Human-authored | ✅ Cleaned |
| **BBC Tigrinya (full corpus scrape)** | `BBC_Tigrinya` | 46,185 sentence records | Human-authored | ✅ Finalized |
| **TGHAT Tigrinya news** | `TGHAT` | 1,184 records | Human-authored | ✅ Finalized |
| **ERIPM (Eritrean Research Inst. for Policy & Media)** | `ERIPM` | 1,961 records | Human-authored | ✅ Finalized |
| **Haddas Ertra OCR (newspaper archive)** | `Haddas_Ertra_OCR` | 28,066 records | Human-authored (OCR) | ✅ Finalized |
| **Chilot Laws (Tigray NRS Negarit Gazeta)** | `Chilot_Laws` | 6,889 records | Human-authored | ✅ Finalized |
| **ዉራይና መፅሄት (Wurayna magazine)** | `wurayna_s2` | 1,373 records | Human-authored | ✅ Cleaned + Converted |
| HuggingFace: tigrinya\_squad | (raw JSONL) | 46,737 QA records | Human-authored | ✅ Unicode fixed |
| **HPLT web-crawl corpus (Tigrinya)** | `hplt` | 46,061 records | Human-authored (web) | ✅ Finalized — confirmed native |
| **News Tigrinya (multi-outlet)** | `news_tigrinya` | 4,730 records | Human-authored | ✅ Finalized |
| **Masakha News (Tigrinya)** | `masakhanews` | 1,355 records | Human-authored | ✅ Finalized |
| **GLOCR (Tigrinya OCR output)** | `glocr` | 506 records | Human-authored (OCR) | ✅ Finalized |
| **Wikipedia Tigrinya (native JSONL)** | `wikipedia_native` | 373 records | Human-authored | ✅ Finalized |
| **Gutenberg Tigrinya (NLLB MT — 490 books)** | `gutenberg_tigrinya` | 490 books / 376 MB filtered | Machine-translated | ⚠️ MT not native — use FILTERED only |
| **NLLB synthetic — Amharic Quran** | `Bible_Scripture_synthetic` | 2,045 records | Machine-translated | 🔄 Silver data |
| **NLLB synthetic — English documents** | `English_Documents_synthetic` | 27 files / ~37,356 lines | Machine-translated | 🔄 Silver data |
| **NLLB synthetic — BBC Amharic articles** | `BBC_Amharic_synthetic` | 39 records | Machine-translated | 🔄 Silver data |
| **NLLB synthetic — Educational books** | `Educational_Books_synthetic` | 2,537 records | Machine-translated | 🔄 Silver data |
| **NLLB synthetic — YouTube EthioForum** | `YouTube_EthioForum_synthetic` | 7,608 records | Machine-translated | 🔄 Silver data |
| **NLLB synthetic — MMLU-Pro benchmark** | `MMLU_Pro_synthetic` | 291 train + 4 eval records | Machine-translated | 🔄 Silver data / evaluation |

### 3.2 Amharic Sources

| Source | Location | Files | Status |
|--------|----------|-------|--------|
| Bible & Scripture | `data/cleaned/final/amharic/Bible_Scripture/` | 693 | ✅ Cleaned |
| Biography | `data/cleaned/final/amharic/Biography/` | 178 | ✅ Cleaned |
| Children | `data/cleaned/final/amharic/Children/` | 21 | ✅ Cleaned |
| Family & Marriage | `data/cleaned/final/amharic/Family_and_Marriage/` | 12 | ✅ Cleaned |
| Fiction | `data/cleaned/final/amharic/Fiction/` | 190 | ✅ Cleaned |
| History | `data/cleaned/final/amharic/History/` | 170 | ✅ Cleaned |
| Islam | `data/cleaned/final/amharic/Islam/` | 46 | ✅ Cleaned |
| Orthodox Amharic | `data/cleaned/final/amharic/Orthodox_amharic/` | 5 | ✅ Cleaned |
| Reference | `data/cleaned/final/amharic/Reference/` | 82 | ✅ Cleaned |
| Teachers | `data/cleaned/final/amharic/Teachers/` | 43 | ✅ Cleaned |
| Various | `data/cleaned/final/amharic/Various/` | 15 | ✅ Cleaned |
| Various\_left (from left\_files) | `data/cleaned/final/amharic/Various_left/` | 12 | ✅ Cleaned |
| from\_tigrinya\_orthodox | `data/cleaned/final/amharic/from_tigrinya_orthodox/` | 78 | ✅ Cleaned |
| from\_tigrinya\_various | `data/cleaned/final/amharic/from_tigrinya_various/` | 2 | ✅ Cleaned |
| Word (.docx) files | `data/cleaned/final/amharic/docx_s2/` | 4 | ✅ Cleaned |
| Telegram Amharic | `data/cleaned/final/amharic/telegram_s2/` | 747 | ✅ Cleaned |
| Yayesew Shimelis book (additional) | `data/raw/Additional Books/` → `History/` | 1 PDF → 12,498 lines | ✅ OCR + Cleaned |
| HuggingFace: amharic\_corpus | `data/raw/huggingface/amharic_corpus.jsonl` | 707,649 records | ✅ Unicode fixed |
| Amharic Quran (cleaned) | `data/cleaned/final/amharic/Bible_Scripture/Cleaned_Amharic_Quran.txt` | 1 file | ✅ Cleaned (`clean_amharic_quran`) |

### 3.3 SFT / Instruction-Tuning Datasets (`data/raw/hf_datasets/`)

These are used for **`correct_ocr` (SFT)**, not pre-training.

| File | Records | Description |
|------|---------|-------------|
| `alpaca_tigrinya_cleaned.jsonl` | 52,002 | Tigrinya Alpaca instruction data |
| `alpaca_tigrinya_taco.jsonl` | 62,002 | Tigrinya Alpaca TACO variant |
| `amharic_tigrinya_dict.jsonl` | 6,931 | Amharic–Tigrinya dictionary pairs |
| `english_tigrinya_pairs.jsonl` | 320,856 | English–Tigrinya translation pairs |
| `sib200_tir.jsonl` | 1,004 | SIB-200 Tigrinya classification |

### 3.4 Sentiment / Classification Dataset

| Dataset | Location | Languages | Notes |
|---------|----------|-----------|-------|
| AfriSenti (Twitter) | `data/raw/huggingface/afrisenti/` | Amharic + Tigrinya (+ 10 others) | CC BY-NC-SA 4.0; sentiment analysis task |

### 3.5 Pending Future Work

| Folder | Contents | Notes |
|--------|----------|-------|
| `data/raw/to_translate/` | PDFs in English/other languages | For future machine translation → Amharic/Tigrinya |

---

## 4. Cleaning Pipeline Architecture

### 4.1 Tigrinya — Two-Stage Deterministic Pipeline

#### Stage 1 — `clean_tigrinya_corpus` (`scripts/clean_tigrinya_corpus.py`)

| Stage | Operation |
|-------|-----------|
| 0 | NFC normalise; remove BOM, invisible chars, smart quotes; `::` → `།` |
| 1 Coarse | Page numbers, separators, URLs, CJK, English-only lines, TOC leaders, lone numbers, copyright |
| 2 Intermediate | OCR stutter (duplicate words), mojibake, isolated headers, punctuation-only lines, in-word OCR space repair |
| 3 Reconstruct | Join broken OCR lines until sentence-end marker (`།`, `፡`, `፤`, `?`, `!`) |
| 4 Dedup | Exact + normalised-whitespace MD5 duplicates |
| 5 Audit | Mojibake, no-Ethiopic, too-short (< 20 chars + < 5 Ethiopic), too-long (> 3000 chars) |

#### Stage 2 — `deep_clean_ocr` (`scripts/deep_clean_ocr.py`)

Designed for post-Tesseract OCR artifacts in scanned religious/historical PDFs.

| Rule | Operation |
|------|-----------|
| 1 | Strip `\|` pipe characters (multi-column layout OCR artifact) |
| 2 | Remove ornamental header garbage: `/ቪ` pattern, `$`-start lines, Ethiopic-8-Ethiopic with digits |
| 3 | Remove symbol cluster lines (≥ 3 `=` signs or ≥ 4 special chars) |
| 4 | Remove footnote markers (`*`, `†`, digit) at line start when Ethiopic density < 50% |
| 5 | **Ethiopic density check**: ≥ 45% of all non-space chars must be Ethiopic letters |
| 6 | **Digit density check**: ≤ 20% digits allowed |
| — | Re-run sentence reconstruction + split long lines (> 200 chars at `།`, `፤`, `?`, `!`) |
| — | Dedup + final audit |

**Usage:**
```
python scripts\deep_clean_ocr.py --input "data\cleaned\ocr\tigrinya\Various" --output "data\cleaned\ocr\tigrinya\Various_s2"
```

**Important:** Stage-1 source folders must be **deleted** after Stage-2 completes so Script 24 does not see both versions as near-duplicates.

### 4.2 Amharic — Single-Stage Pipeline

#### `clean_ocr_corpus` (`scripts/clean_ocr_corpus.py`)

| Stage | Operation |
|-------|-----------|
| Normalize | NFC, BOM, smart quotes, line endings |
| 1 Coarse | Page numbers, separators, URLs, emails, lines < 15% Ethiopic, TOC leaders, front-matter metadata (first 50 lines) |
| 2 Intermediate | Isolated headers, Ethiopic-punctuation-only lines, mojibake/replacement chars > 25%, OCR stutter, tiny fragments |
| 3 Reconstruct | Join broken lines until `།`, `?`, `!` — max 10 joins per sentence |
| Dedup | Exact line duplicates |
| 4 Audit | Mojibake signatures, no-Ethiopic lines, too-short/too-long |

**Input:** `data/raw/ocr/amharic/<subfolder>/`
**Output:** `data/cleaned/ocr/amharic/<subfolder>/`

### 4.3 Pre-Pipeline Cleaning Passes

Applied to both languages before main cleaning:

**PUA Character Stripping** (Windows Symbol/Wingdings font bullets misidentified as emoji):
```python
PUA_PAT = "[" + chr(0xE000) + "-" + chr(0xF8FF) + "]"
```
- Affected characters: `` (bullet), `` (checkmark), `` (arrow)
- Applied to: 44 Tigrinya + 38 Amharic files

**Dingbat Bullet Stripping** (PDF exported bullet markers):
```python
re.compile(r"(?<!\w)[➢✔✓➤►●○■□•‣∙→](?!\w)")
```
- Applied to: 153 Tigrinya + 556 Amharic files

### 4.4 Ge'ez Letter Confusion Correction

**Script:** `scripts/correct_geez_letter_confusion.py`

Applied specifically to OCR outputs where Ge'ez script confusions (letter-forms that look visually similar under degraded print quality) were misread by Tesseract. The script applies a validated substitution table built from Tigrinya word-frequency analysis. Used for the Haddas Ertra OCR archive and Chilot Laws volumes, where consistent misidentification patterns were confirmed by inspection.

**Key confusions corrected:** ሀ/ሃ, ሐ/ሓ, ሠ/ሰ, ዐ/አ, ኀ/ሃ (and their order-forms). Each substitution pair was validated against the project word-frequency cache (`chilot_confirmed_correct_words.txt`, `chilot_confirmed_corrections.txt`) to prevent false corrections.

---

## 5. Cross-Folder Deduplication — Script 24

**Script:** `scripts/dedup_tigrinya_corpus.py`

**6-Pass Sequential Pipeline:**

| Pass | Method | Action |
|------|--------|--------|
| 1 | Empty files | Delete if < 5 non-blank lines |
| 2 | Filename duplicates | Keep largest file; rename canonical (strip `(2)` suffixes) |
| 3 | Exact content | MD5 hash of full content → delete |
| 4 | Normalised content | MD5 of whitespace-normalised content → delete |
| 5 | Near-duplicates | Containment ≥ 0.97 → auto-delete; 0.85–0.96 → FLAG for manual review |
| 6 | Language quality | Low Ethiopic density → delete |

**Usage:**
```
python scripts\dedup_tigrinya_corpus.py                                    # Tigrinya (default)
python scripts\dedup_tigrinya_corpus.py --dir "data\cleaned\ocr\amharic"  # Amharic
python scripts\dedup_tigrinya_corpus.py --dry-run                          # preview, no changes
```

**Results:**
- **Tigrinya run (final — 2026-07-08)**: 2 deleted (1 BBC exact duplicate, 1 VOA too short), 3 flagged
- **Amharic run**: 54 files deleted (7 pre-crash + 1 post-fix + 46 telegram near-dupes), 22 flagged

**3 Tigrinya files flagged (near-dupes, kept — below 0.97 threshold):**
`Cleaned_ውራይና.txt` vs `Cleaned_ፅሔት ውራይና...` (0.87), land-compensation directive pair (0.93), Computer Science vs Software Engineering (0.96).

**22 Amharic files flagged (near-dupes, kept — below 0.97 threshold):**
Different volumes and related-but-distinct texts in Bible\_Scripture, Biography, Fiction, and History folders.

**Logs:** `logs/tigrinya_dedup_live_<YYYYMMDD_HHMMSS>.json` and `.txt`

**Bug fixed:** RENAME action missing `'reason'` key — fixed in `pass2_filename_dupes` by adding `"reason": f"renamed to {canonical_path.name} (stripped dupe suffix)"` to the log entry dict.

---

## 6. Special Handling

### 6.1 HuggingFace JSONL Unicode Fix

Both files had Ethiopic text stored as `\uXXXX` ASCII escapes (written with `ensure_ascii=True`). Rewritten with `ensure_ascii=False`:

| File | Before | After | Records |
|------|--------|-------|---------|
| `amharic_corpus.jsonl` | 746 MB | 396 MB (−47%) | 707,649 |
| `tigrinya_squad.jsonl` | 127 MB | 71 MB (−44%) | 46,737 |

### 6.2 Language Detection for Mixed Files

Used to route ambiguous files to the correct language folder:
- AMH keyword hits / (AMH + TIG hits) ≥ 60% → **Amharic**
- AMH keyword ratio ≤ 35% → **Tigrinya**
- 35–60% → **BOTH** (copied to both corpora)

**AMH keywords:** `ነው|ያለ|ነበር|ሆነ|ናቸው|አይደለም|ስለዚህ|...`
**TIG keywords:** `እዩ|ናይ |ዝኾነ|ኩሉ |ካብ |ምስ |ናብ |ኣለዎ|...`

### 6.3 Word (.docx) Extraction — Script 17b

- Extracts paragraphs + tables via `python-docx`
- Text boxes: direct XML parsing via `zipfile` + `ElementTree`
- **Result:** 23 extracted, 4 skipped (ደስታን ፍለጋ trilogy — text embedded as images, unrecoverable)
- Language routing: 12 → Amharic staging, 10 → Tigrinya staging
- After quality audit: 8 Amharic + 8 Tigrinya kept

### 6.4 PDF Extraction Methods

| Method | Script | Speed | Use Case |
|--------|--------|-------|----------|
| `pdfplumber` | `scripts/extract_pdfs.py` | Fast | Digitally-typed PDFs with text layer |
| Tesseract OCR | `scripts/ocr_scanned_pdfs.py` | Slow (1–3 hrs / 800 pages) | Scanned image PDFs |
| **Gemini Vision API** | `scripts/gemini_extract.py --large` | Fast (~15–30 min / 800 pages) | **Preferred** for scanned PDFs |

**Gemini extraction command:**
```
python scripts\gemini_extract.py --large "path\to\book.pdf" "data\extracted\additional_books" --language Amharic
```
- Splits PDF into 15-page chunks (adjustable with `--pages-per-chunk`)
- API key: env `GEMINI_API_KEY` and `scripts/gemini_keys.txt`
- Model: `gemini-2.5-flash` (default)

**New book added:** `የሴራ እርካብ የደም መንበር_ያየሰው ሽመልስ.pdf` (834 pages, Amharic history)
→ OCR'd with Gemini → 12,498 lines, eth=0.97 → cleaned with `clean_ocr_corpus` → `data/cleaned/ocr/amharic/History/`

### 6.5 Review Files (23 Ambiguous Language Files)

All `_review` folders were processed and emptied:
- **5 deleted:** 2 quality failures + 3 exact duplicates of `የኤርትራ ጉዳይ ዘውዴ ረታ`
- **16 → Amharic:** moved to `telegram_s2` amharic staging
- **3 → Tigrinya:** moved to `telegram_s2` tigrinya staging
- **1 trilingual** (`Saba ሳባ እንግሊዘኛ ትግርኛ አማርኛ.txt`): English–Tigrinya–Amharic phrasebook → copied to both; 7,924 lines, eth=0.87 after cleaning

### 6.6 left\_files Processing

`data/extracted/left_files/` contained OCR outputs not processed in the main pipeline.

**Orthodox subfolder (8 raw files):**
- 5 → `data/cleaned/ocr/tigrinya/Orthodox_left_s2/`
- 3 rejected (quality/duplicates)

**Various subfolder (124 raw files):**
- 3 deleted as exact duplicates (proverbs, grammar, Surrender or Hunger)
- 12 detected as Amharic → `data/cleaned/ocr/amharic/Various_left/`
- 81 → `data/cleaned/ocr/tigrinya/Various_left_s2/`
- ~28 rejected (quality too low — low Ethiopic density, too short)
- After Script 24: 77 Tigrinya kept (4 more removed as near-dupes)

### 6.7 Data Consolidation

Before final dedup, all data was unified into one directory tree:
- `data/cleaned/tigrinya/telegram_s2/` (281 files) → moved to `data/cleaned/ocr/tigrinya/telegram_s2/`
- `data/cleaned/amharic/telegram_s2/` (793 files) → moved to `data/cleaned/ocr/amharic/telegram_s2/`
- All `telegram_s1` intermediate folders deleted
- Empty `data/cleaned/tigrinya/` and `data/cleaned/amharic/` folders removed

### 6.8 BBC / VOA Website Extraction

Articles in both JSONL files were stored as single long strings with no newline characters (scraped format). The extraction script splits on Ethiopic sentence terminators (`།`, `፤`, `፡`, `?`, `!`) to create proper line-separated output before applying quality filters.

**Filter thresholds:** `len(text) ≥ 100 chars` AND `eth_density ≥ 0.40`

**Results:**
- BBC: 81 records → 80 kept (1 exact duplicate removed by Script 24)
- VOA: 6 records → 1 kept (4 were live audio stream pages with 23 chars; 1 too short)

**Extraction script:** `scratchpad/extract_websites.py` → `data/extracted/websites/{bbc,voa}_tigrinya/`
**Cleaned output:** `data/cleaned/ocr/tigrinya/{BBC,VOA}_s2/`

### 6.9 Wikipedia Tigrinya

547 `.txt` files scraped from Tigrinya Wikipedia (`data/raw/wikipedia/`).
Also contains: `dump_cache/tiwiki-latest-pages-articles.xml.bz2` (full Wikipedia XML dump).
Cleaned directly with `deep_clean_ocr` (no OCR artifacts — already clean digital text):
```
python scripts\deep_clean_ocr.py --input "data\raw\wikipedia" --output "data\cleaned\ocr\tigrinya\Wikipedia_s2"
```
**Result:** 547 articles → **214 kept** (many short stubs filtered by eth density / min line length); after `stage2_clean` deep clean: **187 files** remain in `data/cleaned/final/tigrinya/Wikipedia_s2/`.

### 6.10 BBC Tigrinya Full Corpus Scrape

**Script:** `scripts/14_scrape_tigrinya_news.py` + `scripts/finalize_bbc_tigrinya.py`

A comprehensive scrape of all publicly accessible BBC Tigrinya articles (covering multiple years of reporting), far larger than the original 80-article manual collection. The scraper also collected from TGHAT and ERIPM news outlets in the same pass.

**BBC Tigrinya full scrape processing:**
- Scraped with Wayback Machine CDX API and direct BBC URLs
- Boilerplate removed by `scripts/clean_bbc_boilerplate.py` (BBC navigation chrome, "Most read" widgets, audio player pages)
- Non-Tigrinya articles filtered by `scripts/clean_non_tigrinya_articles.py`
- Near-duplicate articles deduplicated by `scripts/dedupe_scraped_articles.py`
- Bilingual mixing cleaned by `scripts/strict_amharic_removal.py`
- Segmented at sentence level (150–500 chars, ≥50% Ethiopic)
- **Output:** `BBC_Tigrinya/bbc_tigrinya_training_ready.jsonl` — **46,185 sentence-level records**
- JSONL fields: `{"text": "...", "source": "bbc_tigrinya:<url>", "date": "YYYY-MM-DD"}`

**Relation to BBC\_s2:** `BBC_s2` (82 files) is the original manually collected 80-article scrape processed through the file-based pipeline. `BBC_Tigrinya` is the complete sentence-level corpus from the full web scrape, stored directly as JSONL. Both are independent; `BBC_Tigrinya` supersedes `BBC_s2` in scale.

**Diff sample:** `BBC_Tigrinya/bbc_tigrinya_diff_sample.txt` (92 lines) — sentences from articles collected in a later pass to capture content not in the first scrape.

### 6.11 TGHAT Tigrinya News

**Script:** `scripts/14_scrape_tigrinya_news.py` + `scripts/finalize_tghat.py`

TGHAT (`tghat.com`) is a Tigrinya-language online news and media platform covering Tigrinya cultural, political, and social topics.

**Processing:**
- Scraped via Wayback Machine CDX API
- Non-article pages filtered: pagination index pages, redirect stubs, empty extractions
- Amharic contamination in Tigrinya articles flagged by `scripts/flag_tghat_amharic_contamination.py` and removed
- **213 non-article records** quarantined to `tghat_excluded_non_article.jsonl`
- **Output:** `TGHAT/tghat_training_ready.jsonl` — **1,184 records**

### 6.12 ERIPM (Eritrean Research Institute for Policy and Media)

**Script:** `scripts/14_scrape_tigrinya_news.py` + `scripts/finalize_eripm.py`

ERIPM is an Eritrean media and policy research organization publishing content in Tigrinya. Content covers Eritrean politics, history, and current affairs.

**Processing:**
- Scraped and cleaned using same pipeline as TGHAT
- Quality-filtered for Ethiopic density and minimum length
- **Output:** `ERIPM/eripm_tigrinya_training_ready.jsonl` — **1,961 records**

### 6.13 Haddas Ertra OCR (Newspaper Archive)

**Script:** `scripts/extract_haddas_eritra.py` + `scripts/clean_haddas_ertra_ocr.py`

Haddas Ertra (`ሓዳስ ኤርትራ`) is the official Eritrean state newspaper published in Tigrinya. The archive covers multiple decades of issues providing a consistent formal news register.

**OCR pipeline:**
1. PDF issues downloaded from archive sources
2. OCR'd with Tesseract (amh→tir fallback) or Gemini Vision API
3. Ge'ez letter confusions corrected with `correct_geez_letter_confusion.py`
4. Word-merging artifacts diagnosed and fixed (OCR often merges adjacent words without space)
5. Sentence-level segmentation (150–500 chars, ≥50% Ethiopic)
6. **Output:** `Haddas_Ertra_OCR/haddas_ertra_ocr_training_ready.jsonl` — **28,066 records**

**Note on Haddas\_Eritra (separate):** A legacy file from an earlier manual vision-transcription attempt covering the July 9 2026 issue is deliberately **excluded** from training. It overlaps with issues already in the Haddas\_Ertra\_OCR archive. Including it risks near-duplicate contamination that simple MD5 dedup would not catch (different extraction artifacts, same underlying source material).

### 6.14 Chilot Laws (Tigray National Regional State — Negarit Gazeta)

**Scripts:** `scripts/34_download_chilot_pdfs.py` → `scripts/extract_clean_translate_chilot.py` → `scripts/structure_chilot_for_training.py` → `scripts/clean_chilot_bilingual_mixing.py` → `scripts/clean_telegram_chilot_volumes.py`

The Chilot Laws corpus consists of official proclamations, regulations, and administrative directives of the Tigray National Regional State (NRS), published in the Tigrinya-language regional Negarit Gazeta (official legal gazette). The corpus spans proclamations from approximately 1985 EC (Ethiopian calendar) onwards.

**Source:** `chilot.gov.et` PDF volumes + Telegram channel distribution of Chilot volumes

**Processing pipeline:**
1. PDF volumes downloaded from Chilot portal (`34_download_chilot_pdfs.py`)
2. Text extracted and OCR-corrected; Ge'ez letter confusions fixed (`correct_geez_letter_confusion.py`)
3. Bilingual (Amharic/Tigrinya) mixing cleaned (`clean_chilot_bilingual_mixing.py`)
4. Numeric table garbage (article/proclamation number tables, cross-reference tables) identified and quarantined — **546 records** excluded to `chilot_laws_excluded_table_garbage.jsonl`
5. Structured for training (`structure_chilot_for_training.py`)
6. **Output:** `Chilot_Laws/chilot_laws_training_ready.jsonl` — **6,889 records**
7. Source attribution: `chilot_laws_tigray_nrs:volume_<N>_`

**Domain value:** Legal and administrative Tigrinya represents a register underrepresented in other corpus sources (books, news, Telegram). Proclamation language uses formal, precise Tigrinya with consistent grammar.

**Confirmed correct words file:** `data/cleaned/final/tigrinya/chilot_confirmed_correct_words.txt` — validated Tigrinya words used as reference for letter-confusion correction.

### 6.15 ዉራይና መፅሄት (Wurayna Magazine)

**Source:** `data/raw/ዉራይና መፅሄት wurayna/` — scanned magazine issues

The Wurayna magazine is a Tigrinya-language cultural and literary magazine published in Tigray. The raw source consists of OCR-extracted `.txt` files from scanned issues, then put through:

1. `clean_tigrinya_corpus` (`clean_tigrinya_corpus.py`) — deterministic 5-stage cleaning:
   - **Input:** 3,915 lines → **Output:** 1,831 lines
   - 1,469 fragment joins; 1,732 OCR space repairs; 323 lines removed
2. `convert_legacy_txt_folders.py --folder wurayna_s2` — chunked (150–500 chars), Ethiopic-filtered, deduplicated → JSONL
3. **Output:** `wurayna_s2/wurayna_s2_training_ready.jsonl` — **1,373 records** from 19 cleaned files

---

## 7. Second-Stage Deep Cleaning — `stage2_clean`

Applied to all corpora after the OCR cleaning pipeline. Resolves 5 categories of remaining problems.

**Script:** `scripts/stage2_clean.py`

| Stage | Operation |
|-------|-----------|
| S1 | Deep metadata removal (TOC, bibliography, page numbers, repeated headers, decorative lines) |
| S2 | Symbol purge — **፣ ፡ ፤ → space** (not delete, prevents word merging); = - ' → removed; ། preserved |
| S3 | Enhanced sentence reconstruction — joins continuation lines **after** S2 so terminators are unambiguous |
| S4a | Scattered-char fix — merges isolated 1-2 char Ethiopic tokens (OCR inserted spaces within words) |
| S4b | Merged-word split — inserts spaces in runs > 15 Ethiopic chars at known word-start patterns |
| S5 | Quality filter — removes lines < 10 chars or < 40% Ethiopic density |
| S6 | Deduplication — exact + normalised-whitespace |

**Critical ordering note:** S2 (symbol purge) must run before S3 (reconstruction). Earlier scripts ran reconstruction before cleanup, leaving ། obscured by ፣ ፡ ፤ noise.

**Usage:**
```
python scripts\stage2_clean.py --lang tigrinya --input data\cleaned\ocr\tigrinya --output data\cleaned\final\tigrinya
python scripts\stage2_clean.py --lang amharic  --input data\cleaned\ocr\amharic  --output data\cleaned\final\amharic
```

**Results:**

| Corpus | Files | Lines in | Lines out | Reduction | S4a fixed | S4b fixed |
|--------|-------|----------|-----------|-----------|-----------|-----------|
| Tigrinya (main) | 805 | 701,393 | 468,035 | 33.3% | 25,756 | 10,096 |
| Amharic (main) | 2,307 | 2,702,325 | 1,479,315 | 45.3% | 149,578 | 7,232 |
| Gemini files | 34 | 27,428 | 27,174 | 0.9% | 856 | 0 |

Line reduction is primarily from S3 reconstruction (joining fragments → complete sentences), not content loss.

---

## 8. NLLB-200 Machine Translation Pipeline

Uses Meta's **No Language Left Behind (NLLB-200)** multilingual translation model to generate additional Tigrinya training data from existing Amharic and English sources.

---

### 8.1 Three-Stage Translation Quality Verification Pipeline (NLLB + LaBSE)

Every synthetic Tigrinya record produced in this project passes through a three-stage pipeline before being accepted into the training corpus. The three stages are: **Forward Translation**, **Back-Translation**, and **LaBSE Semantic Verification**. This section explains each stage with a concrete example from the Tigray Genocide corpus.

#### Stage 1 — Forward NLLB Batch (Source Language → Tigrinya)

NLLB-200 translates sentences from the source language (English or Amharic) into Tigrinya. The word **batch** means that multiple sentences are grouped together and sent to the GPU in a single call rather than one at a time. This keeps the GPU fully occupied and is several times faster than sequential processing.

**Example — a sentence from a Tigray Genocide report:**

```
INPUT (English):
  "The conflict in Tigray caused widespread displacement of civilians."

OUTPUT (Tigrinya, Stage 1 result):
  "ኲናት ትግራይ ሰፊሕ ምልቃቕ ሲቪላት ዘጥቃ ኮይኑ ኣሎ።"
```

This Tigrinya output is the **actual training data** — the useful product of the pipeline. Stages 2 and 3 exist only to verify its quality.

**Batching in practice** (why it matters):

```
WITHOUT batching (old approach — sequential):
  Sentence 1  →  GPU  →  result  (GPU waits between calls)
  Sentence 2  →  GPU  →  result
  Sentence 3  →  GPU  →  result
  ⋮
  500 sentences  =  500 separate GPU calls  ≈  slow

WITH batching (implemented approach):
  Sentences 1–16   →  GPU  →  16 results at once
  Sentences 17–32  →  GPU  →  16 results at once
  ⋮
  500 sentences  =  32 GPU calls  ≈  ~6× faster
```

Batch size is set to 16 sentences per GPU call (`BATCH_SIZE = 16`), chosen to fit safely within the 8 GB VRAM limit of the RTX 4060 Laptop used for development.

---

#### Stage 2 — Backward NLLB Batch (Tigrinya → Source Language)

The Tigrinya translation from Stage 1 is fed **back into NLLB** and translated back to the original source language. This reverse translation is purely a quality check — its output is never saved to disk.

**Example (continuing from above):**

```
INPUT (Tigrinya from Stage 1):
  "ኲናት ትግራይ ሰፊሕ ምልቃቕ ሲቪላት ዘጥቃ ኮይኑ ኣሎ።"

BACK-TRANSLATED (English, for checking only):
  "The war in Tigray has caused widespread displacement of civilians."
```

The back-translated text is **expected to differ slightly** from the original — a good translation through an intermediate language will never be word-for-word identical. The key is whether the **meaning** is preserved, which Stage 3 measures.

---

#### Stage 3 — LaBSE Semantic Verification (Similarity Scoring)

**LaBSE** (Language-agnostic BERT Sentence Embeddings, Feng et al. 2022) encodes both the original source sentence and the back-translated sentence as fixed-size vectors in a shared multilingual semantic space. The **cosine similarity** between these two vectors (ranging from 0.0 to 1.0) measures how well the meaning was preserved through the round-trip translation.

```
COMPARISON:
  Original      : "The conflict in Tigray caused widespread displacement of civilians."
  Back-translated: "The war in Tigray has caused widespread displacement of civilians."

  LaBSE cosine similarity  →  0.91   ✓  ACCEPTED  (threshold: 0.55)
```

A score above the threshold (0.55, calibrated to match `translate_multi_source_pretraining` settings) means the translation successfully preserved meaning. A score below the threshold means the Tigrinya output lost semantic content and the record is moved to `quarantine.jsonl`.

**LaBSE batching:**

Like NLLB, LaBSE encoding is also batched. All original sentences and all back-translated sentences for an entire file are encoded in a **single** `labse.encode()` call, then cosine similarities are computed in one vectorised operation:

```python
# ALL sentences encoded in one call — not in a per-sentence loop
all_embs = labse.encode(originals + back_translated,
                        batch_size=256,
                        normalize_embeddings=True)
scores = cosine_similarity(all_embs[:N], all_embs[N:])
```

---

#### Full Pipeline Flow (for a single source document)

```
Source Document (PDF / DOCX / TXT)
          │
          ▼
  Text Extraction & Cleaning
  (pdfplumber / Tesseract OCR / python-docx)
          │
          ▼  N sentences
  ┌─────────────────────────────────────────┐
  │  STAGE 1: Forward NLLB Batch            │
  │  eng_Latn / amh_Ethi  →  tir_Ethi      │
  │  Input:  N English sentences (batch=16) │
  │  Output: N Tigrinya translations        │
  └─────────────────────────────────────────┘
          │
          ▼  N Tigrinya sentences
  ┌─────────────────────────────────────────┐
  │  STAGE 2: Backward NLLB Batch           │
  │  tir_Ethi  →  eng_Latn / amh_Ethi      │
  │  Input:  N Tigrinya translations        │
  │  Output: N back-translated sentences    │
  │  (quality check only — never saved)     │
  └─────────────────────────────────────────┘
          │
          ▼  N (original, back-translated) pairs
  ┌─────────────────────────────────────────┐
  │  STAGE 3: LaBSE Semantic Scoring        │
  │  Encodes all 2N sentences in one call   │
  │  Computes cosine similarity per pair    │
  │  Threshold: score ≥ 0.55               │
  └─────────────────────────────────────────┘
          │
          ├──── score ≥ 0.55  ──►  accepted_tigrinya.jsonl  ✓
          │
          └──── score < 0.55  ──►  quarantine.jsonl  ✗
                 OR contamination
                 detected
```

---

#### Quality Results: When to Skip LaBSE

An empirical analysis of LaBSE quarantine rates across corpora processed in this project reveals that for structured, high-quality source text (textbooks, professional reports), LaBSE provides minimal filtering benefit. The primary quality gate for such material is the **foreign-script contamination check** (regex-based detection of non-Ethiopic characters mixed into Tigrinya output), not the roundtrip similarity threshold.

| Corpus | Total records | Quarantined by LaBSE (score < 0.55) | Quarantined by contamination | LaBSE filtering rate |
|--------|-------------|--------------------------------------|------------------------------|----------------------|
| Ethiopian Educational Textbooks (Grade 9) | 3,303 | **1** | 122 | **0.03%** |

**Interpretation:** LaBSE back-translation is computationally equivalent to a second full NLLB forward pass (equal model, equal sequence length). For corpora where the LaBSE filtering rate is near zero, skipping Stage 2 and Stage 3 yields approximately **2× faster** translation with no meaningful quality loss. The contamination check (Stage 3 regex, negligible compute) remains active.

Script 19b therefore implements a `--skip-labse` flag:
```powershell
python scripts\extract_educational_books_stage_a.py --all
python scripts\translate_educational_books_stage_b.py --all --skip-labse
```

For corpora with potentially noisier source material (Tesseract-OCR'd scanned documents, noisy web text), LaBSE verification is retained.

---

#### References

| Model | Citation | HuggingFace |
|-------|----------|-------------|
| NLLB-200 | Costa-jussà et al. (2022). *No Language Left Behind: Scaling Human-Centered Machine Translation.* arXiv:2207.04672 | `facebook/nllb-200-distilled-1.3B` |
| LaBSE | Feng et al. (2022). *Language-agnostic BERT Sentence Embedding.* arXiv:2007.01852 | `sentence-transformers/LaBSE` |

---

### 8.2 Model Information

| Model | Size | Download | Speed (RTX 4060 Laptop, num_beams=1) |
|-------|------|----------|--------------------------------------|
| `facebook/nllb-200-distilled-600M` | ~1.2 GB | fastest | highest |
| `facebook/nllb-200-distilled-1.3B` | ~2.6 GB | **default** | good balance |
| `facebook/nllb-200-3.3B` | ~6.6 GB | best quality | slowest |

**Language codes used:**
- `amh_Ethi` — Amharic (Ethiopic script)
- `tir_Ethi` — Tigrinya (Ethiopic script)
- `eng_Latn` — English (Latin script)

**Key settings for RTX 4060 Laptop (8 GB VRAM):**
```python
num_beams=1             # greedy decoding — 4x faster than num_beams=4, fine for training data
max_new_tokens=256      # prevents conflict with model's default max_length=200
max_length=None         # must be set to None alongside max_new_tokens
no_repeat_ngram_size=3  # prevents repetition loops on long inputs (critical fix)
dtype=torch.float16
```

> **Critical lesson learned:** `num_beams=1` (greedy) without `no_repeat_ngram_size` causes the model to fall into repetition loops on long paragraphs — the same 3–5 word sequence repeats until `max_new_tokens` is exhausted, losing the tail of the source. Always include `no_repeat_ngram_size=3`. Zero speed cost, eliminates the problem.

**Windows fix required (XET protocol crash):**
```python
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # before any HF imports
```

### 8.3 `clean_amharic_quran` — Clean Amharic Quran (`scripts/clean_amharic_quran.py`)

| Input | `Bibles in Amharic and Tigrigna\Amharic Quran.txt` |
|-------|----------------------------------------------------|
| Output | `data/cleaned/final/amharic/Bible_Scripture/Cleaned_Amharic_Quran.txt` |

| Pattern | Action |
|---------|--------|
| Standalone Roman numeral lines (I, II, III…) | Drop (section dividers) |
| Footnote cross-reference lines (`\d{1,2}\t` + 3+ slashes) | Drop |
| Leading verse/list number prefix (`109.  `) | Strip prefix, keep text |
| Bullet markers at line start (`✴ • ◆ ▶ ► * ·`) | Strip, keep text |
| Inline superscript footnote digits after ། | Remove digit, keep punctuation |
| Double angle quotes `‹‹` / `›› ` | Normalize to `«` / `»` |
| Quality filter | Drop lines < 10 chars or < 40% Ethiopic density |
| Deduplication | MD5 on normalised text |

### 8.4 `clean_tigrinya_bible` — Clean Tigrinya Bible (`scripts/clean_tigrinya_bible.py`)

Cleans the digitised Tigrinya Bible text (Tigrinya translation of the Old and New Testaments). Applies the same category of cleaning operations as `clean_amharic_quran` (verse-number stripping, book/chapter headers, footnote markers, deduplication) tuned to the specific formatting conventions of the Tigrinya Bible text.

- **Output:** `data/cleaned/final/tigrinya/Bible_Scripture_synthetic/` (stored alongside Quran)

> **Note on naming:** The `Bible_Scripture_synthetic` folder was originally named for synthetic (machine-translated) content. The Tigrinya Bible is a human-translated text, not NLLB output. The folder name is a legacy artifact; the distinction is noted in thesis Chapter 3.

**Current folder contents:**
| File | Records | Type |
|------|---------|------|
| `Translated_Tigrinya_Quran.txt` | 9,735 lines | NLLB synthetic (machine-translated) |
| `Bible_Scripture_synthetic_training_ready.jsonl` | 2,045 records | Combined training-ready (Quran + Bible) |

### 8.5 `translate_quran_nllb` — Translate Amharic Quran → Tigrinya

| Input | `data/cleaned/final/amharic/Bible_Scripture/Cleaned_Amharic_Quran.txt` |
|-------|-------------------------------------------------------------------------|
| Tigrinya output | `data/cleaned/final/tigrinya/Bible_Scripture_synthetic/Translated_Tigrinya_Quran.txt` |
| Parallel TSV | `data/parallel/Amharic_Tigrinya_Quran.tsv` (header: `amharic\ttigrinya`) |
| Checkpoint | `data/parallel/.quran_translate_ckpt.json` (saved after every batch) |

```
python scripts\translate_quran_nllb.py --dry-run          # 5 sample translations, no output
python scripts\translate_quran_nllb.py                     # full run (resumes from checkpoint)
python scripts\translate_quran_nllb.py --model 3.3B        # highest quality
python scripts\translate_quran_nllb.py --batch-size 8      # reduce if OOM error
```

### 8.6 `translate_docx_nllb` — Translate English Documents → Tigrinya

Translates all 30 English `.docx` files in `data\Translated\` (Tigray conflict + Ethiopian history topics) into Tigrinya. Includes built-in text extraction and cleaning.

| Input | `data\Translated\*.docx` (30 files) |
|-------|--------------------------------------|
| Per-file output | `data/cleaned/final/tigrinya/English_Documents_synthetic/Translated_<stem>.txt` |
| Parallel TSV | `data/parallel/EN_TI_Documents.tsv` |

**Built-in cleaning before translation:**
- Remove `[1]`, `[2,3]` citation markers; URLs; DOI links; figure/table captions; section number prefixes
- Split on `.`, `?`, `!` with abbreviation protection (Dr., Prof., U.S., etc.)

**Results:** 29/30 files translated by `translate_docx_nllb`; CITG magazine (155 MB XML failure) handled by `translate_citg_magazine`.
After deduplication: **27 files kept**, ~37,356 Tigrinya lines.

### 8.7 `repair_repetitions` — Repair Repetitive Translations

Detects and re-translates NLLB output lines with repetition loops (4-word sequence repeating > 3 times).

| Mode | Source for repair | Files updated |
|------|------------------|---------------|
| `--mode docs` | `EN_TI_Documents.tsv` (English column) | TSV + all `.txt` files in `English_Documents_synthetic/` |
| `--mode quran` | `Cleaned_Amharic_Quran.txt` (Amharic) | `Translated_Tigrinya_Quran.txt` + Quran TSV |

**Results:** English docs: **194 bad lines** repaired across 20 files (0.48%); Quran: **8 bad lines** repaired.

### 8.8 `translate_citg_magazine` — CITG Magazine Special Handler

Handles `CITG-Tsinta-Magazine-Volume-1-English-Version.docx` (155 MB), which fails `python-docx` due to oversized base64-encoded image in XML (`AttValue length too long` at column 13,546,386).

```python
parser = etree.XMLParser(recover=True, huge_tree=True)
root   = etree.fromstring(xml_bytes, parser)
```

**Results:** 792 sentences extracted and translated in 4.5 min. Appended to `EN_TI_Documents.tsv`.

### 8.9 BBC Amharic → Tigrinya Translation

**Script:** `scripts/15_scrape_translate_bbc_amharic.py` + `scripts/finalize_bbc_amharic.py`

BBC Amharic articles were scraped from `bbc.com/amharic` and translated to Tigrinya using NLLB-200. This augments the Tigrinya training data with content about Ethiopia/Eritrea originally written in Amharic, providing a related-language perspective on shared regional events.

- **Input:** BBC Amharic articles (scraped)
- **Translation:** NLLB-200 `amh_Ethi` → `tir_Ethi`
- **Output:** `BBC_Amharic_synthetic/translated.jsonl` — **39 records**
- JSONL fields: `{"text": "...", "source": "synthetic:nllb_bbc_amharic:<url>"}`

### 8.10 YouTube EthioForum → Tigrinya Translation

**Scripts:** `scripts/17_youtube_translate.py` + `scripts/18_whisper_transcribe_tigrinya_youtube.py`

EthioForum is an Amharic-language YouTube channel covering Ethiopian political and social commentary. Auto-generated captions were fetched via YouTube API or Whisper transcription, then translated to Tigrinya via NLLB-200.

**Quality control:**
- Roundtrip similarity score computed (Tigrinya → Amharic via NLLB, compare to original)
- **31 records quarantined** to `quarantine.jsonl` (foreign-script contamination detected — Arabic, Latin mixed into Amharic originals)
- Quarantine JSONL fields: `{amharic_original, tigrinya_translation, similarity, foreign_script_contamination, contaminating_characters, url}`

**Output:** `YouTube_EthioForum_synthetic/translated.jsonl` — **7,608 records**
JSONL fields: `{"text": "...", "source": "synthetic:nllb_youtube_ethioforum:<url>", "amharic_original": "...", "roundtrip_similarity": 0.xx}`

### 8.11 Educational Books → Tigrinya Translation

**Scripts:** `scripts/extract_educational_books_stage_a.py` → `scripts/translate_educational_books_stage_b.py`
(Also: `scripts/translate_educational_books.py` — combined single-script version)

English-language Ethiopian and regional educational textbooks (Grades 8–12, multiple subjects) were extracted and translated to Tigrinya. Source material covers Biology, Physics, Chemistry, Mathematics, and Social Studies textbooks used in the Ethiopian curriculum.

**Processing:**
1. Text extracted from PDFs (pdfplumber; falls back to Tesseract for scanned pages)
2. Table-of-contents lines, figure captions, and numeric table rows detected and quarantined (**65 records** in `excluded_table_garbage.jsonl`)
3. Translated sentence-by-sentence with NLLB-200; **107 records quarantined** (`quarantine.jsonl`) for low roundtrip similarity
4. **Output:** `Educational_Books_synthetic/translated.jsonl` — **2,537 records**

### 8.12 Overnight Automation

To run translation scripts sequentially:
```powershell
python scripts\translate_docx_nllb.py; if ($LASTEXITCODE -eq 0) { python scripts\translate_quran_nllb.py }
```

### 8.13 Synthetic Data Policy

| Rule | Reason |
|------|--------|
| Label as "machine-translated / silver data" in thesis | Academic honesty; NLLB is not perfect |
| Exclude from test/evaluation set | Evaluation must use human-verified text |
| Include in pre-training corpus | Machine translation adds domain coverage |
| Parallel TSV files can be used for SFT translation tasks | Pairs are still useful even if imperfect |

**Final synthetic Tigrinya corpus statistics:**

| Source | Folder | Records | Type |
|--------|--------|---------|------|
| Amharic Quran + Tigrinya Bible | `Bible_Scripture_synthetic` | 2,045 | NLLB + Human-translated |
| English documents | `English_Documents_synthetic` | ~37,356 lines | NLLB |
| BBC Amharic articles | `BBC_Amharic_synthetic` | 39 | NLLB |
| YouTube EthioForum | `YouTube_EthioForum_synthetic` | 7,608 | NLLB |
| Educational textbooks | `Educational_Books_synthetic` | 2,537 | NLLB |

**Parallel TSV statistics:**

| File | Sentence pairs |
|------|---------------|
| `data/parallel/EN_TI_Documents.tsv` | 41,082 |
| `data/parallel/Amharic_Tigrinya_Quran.tsv` | 9,735 |
| **Total parallel pairs** | **50,817** |

---

## 9. MMLU-Pro Tigrinya Benchmark Translation

**Scripts:** `scripts/translate_mmlu_pro.py` + `scripts/export_mmlu_pro.py` + `scripts/mmlu_pro_diagnostic.py`

MMLU-Pro (Massive Multitask Language Understanding — Professional) is a challenging multiple-choice benchmark with 10 answer options per question (vs. 4 in standard MMLU), covering 14 subject categories. The Tigrinya translation of MMLU-Pro serves dual purposes: (1) additional training data covering factual/reasoning domain, (2) a Tigrinya-native evaluation benchmark for the trained model.

### 9.1 Translation Methodology

- **Source:** MMLU-Pro dataset (English original questions + 10 answer options)
- **Translation model:** NLLB-200 distilled-1.3B, `eng_Latn` → `tir_Ethi`
- **Quality metric:** Roundtrip translation score — translate Tigrinya back to English, compute similarity to original English with sentence-transformers
- **Diagnostic:** `mmlu_pro_diagnostic.py` analyses translation quality distributions per category

### 9.2 Output Files and Splits

| File | Records | Description |
|------|---------|-------------|
| `MMLU_Pro_synthetic/train.jsonl` | **291** | Training-usable translations (roundtrip score ≥ threshold) |
| `MMLU_Pro_synthetic/eval_HELD_OUT.jsonl` | **4** | Held-out evaluation set — **DO NOT include in training** |
| `MMLU_Pro_synthetic/quarantine.jsonl` | **68** | Low-quality translations below threshold; excluded from both sets |

### 9.3 Categories Covered

14 categories: biology, business, chemistry, computer science, economics, engineering, health, history, law, math, other, philosophy, physics, psychology.

### 9.4 JSONL Record Format

```json
{
  "question_id": 157,
  "question": "ሓደ ሰራሕተኛ ኣዳራሽ ...",
  "options": ["916 ናይ መወዳእታ ጠረጴዛታት", "1000 ...", ...],
  "answer_index": 0,
  "answer": "A",
  "category": "business",
  "english_original_question": "A furniture manufacturer ...",
  "english_original_options": ["916 end tables", "1000 end tables", ...],
  "roundtrip_scores": {
    "question_score": 0.88,
    "option_scores": [1.0, 0.84, ...]
  },
  "split": "train",
  "source": "synthetic:nllb_mmlu_pro_translated"
}
```

### 9.5 Thesis Usage

> The `eval_HELD_OUT.jsonl` split provides a small but human-validated Tigrinya reasoning benchmark for reporting model performance in the thesis evaluation chapter. The `train.jsonl` split provides additional factual Tigrinya pretraining text. The `quarantine.jsonl` records are fully excluded from both.

---

## 10. AI Corpus Editor — Gemini-Based Production Cleaning Pipeline

**Location:** `F:\Amharic - Tigrigna Project\AI_Corpus_Editor\`

A production-grade pipeline that applies two-stage Gemini API cleaning to already-deterministically-cleaned Tigrinya `.txt` files. It is the **final quality pass** before files enter the JSONL training corpus: the deterministic pipeline (`clean_tigrinya_corpus`–27) handles structural noise at scale, and the AI Corpus Editor handles residual OCR errors and language contamination that rule-based systems cannot reliably detect.

### 10.1 Pipeline Overview

```
INPUT/ (cleaned .txt files)
    ↓
[Quality Gate — file_quality_checker.py]
    ↓ REJECT → REJECTED/ (no API used)
    ↓ CLEAN  → skip Stage 1, run Stage 2 only  (50% API quota saved)
    ↓ GOOD   → Stage 1 + Stage 2
    ↓ POOR   → Stage 1 + Stage 2 (proceed with warning)
    ↓
[Stage 1: OCR Cleaning — GeminiService, STAGE1_MODEL]
    ↓
[Stage 2: Language Filter — LanguageFilter, STAGE2_MODEL]
    ↓
[Stage 3: Post Processing — PostProcessor]
    ↓
OUTPUT/ (final cleaned .txt files)
ARCHIVE/ (input files moved here after completion)
```

### 10.2 Quality Gate Thresholds (`file_quality_checker.py`)

| Quality | Ethiopic ratio | Mixed token ratio | Digit ratio | Action |
|---------|---------------|-------------------|-------------|--------|
| CLEAN | > 90% | < 1% | < 0.5% | Skip Stage 1 (OCR); run Stage 2 only |
| GOOD | > 80% | < 7% | < 2% | Full pipeline |
| POOR | > 50% | < 15% | < 5% | Full pipeline with warning |
| REJECT | anything else | ≥ 15% OR — | ≥ 5% | Moved to REJECTED/ — no API used |

### 10.3 Gemini API Configuration (`config.py`)

```python
STAGE1_MODEL = "gemini-2.5-flash"       # OCR cleaning
STAGE2_MODEL = "gemini-2.0-flash-lite"  # Language filtering
PARALLEL_CHUNK_WORKERS = 5              # Simultaneous chunk threads
MAX_RETRIES = 10                        # Per-chunk retry limit
RETRY_DELAY_SECONDS = 30               # Base delay (exponential backoff for 503)
WAIT_IF_ALL_KEYS_EXHAUSTED_MINUTES = 15
```

**Chunk size strategy** (`document_analyzer.py` → `adaptive_chunker.py`):
- Ethiopic script: ~2–3 chars/token; free tier output limit: 8,192 tokens
- Safe maximum: 15,000–18,000 chars/chunk (clear headroom below theoretical 20,000 char limit)
- Default chunk sizes: < 100 KB files → 15,000 chars; up to 2 MB → 18,000 chars

### 10.4 API Key Management (`key_manager.py`)

30 Gemini API keys loaded from `.env` (`GEMINI_API_KEY_1` through `GEMINI_API_KEY_30`).

**Thread-safe key rotation:**
- `threading.Lock()` protects global state
- `threading.local()` gives each worker thread its own key index (so `mark_failed()` always marks the correct key, not the one currently at `current_index`)
- `get_key()` atomically assigns a key AND advances the global index before releasing the lock

**Daily quota handling** (critical — prevents infinite retry loop):
- Error message "day"/"daily"/"per_day" detected → `mark_daily_exhausted()` (key permanently unavailable until midnight)
- Per-minute rate limits → `mark_failed()` (key reset after 15-minute wait)
- When all 30 keys are `daily_exhausted` → `DailyQuotaExhausted` exception raised
- Pipeline catches `DailyQuotaExhausted`, prints a clear message, saves progress, exits
- **Resume:** re-running `python local_pipeline.py` the next day continues from the last incomplete file

### 10.5 Parallel Chunk Processing (`cleaner.py`)

```python
with ThreadPoolExecutor(max_workers=PARALLEL_CHUNK_WORKERS) as executor:
    futures = {
        executor.submit(_process_chunk, chunk_num, total, text, skip_ocr): chunk_num
        for chunk_num, text in pending
    }
    for future in as_completed(futures):
        chunk_num, cleaned = future.result()
        workspace.save_chunk(chunk_num, cleaned)  # thread-safe: chunk numbers unique
```

Each chunk is saved individually to `temp/<filename>/<NNNN>.txt` as it completes, so:
- Partial progress survives interruption
- Resuming skips already-saved chunks (`workspace.chunk_exists()`)
- 5 API keys consumed simultaneously instead of sequentially

### 10.6 Retry Behaviour

| Error type | Detection | Wait |
|------------|-----------|------|
| 503 Server overload | `"503"` or `"unavailable"` in error | Exponential backoff: 30s, 60s, 120s, 240s, 300s (cap) |
| 429 Per-minute rate limit | `"429"/"quota"/"rate"` without `"day"` | Rotate key; wait 15 min if all exhausted |
| 429 Daily quota | `"429"` + `"day"/"daily"/"per_day"` | Mark as daily-exhausted; skip in all future resets |
| 404 Model not found | `"404"/"not_found"` | Raise immediately — model name in config.py wrong |
| Other errors | General | `RETRY_DELAY_SECONDS` × retry count |

### 10.7 Processing Order and Progress

Files are sorted **smallest-first** (`key=lambda f: f.stat().st_size`) to maximise throughput early in a session — small files complete quickly even if the session hits daily limits.

**Current status (as of 2026-07-20):**
- Input: 198 `.txt` files (~1.2 KB to 5.6 MB)
- Completed: ~40 files in OUTPUT/, ~41 archived to ARCHIVE/, 4 moved to REJECTED/
- Pipeline still running — progress resumes automatically on each `python local_pipeline.py`

**Run command:**
```powershell
cd "F:\Amharic - Tigrigna Project\AI_Corpus_Editor"
python local_pipeline.py
```

### 10.8 Key Files

| File | Purpose |
|------|---------|
| `local_pipeline.py` | Main entry point |
| `file_quality_checker.py` | Pre-API quality gate |
| `document_analyzer.py` | Suggests chunk size based on document length |
| `adaptive_chunker.py` | Splits text at sentence boundaries to chunk size |
| `cleaner.py` | Parallel ThreadPoolExecutor chunk dispatcher |
| `gemini_service.py` | Stage 1 OCR client (STAGE1_MODEL) |
| `language_filter.py` | Stage 2 language filter client (STAGE2_MODEL) |
| `post_processor.py` | Stage 3 deterministic post-processing |
| `key_manager.py` | Thread-safe 30-key rotation with daily quota tracking |
| `workspace.py` | Per-file temp chunk storage (`temp/<name>/<NNNN>.txt`) |
| `manifest.json` | Tracks completed files for resume support |
| `config.py` | All tuneable constants |
| `.env` | `GEMINI_API_KEY_1` … `GEMINI_API_KEY_30` |
| `prompts/system_prompt.md` | Stage 1 OCR cleaning system prompt |
| `prompts/language_filter.md` | Stage 2 language filter system prompt |

---

## 11. Final Cleaned Corpus — Verified File and Record Counts

All files in `data/cleaned/final/` have passed all cleaning stages plus final cross-folder deduplication (Script 24). JSONL files represent sentence-level chunked training records.

### 11.1 Tigrinya — Text File Corpus (`data/cleaned/final/tigrinya/`)

| Folder | Files | Source |
|--------|-------|--------|
| `GoodTigrignaBooks_s2` | 54 | Main OCR scanned books |
| `InternetArchive_s2` | 12 | Internet Archive |
| `Orthodox_s2` | 11 | Orthodox religious books |
| `Orthodox_left_s2` | 6 | left\_files Orthodox |
| `Various_s2` | 72 | Tigrinya textbooks & misc |
| `Various_left_s2` | 77 | left\_files Various — Tigrinya portion |
| `docx_s2` | 8 | Word documents |
| `telegram_s2` | 198 | Telegram channels |
| `Wikipedia_s2` | 187 | Wikipedia Tigrinya articles |
| `BBC_s2` | 82 | BBC Tigrinya articles (original scrape) |
| `VOA_s2` | 1 | VOA Tigrinya articles |
| `GeminiFiles` | 32 | Gemini Vision API extracted books |
| `wurayna_s2` | 19 + 1 JSONL | ዉራይና magazine (19 txt + 1 training JSONL) |
| `English_Documents_synthetic` | 27 txt + TSV | NLLB: English .docx files → Tigrinya |
| **TOTAL (txt files)** | **~786** | |

**HuggingFace (separate):** `tigrinya_squad.jsonl` — 46,737 QA records

### 11.2 Tigrinya — JSONL Training Records (`data/cleaned/final/tigrinya/`)

All JSONL datasets ready for direct training consumption:

All record counts below are verified from the training server (`/workspace/sft_data/tigrinya/`) diagnostic run 2026-08-11.

| Folder / File (server path under `/workspace/sft_data/tigrinya/`) | Records | Size | Type | Quality |
|--------------|---------|------|------|---------|
| `BBC_Tigrinya/bbc_tigrinya_training_ready.jsonl` | **46,185** | 56.6 MB | Human-authored | Gold |
| `hplt/hplt_tigrinya_training_ready_v2.jsonl` | **46,061** | 342 MB | Human-authored (web) | Gold |
| `Haddas_Ertra_OCR/haddas_ertra_ocr_training_ready.jsonl` | **32,880** | 41.7 MB | Human-authored (OCR) | Gold |
| `telegram_s2/telegram_s2_training_ready.jsonl` | **14,786** | 18.7 MB | Human-authored | Gold |
| `GoodTigrignaBooks_s2/GoodTigrignaBooks_s2_training_ready.jsonl` | **11,482** | 14.4 MB | Human-authored | Gold |
| `various_left_s2/various_left_s2_training_ready.jsonl` | **9,579** | 12.2 MB | Human-authored | Gold |
| `Chilot_Laws/chilot_laws_training_ready.jsonl` | **7,711** | 9.5 MB | Human-authored | Gold |
| `news_tigrinya/news_tigrinya.jsonl` | **4,730** | 26.3 MB | Human-authored | Gold |
| `Orthodox_s2/Orthodox_s2_training_ready.jsonl` | **3,108** | 4.0 MB | Human-authored | Gold |
| `Orthodox_left_s2/Orthodox_left_s2_training_ready.jsonl` | **2,722** | 3.5 MB | Human-authored | Gold |
| `ERIPM/eripm_tigrinya_training_ready.jsonl` | **1,961** | 2.4 MB | Human-authored | Gold |
| `various_s2/various_s2_training_ready.jsonl` | **1,564** | 1.9 MB | Human-authored | Gold |
| `wurayna_s2/wurayna_s2_training_ready.jsonl` | **1,373** | 1.9 MB | Human-authored | Gold |
| `masakhanews/masakhanews_tigrinya_cleaned.jsonl` | **1,355** | 8.0 MB | Human-authored | Gold |
| `TGHAT/tghat_training_ready.jsonl` | **1,184** | 1.7 MB | Human-authored | Gold |
| `InternetArchive_s2/InternetArchive_s2_training_ready.jsonl` | **809** | 1.1 MB | Human-authored | Gold |
| `BBC_s2/BBC_s2_training_ready.jsonl` | **847** | 991 KB | Human-authored | Gold |
| `Wikipedia_s2/Wikipedia_s2_training_ready_clean.jsonl` | **658** | 776 KB | Human-authored | Gold |
| `glocr/glocr_unsegmented_cleaned.jsonl` | **506** | 6.3 MB | Human-authored (OCR) | Gold |
| `wikipedia_native/wikipedia_tigrinya_cleaned.jsonl` | **373** | 739 KB | Human-authored | Gold |
| `docx_s2/docx_s2_training_ready.jsonl` | **187** | 351 KB | Human-authored | Gold |
| **Native total** | **~190,061** | ~556 MB | | |
| `gutenberg_tigrinya/gutenberg_tigrinya_FILTERED.jsonl` | **490 books** | 376 MB | Machine-translated (NLLB) | Silver |
| `Educational_Books_synthetic/educational_books_FILTERED.jsonl` | — | 16.9 MB | Machine-translated | Silver |
| `YouTube_EthioForum_synthetic/youtube_ethioforum_training_ready.jsonl` | **7,608** | 16.1 MB | Machine-translated | Silver |
| `TigrayGenocide_synthetic/tigray_genocide_CLEANED.jsonl` | — | 4.5 MB | Machine-translated | Silver |
| `Bible_Scripture_synthetic/Bible_Scripture_synthetic_training_ready.jsonl` | **2,045** | 2.4 MB | Mixed (MT + human-translated) | Silver |
| `BBC_Amharic_synthetic/bbc_amharic_synthetic_training_ready.jsonl` | **37** | 72 KB | Machine-translated | Silver |
| `english_news_translated/english_news_translated_pretrain.jsonl` | **6,463** | 15.0 MB | Machine-translated | Silver |
| `gutenberg_translated/gutenberg_translated_pretrain.jsonl` | **134,806** | 487 MB | Machine-translated | Silver |
| `open_textbooks_translated/open_textbooks_translated_pretrain.jsonl` | **212,118** | 707 MB | Machine-translated | Silver |
| `openstax_translated/openstax_translated_pretrain.jsonl` | — | 45.5 MB | Machine-translated | Silver |
| `wikipedia_translated/wikipedia_translated_pretrain.jsonl` | — | 44.6 MB | Machine-translated | Silver |
| `MMLU_Pro_synthetic/mmlu_pro_training_ready.jsonl` | **291** | 9.3 MB | Machine-translated | SFT only |
| `MMLU_Pro_synthetic/eval_HELD_OUT.jsonl` | **4** | — | Machine-translated | Evaluation only |
| `tigrigna_qa/tigrigna_qa_cleaned.jsonl` | — | 7.9 MB | Human-authored | SFT only |

**Quarantined / Excluded (not used in training):**

| File | Records | Reason |
|------|---------|--------|
| `MMLU_Pro_synthetic/quarantine.jsonl` | 68 | Low roundtrip similarity |
| `Educational_Books_synthetic/quarantine.jsonl` | 107 | Low roundtrip similarity |
| `YouTube_EthioForum_synthetic/quarantine.jsonl` | 31 | Foreign-script contamination |
| `Chilot_Laws/chilot_laws_excluded_table_garbage.jsonl` | 546 | Numeric table content |
| `TGHAT/tghat_excluded_non_article.jsonl` | 213 | Non-article pages |

### 11.3 Amharic (`data/cleaned/final/amharic/`)

| Folder | Files | Source |
|--------|-------|--------|
| `Bible_Scripture` | 693 | Biblical & scriptural texts |
| `Biography` | 171 | Biographies |
| `Children` | 21 | Children's literature |
| `Family_and_Marriage` | 12 | Family topics |
| `Fiction` | 190 | Fiction novels |
| `History` | 169 | History books |
| `Islam` | 46 | Islamic texts |
| `Orthodox_amharic` | 5 | Ethiopian Orthodox texts |
| `Reference` | 81 | Reference / encyclopedic |
| `Teachers` | 43 | Teacher resources |
| `Various` | 15 | Miscellaneous |
| `Various_left` | 12 | left\_files Various — Amharic portion |
| `from_tigrinya_orthodox` | 78 | Orthodox files reclassified from Tigrinya |
| `from_tigrinya_various` | 2 | Various files reclassified from Tigrinya |
| `docx_s2` | 4 | Word documents |
| `telegram_s2` | 742 | Telegram channels |
| **TOTAL** | **2,284** | |

**HuggingFace (separate):** `amharic_corpus.jsonl` — 707,649 records

---

## 12. Legacy `.txt` → JSONL Conversion (`convert_legacy_txt_folders.py`)

**Script:** `scripts/convert_legacy_txt_folders.py`

Converts older text-file-format corpus folders into training-ready JSONL. Applied to all 15 confirmed legacy folders after the main cleaning pipeline was complete.

**Cleaning applied during conversion:**
- Remove individually corrupted words (tokens containing U+FFFD replacement character)
- Chunk at real Ge'ez sentence boundaries (150–500 chars)
- Filter by minimum length and Ethiopic-script density (≥ 50%)
- Cross-file MD5 deduplication
- Repetition detection (4-gram repeat ratio > 30% → discard)
- Long-token diagnostic: tokens > 15 chars flagged as metadata (`long_token_count` field), not excluded

**Licensed-translation detection:** Files containing both a translation signal (`ምትርጓም`, `ተርጒሙ`, `ትርጉም ናይዛ`) AND a publisher-permission signal (`ፓብሊሽርስ`, `ስለ ዝፈቀዱለይ`) are excluded as likely licensed derivatives. `GoodTigrignaBooks_s2/Cleaned_barberpole` is whitelisted by explicit researcher decision.

**Confirmed legacy folders:**
```
BBC_s2, GoodTigrignaBooks_s2, Wikipedia_s2, GeminiFiles,
Bible_Scripture_synthetic, English_Documents_synthetic,
docx_s2, InternetArchive_s2, Orthodox_s2, Orthodox_left_s2,
telegram_s2, Various_s2, Various_left_s2, VOA_s2, wurayna_s2
```

**Usage:**
```
python scripts\convert_legacy_txt_folders.py --folder wurayna_s2 --sample 5  # dry run
python scripts\convert_legacy_txt_folders.py --folder wurayna_s2              # single folder
python scripts\convert_legacy_txt_folders.py --all                             # all 15 folders
```

---

## 13. Training Pipeline (Status as of 2026-08-11)

| Step | Script | Description | Status |
|------|--------|-------------|--------|
| 0 | `AI_Corpus_Editor/local_pipeline.py` | Final Gemini cleaning pass on remaining .txt files | 🔄 Partial (~40/198 files done) |
| 1 | `scripts/consolidate_datasets.py` | Build unified JSONL pre-training corpus | ✅ Done — consolidated to `/workspace/sft_data/tigrinya/` on server |
| 2 | *(hold-out)* | Extract perplexity test set — **before training** | 📋 Planned |
| 3 | `scripts/run_cpt.py` | **Continued Pre-Training — Gemma 4 E4B, full fine-tune** | 🔄 **Running on server** — started 2026-08-11 17:01 UTC+3, tmux session `cpt` |
| 4 | `scripts/generate_sft.py` | Generate grounded SFT instruction data (Gemini API + Ollama/vLLM fallback) | ✅ Pipeline ready; production run pending CPT completion |
| 5 | `scripts/20_*.py` | SFT instruction fine-tuning | 📋 Planned |
| 6 | `scripts/21_*.py` | Export to GGUF Q4\_K\_M for llama.cpp CPU deployment | 📋 Planned |

**CPT output directory (server):** `/workspace/atsbaha_tigrinya/checkpoints/cpt_combined/`
**CPT smoke run checkpoint:** `/workspace/atsbaha_tigrinya/checkpoints/smoke_cpt/` — archived, verified passing
**CPT log:** `/workspace/atsbaha_tigrinya/logs/cpt_combined_run.log`

**Model change note:** CPT is being performed on **Gemma 4 E4B** (not the originally planned Qwen 3 4B), using full fine-tune (not QLoRA). The CPT output (`stage2_final`) will be the base for SFT. The SFT model choice (Qwen 3 4B vs. the CPT-trained Gemma 4 E4B) will be decided after CPT evaluation.

---

## 14. Key File Paths Reference

| Item | Path |
|------|------|
| All scripts | `scripts/` |
| AI Corpus Editor | `AI_Corpus_Editor/` |
| Raw OCR books | `data/raw/ocr/` |
| Raw HuggingFace | `data/raw/huggingface/` |
| SFT datasets | `data/raw/hf_datasets/` |
| Raw Wikipedia | `data/raw/wikipedia/` |
| Raw websites | `data/raw/websites/` |
| Raw additional books | `data/raw/Additional Books/` |
| Raw wurayna magazine | `data/raw/ዉራይና መፅሄት wurayna/` |
| Extracted (intermediate) | `data/extracted/` |
| Cleaned Tigrinya (ocr stage) | `data/cleaned/ocr/tigrinya/` |
| Cleaned Amharic (ocr stage) | `data/cleaned/ocr/amharic/` |
| **Final Tigrinya (training)** | `data/cleaned/final/tigrinya/` |
| **Final Amharic (training)** | `data/cleaned/final/amharic/` |
| Parallel TSV files | `data/parallel/` (`Amharic_Tigrinya_Quran.tsv`, `EN_TI_Documents.tsv`) |
| Dedup logs | `logs/tigrinya_dedup_live_<timestamp>.txt` |
| AI Corpus Editor temp chunks | `AI_Corpus_Editor/temp/<filename>/` |
| AI Corpus Editor manifest | `AI_Corpus_Editor/manifest.json` |
| Gemini API keys | `AI_Corpus_Editor/.env` (`GEMINI_API_KEY_1`…`GEMINI_API_KEY_30`) |
| Gemini legacy key list | `scripts/gemini_keys.txt` |
| Tesseract path | `C:\Program Files\Tesseract-OCR\tesseract.exe` |
| HuggingFace model cache | Default HF cache (NLLB-200 models, ~2.6 GB for 1.3B) |
| Tigrinya word frequency cache | `data/cleaned/final/tigrinya/.tigrinya_word_freq_cache.json` |
| Chilot correction reference | `data/cleaned/final/tigrinya/chilot_confirmed_correct_words.txt` |

---

## 15. Script Reference

### Core Cleaning Scripts

| Script | Purpose |
|--------|---------|
| `extract_pdfs.py` | Extract text from digitally-typed PDFs (pdfplumber) |
| `ocr_scanned_pdfs.py` | OCR scanned PDFs with Tesseract (amh → tir fallback) |
| `extract_docx.py` | Extract text from Word (.docx) files incl. text boxes |
| `clean_ocr_corpus.py` | Amharic 4-stage cleaning pipeline |
| `dedup_tigrinya_corpus.py` | 6-pass cross-folder deduplication (both languages via `--dir`) |
| `clean_tigrinya_corpus.py` | Tigrinya 5-stage cleaning pipeline (Stage 1) |
| `deep_clean_ocr.py` | Deep OCR artifact cleaner (Stage 2, `--input`/`--output` args) |
| `stage2_clean.py` | Second-stage deep cleaning for both languages |
| `clean_tigrinya_bible.py` | Clean Tigrinya Bible text (verse numbers, headers, footnotes) |
| `clean_amharic_quran.py` | Clean Amharic Quran tafsir text (Roman numerals, footnotes, bullets, quote normalization) |
| `convert_legacy_txt_folders.py` | Convert legacy .txt folders to training-ready JSONL (15 folders) |
| `correct_geez_letter_confusion.py` | Correct Tesseract Ge'ez letter-confusion misreadings using validated substitution table |
| `strict_amharic_removal.py` | Remove Amharic-language contamination from Tigrinya-labeled files |

### Data Extraction / Scraping Scripts

| Script | Purpose |
|--------|---------|
| `gemini_extract.py` | Gemini Vision API PDF extraction (`--large` for > 100 pages) |
| `14_scrape_tigrinya_news.py` | Scrape BBC Tigrinya, TGHAT, ERIPM via Wayback Machine CDX API |
| `15_scrape_translate_bbc_amharic.py` | Scrape BBC Amharic + translate to Tigrinya via NLLB |
| `16_youtube_transcript_check.py` | Validate YouTube caption quality before translation |
| `17_youtube_translate.py` | Translate YouTube EthioForum Amharic captions → Tigrinya |
| `18_whisper_transcribe_tigrinya_youtube.py` | Transcribe Tigrinya YouTube content using Whisper |
| `extract_educational_books_stage_a.py` | Extract text from English educational textbook PDFs |
| `translate_educational_books_stage_b.py` | Translate extracted textbook text → Tigrinya via NLLB |
| `translate_educational_books.py` | Combined: extract + translate educational books |
| `20_scrape_shabait_pdfs.py` | Scrape Shabait.com (Eritrean newspaper) PDFs |
| `34_download_chilot_pdfs.py` | Download Tigray NRS legal gazette volumes from Chilot portal |
| `extract_haddas_eritra.py` | Extract text from Haddas Ertra newspaper archive PDFs |

### Translation Scripts (NLLB-200)

| Script | Purpose |
|--------|---------|
| `translate_quran_nllb.py` | Translate cleaned Amharic Quran → Tigrinya via NLLB-200 with checkpoint/resume |
| `translate_docx_nllb.py` | Translate 30 English `.docx` files → Tigrinya via NLLB-200; built-in extraction + cleaning + per-file checkpoint |
| `repair_repetitions.py` | Detect and re-translate NLLB output lines with repetition loops (`--mode docs` or `--mode quran`) |
| `translate_citg_magazine.py` | Special handler for CITG magazine: uses lxml `recover=True` to bypass XML parse error, then translates |
| `translate_amharic_sft_nllb.py` | Translate Amharic SFT instruction data → Tigrinya for cross-lingual SFT |
| `translate_multi_source_pretraining.py` | Multi-source batch translation pipeline for pretraining data augmentation |

### Finalization and Structuring Scripts

| Script | Purpose |
|--------|---------|
| `clean_bbc_boilerplate.py` | Remove BBC website navigation chrome and "Most read" widget text |
| `clean_chilot_bilingual_mixing.py` | Detect and remove Amharic-language sections from Tigrinya law volumes |
| `clean_haddas_ertra_ocr.py` | OCR artifact cleaning specific to Haddas Ertra newspaper typography |
| `clean_non_tigrinya_articles.py` | Filter non-Tigrinya articles from scraped BBC batch |
| `clean_telegram_chilot_volumes.py` | Process Chilot volumes distributed via Telegram channels |
| `dedupe_scraped_articles.py` | Near-duplicate removal for scraped web articles |
| `finalize_bbc_amharic.py` | Final quality filtering and JSONL export for BBC Amharic synthetic |
| `finalize_bbc_s2.py` | Update and finalize the BBC_s2 file-format corpus |
| `finalize_bbc_tigrinya.py` | Final quality filtering and segmentation for full BBC Tigrinya corpus |
| `finalize_eripm.py` | Final quality filtering and JSONL export for ERIPM |
| `finalize_tghat.py` | Final quality filtering and JSONL export for TGHAT |
| `flag_tghat_amharic_contamination.py` | Flag Tigrinya articles with Amharic contamination in TGHAT corpus |
| `structure_chilot_for_training.py` | Segment and structure Chilot law text for training use |
| `extract_clean_translate_chilot.py` | Full Chilot pipeline: extract → Ge'ez correction → clean → structure |

### Benchmark Translation

| Script | Purpose |
|--------|---------|
| `translate_mmlu_pro.py` | Translate MMLU-Pro questions/options to Tigrinya via NLLB + roundtrip scoring |
| `export_mmlu_pro.py` | Export MMLU-Pro translations to train/eval/quarantine splits |
| `mmlu_pro_diagnostic.py` | Analyse translation quality distributions by category |

### Corpus Assembly and Training Prep

| Script | Purpose |
|--------|---------|
| `consolidate_datasets.py` | Merge all JSONL sources into unified pretraining corpus with final dedup |
| `build_pretraining_corpus.py` | Build sentence-per-line pretraining corpus from cleaned files |
| `generate_grounded_sft_gemini.py` | Earlier Gemini-only SFT generation prototype (superseded by Script 55) |
| `generate_sft.py` | Full SFT generation pipeline — LLM-assisted tasks (explanation, title, summarization, multiturn, qa, cot) + four zero-LLM tasks (cloze, reorder, headline2body, crosslingual_explain); Gemini API with Ollama/vLLM fallback; qwen3 thinking-mode fix |
| `clean_amharic_corpus_lid.py` | Language-ID based cleaning pass on Amharic corpus |

### AI Corpus Editor (in `AI_Corpus_Editor/`)

| File | Purpose |
|------|---------|
| `local_pipeline.py` | Main orchestrator: quality gate → clean\_book → save → archive |
| `file_quality_checker.py` | Computes Ethiopic/mixed/digit ratios → CLEAN/GOOD/POOR/REJECT |
| `document_analyzer.py` | Suggests chunk size based on total character count |
| `adaptive_chunker.py` | Splits text at sentence boundaries to target chunk size |
| `cleaner.py` | Parallel ThreadPoolExecutor: dispatches chunks, resumes from workspace |
| `gemini_service.py` | Stage 1 OCR API client with retry/rotation/backoff |
| `language_filter.py` | Stage 2 language filter API client |
| `post_processor.py` | Stage 3 deterministic cleanup (whitespace, punctuation) |
| `key_manager.py` | Thread-safe 30-key rotation; distinguishes daily vs. per-minute quota |
| `workspace.py` | Per-file temp storage: `temp/<filename>/<NNNN>.txt` |
| `manifest.py` | JSON manifest tracking file completion status |
| `config.py` | All tuneable constants (models, chunk sizes, worker count, retry delays) |
| `prompt_loader.py` | Loads system prompts from `prompts/` directory |

---

## 16. SFT Instruction Data Generation — Script 55

**Script:** `scripts/generate_sft.py`

Generates supervised fine-tuning (SFT) instruction data from the cleaned Tigrinya and Amharic corpus. Produces conversation-format JSONL records in the Qwen 3 4B Instruct chat template (system / user / assistant turns). Supersedes the earlier Gemini-only prototype (`generate_grounded_sft_gemini.py`).

### 16.1 Pipeline Overview

```
Cleaned corpus chunks (JSONL per source)
          │
          ▼
┌─────────────────────────────────────────────┐
│  C8 Amharic-drift quality check             │
│  (rejects chunks drifted to Amharic)        │
└─────────────────────────────────────────────┘
          │
          ├──► Zero-LLM tasks (deterministic — no API call)
          │    cloze · reorder · headline2body · crosslingual_explain
          │         → SFT_output/group_c/<source>_sft.jsonl
          │
          └──► LLM-assisted tasks (Gemini → Ollama/vLLM fallback)
               explanation · title · summarization · multiturn · qa · cot
                    → SFT_output/group_a/<source>_sft.jsonl
```

### 16.2 LLM-Assisted Task Types

| Task | Description | Temperature | `num_predict` |
|------|-------------|-------------|---------------|
| `explanation` | Explain a concept extracted from the passage | 0.3 | 512 |
| `title` | Generate a descriptive title for the passage | 0.3 | 192 |
| `summarization` | Summarize the passage in 2–3 sentences | 0.3 | 512 |
| `multiturn` | 3-turn dialogue about the passage | 0.6 | 1024 |
| `qa` | Factual question–answer from the passage | 0.6 | 1024 |
| `cot` | Chain-of-thought Q&A (step-by-step reasoning) | 0.6 | 1536 |

**Few-shot grounding:** Summarization, explanation, and QA tasks inject 2 corpus-derived examples drawn from verified cloze/crosslingual records in the same source. This anchors the LLM in the actual language register of the corpus rather than generic instruction-following patterns.

### 16.3 Zero-LLM Deterministic Task Types

Four task types produce training records with no LLM API call. All apply the C8 Amharic-drift check and write to group_c.

#### Cloze (Fill-in-the-Blank)

Selects content words (≥ 5 Ethiopic chars, not in a stopword list) from a passage, masks with `_____`, and prompts the model to fill the blank.

- **Global cap:** `--cloze-limit 20000` (default)
- **Per-source cap:** `--cloze-per-source 1000` (default)
- Both limits enforced with thread-safe counters to prevent dataset imbalance

#### Sentence Reorder

Shuffles 4–7 sentences extracted from a passage and prompts the model to restore the correct order.

- Requires ≥ 4 sentences (split on Ge'ez terminators `།`, `፤`, `?`, `!`)
- Target answer: 1-indexed ordering (e.g., `3, 1, 4, 2, 5`)

#### Headline-to-Body

Prompts the model to write a news article body given only the headline topic. Applied exclusively to `masakhanews` source records where the body field contains ≥ 80 words.

#### Cross-Lingual Explanation

Given an English sentence and its Tigrinya NLLB translation (from `data/parallel/EN_TI_Documents.tsv`), prompts the model to explain non-obvious words or cultural references in the Tigrinya version.

- **Global cap:** 10,000 pairs
- Deduplication against already-used chunk IDs prevents repeats
- Called once before the main source loop

### 16.4 Backend Configuration

Two-tier fallback architecture:

```
Priority 1: Gemini API
    (rotating keys from AI_Corpus_Editor/.env)
    → All 54 remaining keys hit daily quota → skip Gemini tier
            ↓
Priority 2: Local backend
    --backend ollama  →  localhost:11434  (ollama Python package)
    --backend vllm    →  localhost:8000/v1  (OpenAI-compatible endpoint)
```

**Key arguments:**

```bash
--local-model qwen3:32b    # Model name for the local backend (default)
--backend ollama           # Backend: ollama | vllm  (default: ollama)
--no-think                 # Suppress qwen3 native thinking tokens (default: ON)
--think                    # Explicitly enable thinking mode
--workers N                # Thread workers (vLLM auto-sets to 8)
--cloze-limit N            # Global cloze record cap (default 20000)
--cloze-per-source N       # Per-source cloze cap (default 1000)
--source SOURCE            # Single source name, or "all"
--resume                   # Skip sources with existing output files
```

**Module-level globals (set by `main()` before workers spawn):**
```python
_LOCAL_MODEL = "qwen3:32b"   # --local-model value
_BACKEND     = "ollama"      # --backend value
_NO_THINK    = [True]        # --no-think flag (list so threads share one reference)
```

**API key source:** a local `.env` file, never committed. Keys are read from the environment; see `.env.example`.

**Training server:** SSH alias `pro6000-training` (<server-ip> port <port>); conda environment `training` (use `python` directly — it is always active on the server).

### 16.5 qwen3 Thinking Mode Fix

qwen3 models are hybrid reasoning models with native `<think>` token generation **enabled by default**. Two failure modes in SFT generation:

1. **Budget exhaustion:** Reasoning tokens consume `num_predict`, leaving insufficient budget for the actual answer.
2. **Training contamination:** Raw `<think>` blocks are stored in records, corrupting SFT examples.

**Fixes implemented:**

| Fix | Implementation |
|-----|----------------|
| `--no-think` (default ON) | Prepends `/no_think` system tag to Ollama prompts |
| `strip_reasoning()` | Strips `<think>…</think>` from every stored response defensively |
| Per-task `num_predict` | title=192, explanation/summarization=512, multiturn/qa=1024, cot=1536 |
| Temperature 0.3 for structured tasks | explanation, title, summarization (reduced from 0.7) |
| Mode-aware CoT prompt | `--no-think`: inline step-by-step format; `--think`: expects `<think>` block |
| `has_cot` vs `expect_think` | `expect_think = has_cot AND NOT _NO_THINK[0]` — prevents double-booking |

**Two CoT collision bugs found and fixed:**

- **Bug A:** CoT prompt requested a `<think>` block, but `--no-think` suppressed it → `missing_think_block` rejection on every CoT record. Fix: CoT prompt is now mode-aware; with thinking off, uses explicit inline numbered-steps format.
- **Bug B:** The `<think>` block was prepended to the full raw response before the `ሕቶ:` line, so `parse_qa()` never found it inside the answer region. Fix: block is now attached to the parsed answer segment, not the pre-parse text.

### 16.6 Quality Results (A/B Test — AB_new)

Test run against a representative slice of corpus sources:

| Metric | Value |
|--------|-------|
| Total records generated | 11,462 |
| Overall rejection rate | 1.2% |
| `missing_think_block` rejections (before CoT bug fix) | 27 |
| `missing_think_block` rejections (after CoT bug fix) | 0 (AB_new2 confirmation pending) |
| Crosslingual_explain records (test slice) | 10 |
| Model | qwen3:32b via Ollama on pro6000-training |

**Rejection reasons tracked:** `empty_response`, `too_short`, `too_long`, `missing_think_block`, `amharic_drift`, `parse_error`.

### 16.7 SFT Record Format

```json
{
  "messages": [
    {"role": "system",    "content": "ብትግርኛ ምለሽ።"},
    {"role": "user",      "content": "ኣብ ትሕቲ ዝስዕብ ጽሑፍ ነቲ ዘይተቐምጠ ቃል ምጻእ…\n_____"},
    {"role": "assistant", "content": "ምምሕዳር"}
  ],
  "task_type":  "cloze",
  "source":     "bbc_tigrinya",
  "chunk_id":   "bbc_tigrinya_0042",
  "model":      "qwen3:32b",
  "cot_style":  "inline"
}
```

**`cot_style` field:** `"inline"` (thinking off — reasoning appears inside the answer) or `"think_block"` (thinking on — separate `<think>` section). Allows downstream filtering to keep or discard CoT reasoning traces independently.

**Output locations:**

| Group | Path | Task types |
|-------|------|------------|
| group_a | `SFT_output/group_a/<source>_sft.jsonl` | LLM-assisted (explanation, title, summarization, multiturn, qa, cot) |
| group_c | `SFT_output/group_c/<source>_sft.jsonl` | Zero-LLM (cloze, reorder, headline2body, crosslingual_explain) |

### 16.8 Usage

```bash
# On training server (ssh pro6000-training), inside conda training env:

# Quick quality test — single source, 100 records:
python scripts/generate_sft.py \
  --source bbc_tigrinya --limit 100 \
  --local-model qwen3:32b --backend ollama --no-think

# Full production run (resume-safe — skips completed sources):
python scripts/generate_sft.py \
  --source all --resume \
  --local-model qwen3:32b --backend ollama --no-think \
  --workers 4 \
  --cloze-limit 20000 --cloze-per-source 1000

# vLLM backend (auto-sets --workers 8 for parallel throughput):
python scripts/generate_sft.py \
  --source all --resume \
  --local-model Qwen/Qwen3-32B --backend vllm --no-think
```

---

## 17. `filter_gutenberg_tigrinya` — Gutenberg Tigrinya Quality Filter

**Script:** `scripts/filter_gutenberg_tigrinya.py`

**Source:** `gutenberg_tigrinya/gutenberg_tigrinya.jsonl` — 490 books averaging ~315 KB chars each (154 MB chars total). **CRITICAL: This is NLLB machine-translated text, not native Tigrinya.** The folder name lacks the `_translated` suffix that all other MT sources carry, which has caused repeated misclassification as native. The error recurred 3 times in development. See Section 18 for provenance details.

### 17.1 Design Rationale — One Record Per Book

`run_cpt`'s `ChunkedTextDataset` concatenates records with EOS separators and windows them into `max_seq_len` blocks. Pre-chunking 490 books into ~100,000 pieces would insert ~100,000 EOS tokens into continuous prose, training the model to stop every 375 tokens. The correct approach: chunk at ~1,500 chars for **filtering** (to discard bad paragraphs without discarding the whole book), then rejoin surviving chunks into **one record per book**. Each book receives one EOS and spans ~56 continuous windows — appropriate granularity for long-range modeling.

### 17.2 Filters (Applied at Chunk Level, Rejoined Per Book)

| Filter | Condition | Action |
|--------|-----------|--------|
| `too_short` | chunk < 120 chars after strip | Reject chunk |
| `low_ethiopic` | Ethiopic letter share < 65% of letter-only chars | Reject chunk |
| `repetition` | Any sentence appears ≥ 3× in the chunk | Reject chunk |
| `amharic_drift` | Chunk token in AMHARIC_ONLY set (from Script 55) | Reject chunk |
| `duplicate_chunk` | Exact MD5 match against previously seen chunks (cross-book) | Reject chunk |

The duplicate_chunk filter catches Project Gutenberg boilerplate (licence text, transcriber notes) repeated across books. Measured at 10,342 duplicate paragraphs / 10,487 total instances across the 490-book corpus.

**Why not book-level MinHash:** Book-level Jaccard over word 5-gram shingles was tested across 12 sampled books. Max pairwise similarity was 0.0005 against a threshold of 0.80. 490 distinct books are nowhere near similar enough for MinHash to trigger. The boilerplate that recurs is a tiny fraction of each book — invisible at book level, caught immediately by per-chunk exact hashing.

### 17.3 Orthographic Variant Report (Thesis Artefact, Never Filtered)

Detects sentences where ≥ 3 distinct words share the same 3-char prefix within any 5-word window. Calibrated for Ge'ez syllabary (3-char prefix = one syllable root; 5-char prefix is too long). Measured rate: **0.28% of sentences flagged**. Report rate in thesis as known residual property of NLLB Tigrinya output — do not filter on it.

### 17.4 Low-Retention Warning

Books retaining < 80% of their raw chunks are flagged with a `[WARN]` line. Measured: p1=82%, median=97% retention. The 80% threshold catches genuine outliers (e.g., books whose OCR was entirely boilerplate).

### 17.5 Output

| File | Description |
|------|-------------|
| `gutenberg_tigrinya/gutenberg_tigrinya_FILTERED.jsonl` | Quality-filtered, one record per book (376 MB) |
| `gutenberg_tigrinya/gutenberg_tigrinya.jsonl` | Original unfiltered corpus (388 MB) — **never modify** |

JSONL fields per record: `text`, `source`, `subject`, `book_id`, `chunks_kept`, `chunks_total`, `ethiopic_ratio`

### 17.6 Usage

```bash
python scripts/filter_gutenberg_tigrinya.py --diagnostic   # check stats, no output written
python scripts/filter_gutenberg_tigrinya.py --run           # write FILTERED.jsonl
```

---

## 18. CPT Data Provenance and Source Classification

### 18.1 CRITICAL: gutenberg_tigrinya Is Machine-Translated

`gutenberg_tigrinya/` contains NLLB output of English Gutenberg books translated into Tigrinya. It is **NOT** original Tigrinya-language text. The folder name lacks the `_translated` suffix that every other MT source carries, which has caused this to be misclassified as native on three separate occasions in the development log.

**Evidence:** The first record (`1436_A_Voyage_to_Abyssinia`) opens with a Project Gutenberg transcriber's note ("prepared from an 1887 Cassell & Company edition by Les Bowler, St Ives, Dorset") rendered into Tigrinya. Gutenberg hosts no Tigrinya edition — it is the English book number. The text also contains four orthographic variants of one root in a single clause: a classic NLLB decoding artefact.

**Correct classification:** MT (translated), Stage 1 only. Do NOT include in Stage 2 anneal. Use `gutenberg_tigrinya_FILTERED.jsonl` (output of `filter_gutenberg_tigrinya`), not the raw file.

### 18.2 HPLT Tigrinya — Confirmed Native

`hplt/hplt_tigrinya_training_ready_v2.jsonl` (342 MB, 46,061 records) is confirmed native Tigrinya. Coworker analysis of 40,000 records found the bulk is VOA Tigrinya, Radio Erena, Assenna, Harnnet, BBC — all native Tigrinya outlets. Only 0.5% of records are under non-Tigrinya URL paths.

**Register note:** ~12% is religious institutional content (Vatican News, JW.org, bible.is, lisantewahdo) — formulaic, archaic register. Combined with `Orthodox_s2` and `Orthodox_left_s2`, religious content is a non-trivial share of the native corpus. Document in thesis limitations section.

### 18.3 CPT v1 Source Classification

#### Native Tigrinya — 21 Sources (Stage 1 + Stage 2)

| Source | File | Records | Size |
|--------|------|---------|------|
| BBC_Tigrinya | bbc_tigrinya_training_ready.jsonl | 46,185 | 56.6 MB |
| hplt | hplt_tigrinya_training_ready_v2.jsonl | 46,061 | 342 MB |
| Haddas_Ertra_OCR | haddas_ertra_ocr_training_ready.jsonl | 32,880 | 41.7 MB |
| telegram_s2 | telegram_s2_training_ready.jsonl | 14,786 | 18.7 MB |
| GoodTigrignaBooks_s2 | GoodTigrignaBooks_s2_training_ready.jsonl | 11,482 | 14.4 MB |
| various_left_s2 | various_left_s2_training_ready.jsonl | 9,579 | 12.2 MB |
| Chilot_Laws | chilot_laws_training_ready.jsonl | 7,711 | 9.5 MB |
| news_tigrinya | news_tigrinya.jsonl | 4,730 | 26.3 MB |
| Orthodox_s2 | Orthodox_s2_training_ready.jsonl | 3,108 | 4.0 MB |
| Orthodox_left_s2 | Orthodox_left_s2_training_ready.jsonl | 2,722 | 3.5 MB |
| ERIPM | eripm_tigrinya_training_ready.jsonl | 1,961 | 2.4 MB |
| various_s2 | various_s2_training_ready.jsonl | 1,564 | 1.9 MB |
| wurayna_s2 | wurayna_s2_training_ready.jsonl | 1,373 | 1.9 MB |
| masakhanews | masakhanews_tigrinya_cleaned.jsonl | 1,355 | 8.0 MB |
| TGHAT | tghat_training_ready.jsonl | 1,184 | 1.7 MB |
| InternetArchive_s2 | InternetArchive_s2_training_ready.jsonl | 809 | 1.1 MB |
| BBC_s2 | BBC_s2_training_ready.jsonl | 847 | 991 KB |
| Wikipedia_s2 | Wikipedia_s2_training_ready_clean.jsonl | 658 | 776 KB |
| glocr | glocr_unsegmented_cleaned.jsonl | 506 | 6.3 MB |
| wikipedia_native | wikipedia_tigrinya_cleaned.jsonl | 373 | 739 KB |
| docx_s2 | docx_s2_training_ready.jsonl | 187 | 351 KB |
| **TOTAL** | | **~190,061** | **~556 MB** |

#### Translated/Synthetic — 11 Sources (Stage 1 Only, 50% by Character Count)

| Source | File | Size | Sub-type |
|--------|------|------|----------|
| open_textbooks_translated | open_textbooks_translated_pretrain.jsonl | 707 MB | MT |
| gutenberg_translated | gutenberg_translated_pretrain.jsonl | 487 MB | MT |
| gutenberg_tigrinya | gutenberg_tigrinya_FILTERED.jsonl | 376 MB | MT (mislabeled — see §18.1) |
| openstax_translated | openstax_translated_pretrain.jsonl | 45.5 MB | MT |
| wikipedia_translated | wikipedia_translated_pretrain.jsonl | 44.6 MB | MT |
| english_news_translated | english_news_translated_pretrain.jsonl | 15.0 MB | MT |
| YouTube_EthioForum_synthetic | youtube_ethioforum_training_ready.jsonl | 16.1 MB | Synthetic |
| Educational_Books_synthetic | educational_books_FILTERED.jsonl | 16.9 MB | Synthetic |
| TigrayGenocide_synthetic | tigray_genocide_CLEANED.jsonl | 4.5 MB | Synthetic |
| Bible_Scripture_synthetic | Bible_Scripture_synthetic_training_ready.jsonl | 2.4 MB | Mixed |
| BBC_Amharic_synthetic | bbc_amharic_synthetic_training_ready.jsonl | 72 KB | Synthetic |

#### Excluded from CPT

| Source | Reason |
|--------|--------|
| MMLU_Pro_synthetic | QA format — reserve for SFT evaluation |
| tigrigna_qa | QA format — SFT Group A |
| all_translated_pretrain.jsonl | Likely duplicate of 5 MT sources; dedup check required before v2 |
| Educational_Books_synthetic/educational_books_training_ready.jsonl | Use FILTERED version instead |
| TigrayGenocide_synthetic/tigray_genocide_training_ready.jsonl | Use CLEANED version instead |
| gutenberg_tigrinya/gutenberg_tigrinya.jsonl | Use FILTERED version instead |

---

## 19. Continued Pre-Training (CPT) — `run_cpt`

**Script:** `scripts/run_cpt.py`
**Server:** `pro6000-training:/workspace/atsbaha_tigrinya/`
**Status (2026-08-11):** Full run launched 17:01 UTC+3, tmux session `cpt`

### 19.1 Model Architecture

| Property | Value |
|----------|-------|
| Base model | `google/gemma-4-E4B-it` |
| Total parameters | 7.94B |
| Trainable (language model) | 7.47B (94.1%) |
| Frozen (vision + audio towers) | 472M |
| Vocabulary size | 262,144 |
| dtype | bfloat16 |
| Fine-tune method | Full fine-tune (no LoRA/QLoRA) |
| Sequence length | 4,096 tokens |
| Effective batch size | 32 (batch_size=2 × grad_accum=16) |

**Why full fine-tune:** Gemma 4 E4B is a multimodal model (vision + audio towers present). The text-only CPT freezes the vision and audio towers (FREEZE_KEYS pattern) and fully trains the language model — 42 transformer layers, embed_tokens, per_layer_embeddings. QLoRA is not used because the goal is maximal Tigrinya language capability, and the server GPU (80 GB) can accommodate full fine-tune.

**Why Gemma 4 E4B instead of Qwen 3 4B:** Gemma 4 E4B provides a larger parameter budget (7.47B trainable vs. ~4B for Qwen 3 4B) within the same deployment constraint. The CPT-trained model will be quantized to GGUF for CPU deployment regardless of the base architecture.

### 19.2 Two-Stage CPT Methodology

#### Stage 1 — Bulk Training (50/50 Native + Translated)

- **Mix:** Character-balanced 50% native / 50% translated+synthetic
- **Rationale:** Translated data provides broad vocabulary coverage and grammatical exposure before the annealing phase corrects the register toward native Tigrinya.
- **Learning rate:** 2e-5 with linear warmup
- **Early stopping:** patience=3 evaluations (eval every ~10% of epoch)

#### Stage 2 — Native Annealing

- **Mix:** Native Tigrinya only (all 21 native sources)
- **Rationale:** Removes translationese bias introduced by Stage 1 synthetic data. The model's final register should match native Tigrinya text distribution.
- **Learning rate:** 5e-6 (lower LR for fine annealing)
- **Epochs:** 3 passes over native corpus
- **Translationese monitor:** If `native_PPL` rises while `translated_PPL` falls between Stage 1 and Stage 2, this signals translationese bias — expected to be corrected by Stage 2.

### 19.3 Safety Mechanisms in `run_cpt`

Three-layer protection against silent weight-loading failure (the original bug found in development: Gemma 4's multimodal checkpoint stores weights under `model.language_model.*` but `Gemma4ForCausalLM` expects `model.*`, causing a silent zero-weight load with loss ≈ ln(262144) = 12.47):

| Layer | Mechanism | Trigger |
|-------|-----------|---------|
| 1 | `output_loading_info=True` → missing-key fraction check | > 25% LM layer weights missing → reject class, try next candidate |
| 2 | Pre-training loss sanity check (`_check_pretrain_loss`) | Forward pass on real BBC Tigrinya text before training; loss > 10.0 → abort |
| 3 | `_EvalMemoryCallback.on_log` | eval_loss > 8.0 during training → RuntimeError |

**Model loading strategy:** `AutoModelForMultimodalLM` is tried first (loads Gemma 4 via multimodal namespace), then `Gemma4ForConditionalGeneration`, then `Gemma4ForCausalLM`, then `AutoModelForCausalLM`. First candidate that passes the missing-key fraction check is used.

**Random-weight detection:** A correctly loaded Gemma 4 E4B model scores BBC Tigrinya text at loss ≈ 7.47 (well below the random baseline of 12.48). This was verified in both smoke run and full run.

### 19.4 Smoke Run Results (2026-08-11)

| Metric | Value |
|--------|-------|
| Stage 1 sanity loss (pre-training) | 7.4660 |
| Stage 2 sanity loss (from stage1_final) | 2.8121 |
| Stage 1 eval_loss (step 20) | 2.717 |
| Stage 2 eval_loss (step 20) | 2.612 |
| Stage 1 PPL (post-training) | 15.08 |
| Stage 2 PPL (post-training) | 13.63 |
| Peak VRAM | 75.94 GB |
| Stage 1 throughput | ~0.023 steps/s (41–43 s/step) |

Stage 2 PPL (13.63) < Stage 1 PPL (15.08): annealing worked as expected.

Four artefacts verified after smoke run:
- `smoke_cpt/stage1_ckpts/checkpoint-10/` ✓
- `smoke_cpt/stage1_final/` ✓
- `smoke_cpt/stage2_ckpts/checkpoint-10/` ✓
- `smoke_cpt/stage2_final/` ← use this for SFT

### 19.5 Full Training Run (cpt_combined)

| Property | Value |
|----------|-------|
| Run name | `cpt_combined` |
| Started | 2026-08-11 17:01:38 (UTC+3) |
| Server session | `tmux attach -t cpt` on `pro6000-training` |
| Output | `/workspace/atsbaha_tigrinya/checkpoints/cpt_combined/` |
| Log | `/workspace/atsbaha_tigrinya/logs/cpt_combined_run.log` |
| Native sources | 21 (all confirmed above) |
| Translated/synthetic sources | 11 (5 MT + 6 synthetic) |
| Stage 1 chunks | ~70,214 (287.6M tokens) |
| Stage 1 steps | 2,197 (~26 hours estimated) |
| Stage 1 mix | 180,558 native (196.7M chars) + 125,901 translated (196.7M chars) = 306,459 texts |
| Stage 1 LR | 2e-5 |
| Stage 2 LR | 5e-6 |
| Save checkpoint every | 100 steps |
| Eval every | 219 steps (~10 evals per stage) |
| Early stopping patience | 3 evals |

### 19.6 Usage

```bash
# On server, from /workspace/atsbaha_tigrinya:

# Diagnostic (verify all sources, estimate tokens):
python scripts/run_cpt.py --diagnostic \
  --model google/gemma-4-E4B-it \
  --native-glob <21 paths> \
  --translated-glob <11 paths> \
  --probe-file /workspace/sft_data/tigrinya/BBC_Tigrinya/bbc_tigrinya_training_ready.jsonl \
  --output /workspace/atsbaha_tigrinya/checkpoints/cpt_combined \
  2>&1 | tee /workspace/atsbaha_tigrinya/logs/cpt_combined_diag.log

# Resume Stage 1 from checkpoint (if interrupted):
python scripts/run_cpt.py --run \
  --resume-stage1 /workspace/atsbaha_tigrinya/checkpoints/cpt_combined/stage1_ckpts/checkpoint-N \
  [... same sources and flags ...]

# Skip Stage 1, start Stage 2 from saved stage1_final:
python scripts/run_cpt.py --run \
  --resume-from /workspace/atsbaha_tigrinya/checkpoints/cpt_combined/stage1_final \
  [... same sources and flags ...]

# Check training progress:
tmux attach -t cpt        # attach to running session; Ctrl+B D to detach

# Check timing after completion:
grep -E "stage1\] starting|stage2\] starting|CPT COMPLETE" \
  /workspace/atsbaha_tigrinya/logs/cpt_combined_run.log
```
