"""
Generates a comprehensive Word document (.docx) summarizing:
- What has been accomplished in the Amharic-Tigrigna LLM project
- Current dataset statistics
- Remaining tasks and pipeline steps
Output: Amharic_Tigrigna_LLM_Progress_Report.docx (project root)
"""

from docx import Document
from docx.shared import Pt, RGBColor, Inches, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_ALIGN_VERTICAL
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import datetime

OUTPUT_FILE = "Amharic_Tigrigna_LLM_Progress_Report.docx"


# ── Helpers ────────────────────────────────────────────────────────────────

def set_font(run, bold=False, italic=False, size=11, color=None):
    run.bold = bold
    run.italic = italic
    run.font.size = Pt(size)
    if color:
        run.font.color.rgb = RGBColor(*color)

def heading1(doc, text):
    p = doc.add_heading(text, level=1)
    p.runs[0].font.color.rgb = RGBColor(0x1F, 0x49, 0x7D)
    return p

def heading2(doc, text):
    p = doc.add_heading(text, level=2)
    p.runs[0].font.color.rgb = RGBColor(0x2E, 0x74, 0xB5)
    return p

def heading3(doc, text):
    return doc.add_heading(text, level=3)

def para(doc, text="", bold_prefix=None):
    p = doc.add_paragraph()
    if bold_prefix:
        r = p.add_run(bold_prefix + " ")
        set_font(r, bold=True)
    if text:
        r = p.add_run(text)
        set_font(r)
    return p

def bullet(doc, text, bold_prefix=None, level=0):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.left_indent = Inches(0.25 * (level + 1))
    if bold_prefix:
        r = p.add_run(bold_prefix + ": ")
        set_font(r, bold=True)
    r = p.add_run(text)
    set_font(r)
    return p

def add_table(doc, headers, rows, col_widths=None):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    # Header row
    hdr = table.rows[0]
    for i, h in enumerate(headers):
        cell = hdr.cells[i]
        cell.text = h
        for run in cell.paragraphs[0].runs:
            run.bold = True
            run.font.size = Pt(10)
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        tc = cell._tc
        tcPr = tc.get_or_add_tcPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:fill"), "2E74B5")
        shd.set(qn("w:color"), "FFFFFF")
        shd.set(qn("w:val"), "clear")
        tcPr.append(shd)
        for run in cell.paragraphs[0].runs:
            run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    # Data rows
    for ri, row_data in enumerate(rows):
        row = table.rows[ri + 1]
        for ci, val in enumerate(row_data):
            cell = row.cells[ci]
            cell.text = str(val)
            cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.LEFT
            for run in cell.paragraphs[0].runs:
                run.font.size = Pt(10)
        if ri % 2 == 0:
            for cell in row.cells:
                tc = cell._tc
                tcPr = tc.get_or_add_tcPr()
                shd = OxmlElement("w:shd")
                shd.set(qn("w:fill"), "DEEAF1")
                shd.set(qn("w:val"), "clear")
                tcPr.append(shd)
    if col_widths:
        for i, w in enumerate(col_widths):
            for row in table.rows:
                row.cells[i].width = Inches(w)
    return table

def divider(doc):
    doc.add_paragraph("─" * 80)


# ── Main ───────────────────────────────────────────────────────────────────

def build_document():
    doc = Document()

    # Page margins
    for section in doc.sections:
        section.top_margin    = Cm(2.5)
        section.bottom_margin = Cm(2.5)
        section.left_margin   = Cm(3)
        section.right_margin  = Cm(2)

    # ── TITLE PAGE ──────────────────────────────────────────────────────
    doc.add_paragraph()
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = title.add_run("AMHARIC–TIGRIGNA OFFLINE LLM\nPROJECT PROGRESS REPORT")
    r.bold = True
    r.font.size = Pt(20)
    r.font.color.rgb = RGBColor(0x1F, 0x49, 0x7D)

    doc.add_paragraph()
    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = sub.add_run("A comprehensive record of completed work, current dataset status,\nand remaining pipeline steps toward thesis completion")
    r.italic = True
    r.font.size = Pt(12)

    doc.add_paragraph()
    info = doc.add_paragraph()
    info.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = info.add_run(
        f"Prepared by: Atsbaha Teweldemedhn\n"
        f"Institution: Mekelle University\n"
        f"Date: {datetime.date.today().strftime('%B %d, %Y')}\n"
        f"Contact: atsbaha.teweldemedhn@mu.edu.et"
    )
    r.font.size = Pt(11)

    doc.add_page_break()

    # ── SECTION 1: PROJECT OVERVIEW ─────────────────────────────────────
    heading1(doc, "1. Project Overview")

    para(doc,
        "This project aims to build the first offline, bilingual conversational AI assistant "
        "for Amharic and Tigrigna — two major Semitic languages of Ethiopia and Eritrea. "
        "The system will run entirely on low-end CPU hardware (Intel i3/i5, 4–8 GB RAM) "
        "with no internet connection, targeting internet cafes and public access points "
        "in Addis Ababa and Asmara."
    )

    doc.add_paragraph()
    heading2(doc, "1.1 Research Motivation")
    bullet(doc, "Over 57 million Amharic speakers and 9 million Tigrigna speakers have no access to AI assistants in their native languages.")
    bullet(doc, "Existing tools (ChatGPT, Gemini) require internet and do not support Ge'ez script effectively.")
    bullet(doc, "No prior work combines both languages in a single offline-deployable conversational model.")
    bullet(doc, "This work targets the poorest hardware segment — machines that cannot run GPU-accelerated models.")

    doc.add_paragraph()
    heading2(doc, "1.2 Novel Research Contributions")
    add_table(doc,
        ["#", "Contribution", "Why It Is Novel"],
        [
            ["1", "First bilingual Amharic + Tigrigna conversational LLM", "No prior model handles both languages together"],
            ["2", "Largest Ge'ez-script corpus for LLM training (4,144+ books)", "Previous datasets had <100M tokens; this exceeds 1B tokens"],
            ["3", "CPU-optimized offline deployment for Ethiopian hardware", "No prior work targets Intel i3/i5, 4GB RAM, no internet"],
            ["4", "Qwen 3 4B fine-tuned for Ge'ez script", "Stronger base model than Llama 2 (Walia-LLM) or mT5 (EthioLLM)"],
            ["5", "Tigrigna-specific coverage", "Tigrigna is less studied than Amharic — significant literature gap"],
        ],
        col_widths=[0.3, 2.8, 3.0]
    )

    doc.add_paragraph()
    heading2(doc, "1.3 Technical Approach")
    add_table(doc,
        ["Component", "Choice", "Reason"],
        [
            ["Base Model", "Qwen 3 4B Instruct (2507)", "119 languages, better Ge'ez tokenizer, Apache 2.0 license"],
            ["Training Method", "Unsloth + QLoRA", "Fits in 24GB VRAM (RTX 4090), 3× faster than standard training"],
            ["Training Strategy", "Two-phase: Pre-training → SFT", "Phase 1 teaches language; Phase 2 teaches conversation"],
            ["Deployment Format", "GGUF Q4_K_M", "Runs on 4GB RAM CPU with llama.cpp — no GPU needed"],
            ["Training Hardware", "NVIDIA RTX 4090 (24GB)", "Available at Mekelle University"],
            ["Deployment Hardware", "Intel i3/i5, 4–8GB RAM", "Standard internet cafe hardware in Ethiopia/Eritrea"],
        ],
        col_widths=[1.8, 2.2, 2.6]
    )

    doc.add_page_break()

    # ── SECTION 2: TRAINING STRATEGY ────────────────────────────────────
    heading1(doc, "2. Training Strategy Explained")

    para(doc,
        "The model is trained in two sequential phases. This two-phase approach is essential "
        "because a base multilingual model (Qwen 3 4B) already knows how to follow instructions "
        "but does not know Amharic or Tigrigna well. The two phases fix this step by step."
    )

    doc.add_paragraph()
    heading2(doc, "Phase 1: Unsupervised Continued Pre-Training")
    para(doc,
        "In this phase, the model reads raw text from books, Wikipedia, news articles, "
        "and other sources — with no questions or answers, just plain text. "
        "The model learns to predict the next word, which forces it to learn "
        "Amharic and Tigrigna vocabulary, grammar, and sentence patterns."
    )
    bullet(doc, "Input data: All extracted .txt files from books + public raw datasets")
    bullet(doc, "Training objective: Next-token prediction (unsupervised)")
    bullet(doc, "Duration estimate: 2–4 days on RTX 4090")
    bullet(doc, "Expected outcome: Model can read and generate fluent Amharic and Tigrigna text")

    doc.add_paragraph()
    heading2(doc, "Phase 2: Supervised Fine-Tuning (SFT)")
    para(doc,
        "In this phase, the model is trained on instruction–response pairs: "
        "a human asks a question and the model learns to give a helpful answer. "
        "This transforms it from a 'text completion engine' into a 'conversational assistant'."
    )
    bullet(doc, "Input data: Alpaca Tigrinya (114,004 records), Tigrinya SQuAD Q&A, EN↔TI translation pairs formatted as instructions")
    bullet(doc, "Training objective: Learn to follow instructions and answer questions correctly")
    bullet(doc, "Duration estimate: 4–8 hours on RTX 4090")
    bullet(doc, "Expected outcome: Model greets users, answers questions, explains topics in Amharic and Tigrigna")

    doc.add_paragraph()
    p = doc.add_paragraph()
    r = p.add_run("Practical difference after deployment:")
    r.bold = True
    r.font.size = Pt(11)

    add_table(doc,
        ["User Says", "Without SFT (Phase 1 only)", "With SFT (Both Phases)"],
        [
            ["ሰላም (Hello)", '"ሰላም ዓለም... ሰላም ለሁሉም..." (continues text, ignores user)', '"ሰላም! እንዴት ልረዳዎ? (Hello! How can I help you?)"'],
            ["ኢትዮጵያ ምንድናት? (What is Ethiopia?)", "Generates random text about nearby topics", '"ኢትዮጵያ በምስራቅ አፍሪካ የምትገኝ አገር ናት..." (Gives a proper answer)'],
        ],
        col_widths=[1.5, 2.5, 2.6]
    )

    doc.add_page_break()

    # ── SECTION 3: DATA COLLECTION ──────────────────────────────────────
    heading1(doc, "3. Data Collection — Completed")

    para(doc,
        "Data collection covered four categories: books (PDF), structured datasets from "
        "HuggingFace, news and web articles, and Wikipedia. All data is stored under "
        "F:\\Amharic - Tigrigna Project\\data\\raw\\"
    )

    doc.add_paragraph()
    heading2(doc, "3.1 Books and PDF Documents")
    add_table(doc,
        ["Source", "Language", "Count", "Location", "Notes"],
        [
            ["good-amharic-books.com", "Amharic", "1,316 PDFs", "data/raw/books/01_Amharic/", "Categorized by topic (Fiction, Biography, History, etc.)"],
            ["Telegram: Betemetsahfti", "Amharic + Tigrigna", "2,844 PDFs", "data/raw/books/03_Telegram_Mixed/", "Downloaded via Script 09 — mix of both languages"],
            ["Various Tigrigna sources", "Tigrigna", "96 PDFs", "data/raw/books/02_Tigrigna/", "Orthodox, Internet Archive, GoodAmharicBooks"],
            ["Word documents (.docx/.doc)", "Mixed", "44 files", "data/raw/docx/", "Easier to extract than PDFs — no OCR needed"],
        ],
        col_widths=[1.8, 1.0, 0.8, 1.9, 2.1]
    )

    doc.add_paragraph()
    heading2(doc, "3.2 HuggingFace Datasets")
    add_table(doc,
        ["Dataset", "Language", "Records", "Type", "Use in Training"],
        [
            ["alpaca_tigrinya_cleaned.jsonl", "Tigrigna", "52,002", "Instruction pairs", "SFT Phase only"],
            ["alpaca_tigrinya_taco.jsonl", "Tigrigna", "62,002", "Instruction pairs", "SFT Phase only"],
            ["english_tigrinya_pairs.jsonl", "EN + TI", "320,856", "Parallel sentences", "Pre-training + SFT"],
            ["sib200_tir.jsonl", "Tigrigna", "1,004", "Short texts", "Pre-training"],
            ["amharic_tigrinya_dict.jsonl", "AM + TI", "6,931", "Dictionary entries", "Pre-training + SFT"],
            ["amharic_corpus.jsonl", "Amharic", "707,649", "Raw text", "Pre-training only"],
            ["tigrinya_squad.jsonl", "Tigrigna", "46,737", "Q&A pairs", "SFT Phase only"],
        ],
        col_widths=[2.1, 0.9, 0.9, 1.3, 1.5]
    )

    doc.add_paragraph()
    para(doc, "⚠ Note: amharic_corpus.jsonl and tigrinya_squad.jsonl have a Unicode encoding bug "
         "(text stored as \\uXXXX escape codes instead of actual Ge'ez characters). "
         "This must be fixed before training (see Remaining Tasks).", bold_prefix="Important:")

    doc.add_paragraph()
    heading2(doc, "3.3 Web Articles and Wikipedia")
    add_table(doc,
        ["Source", "Language", "Records", "Location"],
        [
            ["BBC Tigrinya", "Tigrigna", "81 articles", "data/raw/websites/bbc_tigrinya/articles.jsonl"],
            ["VOA Tigrinya", "Tigrigna", "6 entries", "data/raw/websites/voa_tigrinya/articles.jsonl"],
            ["Wikipedia (Tigrinya dump)", "Tigrigna", "547 articles", "data/raw/wikipedia/"],
        ],
        col_widths=[1.5, 1.0, 1.0, 4.0]
    )

    doc.add_page_break()

    # ── SECTION 4: DATA CLEANING ────────────────────────────────────────
    heading1(doc, "4. Data Cleaning and Organization — Completed")

    heading2(doc, "4.1 Duplicate Book Removal")
    para(doc,
        "A full MD5 hash scan was performed across all 5,004 PDFs to identify files "
        "that are byte-for-byte identical, even if stored under different names or folders. "
        "MD5 hashing is the most reliable method — two files with the same MD5 hash are "
        "guaranteed to have identical content."
    )
    add_table(doc,
        ["Metric", "Result"],
        [
            ["Total PDFs scanned", "5,004"],
            ["Unique content items", "4,144"],
            ["Duplicate groups found", "669"],
            ["Duplicate files removed", "860"],
            ["Disk space recovered", "11.35 GB"],
            ["Scan time", "23.7 minutes"],
            ["Errors during scan", "0"],
        ],
        col_widths=[2.5, 4.0]
    )
    para(doc, "All 860 duplicate files were moved to data/raw/books/_duplicates_backup/ — "
         "they are NOT permanently deleted and can be reviewed or restored at any time.")

    doc.add_paragraph()
    heading2(doc, "4.2 PDF Validation Scan")
    para(doc,
        "Every PDF was opened and tested to identify files that cannot be converted — "
        "corrupted files, password-protected files, and incomplete downloads."
    )
    add_table(doc,
        ["Status", "Count", "Meaning", "Action"],
        [
            ["OK_TEXT", "1,069", "Has extractable digital text", "Can be extracted automatically by script"],
            ["OK_SCANNED", "3,053", "Image-only pages (scanned book)", "Needs Google Docs / OCR"],
            ["CORRUPTED", "5", "File is damaged", "Skip — cannot be opened"],
            ["PROTECTED", "4", "Password-locked PDF", "Skip — cannot be read"],
            ["EMPTY", "13", "Opens but has no content", "Skip — no text inside"],
            ["TOTAL USABLE", "4,122", "Ready for text extraction", ""],
        ],
        col_widths=[1.3, 0.8, 2.4, 2.1]
    )

    doc.add_paragraph()
    heading2(doc, "4.3 Folder Reorganization")
    para(doc,
        "All 16 original disorganized book folders were reorganized into a clean, "
        "language-based structure. This makes training data preparation straightforward — "
        "the language of each book is known from its folder."
    )
    add_table(doc,
        ["New Folder", "PDFs", "Contents"],
        [
            ["data/raw/books/01_Amharic/", "2,566", "9 categories: Bible_Scripture, Biography, Children, Family, Fiction, History, Islam, Reference, Teachers, Various"],
            ["data/raw/books/02_Tigrigna/", "316", "3 categories: GoodAmharicBooks, InternetArchive, Orthodox, Various"],
            ["data/raw/books/03_Telegram_Mixed/", "1,262", "Books from Telegram channel that could not be confidently classified — requires manual sorting during .txt conversion"],
            ["data/raw/books/_duplicates_backup/", "860", "Safe backup of all removed duplicates"],
        ],
        col_widths=[2.3, 0.7, 3.6]
    )

    doc.add_paragraph()
    heading2(doc, "4.4 Automatic Language Detection")
    para(doc,
        "The 2,206 books downloaded from Telegram were automatically analyzed to separate "
        "Amharic from Tigrigna. Two methods were used:"
    )
    bullet(doc, "Text-extractable PDFs (957 files): Text was extracted and analyzed by the 'langdetect' library, which identifies language from character patterns")
    bullet(doc, "Image-only PDFs (1,238 files): Filenames were analyzed for language-specific keywords (e.g., 'ትግርኛ' = Tigrigna, 'ኢትዮጵያ' = Amharic)")
    bullet(doc, "Confidence threshold: 80% — only high-confidence classifications were acted upon")

    add_table(doc,
        ["Result", "Count", "Destination"],
        [
            ["Identified as Amharic (≥80% confidence)", "723", "Moved to 01_Amharic/Various/"],
            ["Identified as Tigrigna (≥80% confidence)", "221", "Moved to 02_Tigrigna/Various/"],
            ["Low confidence / uncertain", "1,251", "Stayed in 03_Telegram_Mixed/ for manual review"],
            ["Broken files skipped", "11", "Already identified in validation scan"],
        ],
        col_widths=[2.8, 0.8, 3.0]
    )

    doc.add_paragraph()
    heading2(doc, "4.5 Project Folder Cleanup")
    add_table(doc,
        ["What Was Cleaned", "Space Freed", "Reason"],
        [
            ["Deleted .venv-1/ (duplicate virtual environment)", "1.5 GB", "Only .venv/ is the active environment"],
            ["Deleted venv/ (another duplicate virtual environment)", "1.9 GB", "Unused duplicate"],
            ["Deleted hf_cache/ (HuggingFace download cache)", "2.8 GB", "Cache only — actual data is already saved"],
            ["Moved root-level PDFs to Papers/", "0", "Better organization"],
            ["Moved root-level scripts to scripts/", "0", "All scripts should be in scripts/"],
            ["Removed empty folders (History/, pdfs/, synthetic/, etc.)", "0", "Empty folders with no purpose"],
        ],
        col_widths=[2.8, 1.0, 2.8]
    )

    doc.add_page_break()

    # ── SECTION 5: CURRENT DATASET SUMMARY ──────────────────────────────
    heading1(doc, "5. Current Dataset Summary")

    heading2(doc, "5.1 Estimated Training Data Volume")
    add_table(doc,
        ["Data Source", "Language", "Estimated Tokens", "Training Phase"],
        [
            ["Books PDF (01_Amharic)", "Amharic", "~700M", "Pre-training"],
            ["Books PDF (02_Tigrigna)", "Tigrigna", "~100M", "Pre-training"],
            ["Books PDF (03_Telegram_Mixed)", "AM + TI", "~400M", "Pre-training"],
            ["amharic_corpus.jsonl", "Amharic", "~120M", "Pre-training"],
            ["english_tigrinya_pairs.jsonl", "Tigrigna + EN", "~50M", "Pre-training + SFT"],
            ["Wikipedia (547 articles)", "Tigrigna", "~2M", "Pre-training"],
            ["BBC + VOA articles", "Tigrigna", "~500K", "Pre-training"],
            ["Alpaca Tigrigna (114,004)", "Tigrigna", "~30M", "SFT only"],
            ["tigrinya_squad.jsonl", "Tigrigna", "~15M", "SFT only"],
            ["Word documents (44 files)", "AM + TI", "~5M", "Pre-training"],
            ["TOTAL ESTIMATED", "Amharic + Tigrigna", "~1.4B tokens", "Both phases"],
        ],
        col_widths=[2.4, 1.0, 1.3, 1.9]
    )

    doc.add_paragraph()
    para(doc,
        "Note: Token counts are estimates. The actual count will be measured precisely "
        "during Script 18 (dataset building). One Amharic/Tigrigna word typically "
        "produces 1.5–3 tokens due to the syllabic nature of the Ge'ez script."
    )

    doc.add_paragraph()
    heading2(doc, "5.2 Data Folder Structure")
    para(doc, "The complete organized structure as of " + datetime.date.today().strftime("%B %d, %Y") + ":")

    structure_lines = [
        ("F:\\Amharic - Tigrigna Project\\", False),
        ("├── .venv/                     Active Python virtual environment", True),
        ("├── data/", False),
        ("│   ├── raw/", False),
        ("│   │   ├── books/", False),
        ("│   │   │   ├── 01_Amharic/    2,566 PDFs (9 categories)", True),
        ("│   │   │   ├── 02_Tigrigna/     316 PDFs (3 categories)", True),
        ("│   │   │   ├── 03_Telegram_Mixed/ 1,262 PDFs", True),
        ("│   │   │   └── _duplicates_backup/ 860 PDFs (safe backup)", True),
        ("│   │   ├── docx/              44 Word documents (.docx/.doc)", True),
        ("│   │   ├── hf_datasets/       5 HuggingFace dataset files (417 MB)", True),
        ("│   │   ├── huggingface/       Amharic corpus + Tigrigna SQuAD (873 MB)", True),
        ("│   │   ├── websites/          BBC Tigrigna (81) + VOA Tigrigna (6)", True),
        ("│   │   └── wikipedia/         547 Tigrigna articles", True),
        ("│   ├── cleaned/               Pre-cleaned conversation datasets", False),
        ("│   ├── extracted/             ← PUT YOUR .TXT FILES HERE", False),
        ("│   │   ├── books/01_Amharic/  Extracted text from Amharic PDFs", True),
        ("│   │   ├── books/02_Tigrigna/ Extracted text from Tigrigna PDFs", True),
        ("│   │   ├── books/03_Telegram_Mixed/ Extracted text from Mixed PDFs", True),
        ("│   │   └── docx/             Extracted text from Word documents", True),
        ("│   └── final/                ← Final training .jsonl files go here", False),
        ("├── models/", False),
        ("│   ├── checkpoints/          ← Training checkpoints saved here", True),
        ("│   ├── gguf/                 ← Final GGUF model saved here", True),
        ("│   └── merged/               ← Merged model (before quantization)", True),
        ("├── scripts/                  50 Python pipeline scripts", False),
        ("├── notebooks/                5 Jupyter notebooks", False),
        ("├── Papers/                   7 research papers and guides", False),
        ("├── evaluation/               ← Thesis evaluation results go here", False),
        ("├── ui/                       ← Chat interface goes here", False),
        ("├── logs/                     Script execution logs", False),
        ("├── tessdata/                 Tesseract OCR language data", False),
        ("├── requirements.txt          Python dependencies", False),
        ("└── telegram_session.session  Telegram login (keep safe)", False),
    ]
    for line, is_content in structure_lines:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(line)
        r.font.name = "Courier New"
        r.font.size = Pt(8.5)
        if is_content:
            r.font.color.rgb = RGBColor(0x1F, 0x49, 0x7D)

    doc.add_page_break()

    # ── SECTION 6: REMAINING TASKS ───────────────────────────────────────
    heading1(doc, "6. Remaining Tasks")

    heading2(doc, "6.1 Immediate Next Steps (Before Training)")

    heading3(doc, "Task 1 — Fix Unicode Encoding Bug")
    para(doc,
        "Two HuggingFace files store Ge'ez text as escaped Unicode sequences "
        "(\\u1240\\u1270 instead of actual ቀቶ characters). These files cannot be used for "
        "training until fixed. The fix requires rewriting the files with ensure_ascii=False."
    )
    bullet(doc, "File 1: data/raw/huggingface/amharic_corpus.jsonl  (707,649 records)")
    bullet(doc, "File 2: data/raw/huggingface/tigrinya_squad.jsonl  (46,737 records)")
    bullet(doc, "Script to write: fix_unicode_escapes.py")
    bullet(doc, "Estimated time: 5 minutes to run")

    doc.add_paragraph()
    heading3(doc, "Task 2 — Extract Text from PDFs (Script 17)")
    para(doc,
        "The 4,122 valid PDFs must be converted to plain text (.txt) before training. "
        "You have chosen to use Google Docs for this conversion."
    )
    bullet(doc, "Process: Upload PDF to Google Drive → Google auto-converts to Google Doc → Download as .txt")
    bullet(doc, "1,069 PDFs have digital text (easiest to convert — Google Docs works perfectly)")
    bullet(doc, "3,053 PDFs are scanned images (Google Docs will run OCR automatically)")
    bullet(doc, "Save extracted .txt files to: data/extracted/books/ (matching subfolder)")
    bullet(doc, "22 broken PDFs listed in logs/pdf_validation_summary.txt — skip these")
    bullet(doc, "Alternative: An automated PyMuPDF script (Script 17) can handle the 1,069 text PDFs automatically")

    doc.add_paragraph()
    heading3(doc, "Task 3 — Extract Text from Word Documents (Script 17b)")
    para(doc,
        "44 Word documents (.docx/.doc) were found in the Telegram download. "
        "These are easier to process than PDFs — no OCR needed."
    )
    bullet(doc, "Location: data/raw/docx/")
    bullet(doc, "Script 17b will extract text using python-docx library automatically")
    bullet(doc, "Save extracted .txt files to: data/extracted/docx/")
    bullet(doc, "Estimated time: Under 5 minutes to extract all 44 files")

    doc.add_paragraph()
    heading2(doc, "6.2 Training Pipeline (Scripts 18–21)")

    heading3(doc, "Script 18 — Build Pre-Training Dataset")
    para(doc,
        "Combines all extracted .txt files and raw datasets into a single unified "
        "file for Phase 1 training."
    )
    bullet(doc, "Inputs: data/extracted/ (your .txt files) + data/raw/huggingface/ + data/raw/wikipedia/ + data/raw/websites/")
    bullet(doc, "Output: data/final/pretrain.jsonl  (one text block per line)")
    bullet(doc, "Also creates: data/final/sft.jsonl  (instruction pairs for Phase 2)")
    bullet(doc, "Holds out 5,000 sentences as evaluation test set BEFORE building training data (required for thesis)")

    doc.add_paragraph()
    heading3(doc, "Script 19 — Continued Pre-Training (Phase 1)")
    para(doc,
        "Fine-tunes Qwen 3 4B Instruct on your raw Amharic/Tigrigna text. "
        "This teaches the model the two languages."
    )
    bullet(doc, "Base model: Qwen/Qwen3-4B-Instruct-2507 (downloaded from HuggingFace)")
    bullet(doc, "Method: Unsloth + QLoRA (fits in 24GB VRAM, 3× faster training)")
    bullet(doc, "Estimated training time: 2–4 days on RTX 4090")
    bullet(doc, "Output: models/checkpoints/pretrain/")

    doc.add_paragraph()
    heading3(doc, "`correct_ocr` — Supervised Fine-Tuning (Phase 2 — SFT)")
    para(doc,
        "Fine-tunes the pre-trained model on instruction–response pairs. "
        "This teaches the model to hold conversations and answer questions."
    )
    bullet(doc, "Input: data/final/sft.jsonl (Alpaca Tigrigna + SQuAD Q&A + translation pairs)")
    bullet(doc, "Estimated training time: 4–8 hours on RTX 4090")
    bullet(doc, "Output: models/checkpoints/sft/")

    doc.add_paragraph()
    heading3(doc, "`pipeline_extract_correct` — Export to GGUF (CPU Deployment)")
    para(doc,
        "Converts the trained model to GGUF format with Q4_K_M quantization "
        "so it can run on a CPU with only 4GB RAM."
    )
    bullet(doc, "Method: llama.cpp quantization — reduces model from ~8GB to ~2.5GB")
    bullet(doc, "Output: models/gguf/amharic_tigrinya_llm_q4km.gguf")
    bullet(doc, "Test: Run on an Intel i3/i5 machine and measure tokens/second")

    doc.add_paragraph()
    heading2(doc, "6.3 Evaluation (Required for Thesis)")
    para(doc,
        "The thesis requires formal evaluation comparing your fine-tuned model "
        "against a baseline. The following evaluations must be conducted:"
    )

    add_table(doc,
        ["Evaluation Type", "What It Measures", "How To Do It", "Thesis Chapter"],
        [
            ["Perplexity", "Language modeling quality — lower is better", "Run model on the held-out 5,000-sentence test set (Script 18 will create this)", "Chapter 5"],
            ["Baseline Comparison", "Improvement over raw Qwen 3 4B", "Run same questions through unmodified Qwen 3 4B and compare answers", "Chapter 5"],
            ["Human Evaluation", "Real-world fluency and helpfulness", "3–5 native Amharic and Tigrigna speakers rate responses on a 1–5 scale", "Chapter 5"],
            ["CPU Speed Benchmark", "Deployment performance", "Measure tokens/second on Intel i3/i5 machine with GGUF model", "Chapter 6"],
        ],
        col_widths=[1.5, 1.8, 2.5, 1.0]
    )

    doc.add_paragraph()
    heading2(doc, "6.4 Chat Interface (UI)")
    para(doc,
        "A simple offline chat interface must be built so users can interact with "
        "the model on a CPU machine. This will use llama.cpp as the backend."
    )
    bullet(doc, "Backend: llama.cpp — loads the GGUF file and handles inference")
    bullet(doc, "Interface: A simple web page (HTML + Python Flask) or a command-line interface")
    bullet(doc, "Requirement: Must work without internet, without GPU, with 4GB RAM")
    bullet(doc, "Location: Project folder ui/")

    doc.add_page_break()

    # ── SECTION 7: TIMELINE ──────────────────────────────────────────────
    heading1(doc, "7. Estimated Timeline to Completion")

    add_table(doc,
        ["Phase", "Task", "Estimated Time", "Status"],
        [
            ["Data Prep", "Fix Unicode bug in 2 HuggingFace files", "1 hour", "⬜ Pending"],
            ["Data Prep", "Extract text from 4,122 PDFs (Google Docs)", "1–2 weeks", "⬜ Pending"],
            ["Data Prep", "Extract text from 44 Word documents (Script 17b)", "5 minutes", "⬜ Pending"],
            ["Data Prep", "Build pre-training + SFT datasets (Script 18)", "30 minutes", "⬜ Pending"],
            ["Training", "Phase 1: Continued pre-training (Script 19)", "2–4 days", "⬜ Pending"],
            ["Training", "Phase 2: SFT instruction fine-tuning (`correct_ocr`)", "4–8 hours", "⬜ Pending"],
            ["Deployment", "Export to GGUF Q4_K_M (`pipeline_extract_correct`)", "30 minutes", "⬜ Pending"],
            ["Evaluation", "Perplexity + baseline comparison", "1 day", "⬜ Pending"],
            ["Evaluation", "Human evaluation (5 native speakers)", "3–5 days", "⬜ Pending"],
            ["Evaluation", "CPU speed benchmark on i3/i5", "2 hours", "⬜ Pending"],
            ["UI", "Build offline chat interface", "2–3 days", "⬜ Pending"],
            ["Thesis", "Write up results and finalize document", "2–4 weeks", "⬜ Pending"],
            ["", "TOTAL ESTIMATED", "5–8 weeks", ""],
        ],
        col_widths=[1.2, 2.8, 1.3, 1.3]
    )

    doc.add_page_break()

    # ── SECTION 8: PUBLICATIONS ──────────────────────────────────────────
    heading1(doc, "8. Target Publications")

    add_table(doc,
        ["Venue", "Type", "Why Suitable", "Deadline Period"],
        [
            ["AfricaNLP Workshop (at ACL/EMNLP)", "Workshop paper", "Specifically for African language NLP — perfect fit for Amharic + Tigrigna work", "Jan–Feb annually"],
            ["LREC-COLING", "Conference paper", "Accepts language resource and dataset papers — your corpus is a strong contribution", "Oct–Nov annually"],
            ["EMNLP / ACL Findings", "Conference paper", "High-impact venue for NLP — competitive but your dataset + deployment angle is novel", "Jan–Feb annually"],
            ["HuggingFace Dataset Hub", "Public dataset release", "Publish your Amharic+Tigrigna corpus publicly — increases research impact and citations", "Anytime"],
        ],
        col_widths=[1.9, 1.2, 2.8, 1.0]
    )

    doc.add_paragraph()
    heading2(doc, "Suggested Paper Title")
    p = doc.add_paragraph()
    r = p.add_run('"EthioChat: An Offline Bilingual Amharic–Tigrigna Conversational LLM for Low-Resource CPU Deployment"')
    r.bold = True
    r.italic = True
    r.font.size = Pt(12)
    r.font.color.rgb = RGBColor(0x1F, 0x49, 0x7D)

    # ── FOOTER ──────────────────────────────────────────────────────────
    doc.add_page_break()
    heading1(doc, "9. Summary Checklist")

    heading2(doc, "✅ Completed")
    for item in [
        "Telegram book download (2,844 PDFs from Betemetsahfti channel)",
        "Good-Amharic-Books.com download (1,316 PDFs)",
        "HuggingFace datasets downloaded (7 datasets, 1.3 GB)",
        "Wikipedia Tigrigna dump (547 articles)",
        "BBC and VOA Tigrigna articles scraped",
        "Full MD5 duplicate scan across all 5,004 PDFs",
        "860 duplicate PDFs removed (11.35 GB freed)",
        "All 4,144 PDFs validated (OK/corrupted/protected/empty)",
        "Books reorganized into 01_Amharic / 02_Tigrigna / 03_Telegram_Mixed",
        "Language detection: 944 Telegram books sorted into Amharic/Tigrigna",
        "data/extracted/ folder structure created (ready for your .txt files)",
        "Project root cleaned (removed 3.4 GB of duplicate virtual environments)",
        "Model selected: Qwen 3 4B Instruct (2507) — Apache 2.0, 119 languages",
        "Training strategy defined: Two-phase (continued pre-training → SFT)",
    ]:
        bullet(doc, item)

    doc.add_paragraph()
    heading2(doc, "⬜ Remaining")
    for item in [
        "Fix Unicode bug in amharic_corpus.jsonl and tigrinya_squad.jsonl",
        "Convert 4,122 PDFs to .txt files (Google Docs — ongoing)",
        "Extract text from 44 Word documents (Script 17b — 5 min)",
        "Build unified training dataset (Script 18)",
        "Run Phase 1: Continued pre-training on Qwen 3 4B (Script 19 — 2–4 days)",
        "Run Phase 2: SFT instruction fine-tuning (`correct_ocr` — 4–8 hours)",
        "Export to GGUF Q4_K_M for CPU deployment (`pipeline_extract_correct` — 30 min)",
        "Evaluation: perplexity, human eval, CPU speed benchmark",
        "Build offline chat UI (llama.cpp backend)",
        "Write thesis chapters 3–7 using the results",
    ]:
        bullet(doc, item)

    # Save
    doc.save(OUTPUT_FILE)
    print(f"Report saved: {OUTPUT_FILE}")


if __name__ == "__main__":
    build_document()
