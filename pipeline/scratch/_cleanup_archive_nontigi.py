"""
Delete non-Tigrinya items from Tigrinya_InternetArchive.
Keeps only folders that contain actual Tigrinya-language text.
"""
import shutil
from pathlib import Path

BASE = Path("data/raw/books/Tigrinya_InternetArchive")

# Items to delete: Wikipedia articles about Tigrinya in other languages,
# European grammar/dictionary books, English linguistics, encrypted-only items.
DELETE_NAMES = {
    # Wikipedia dumps in other languages (about Tigrinya, not in it)
    "afwiki-Tigrinya-20200726.pdf",
    "anwiki-Idioma_tigrinya-20200726.pdf",
    "cawiki-Tigrinya-20200726.pdf",
    "enwiki-Tigrinya_language-20200726.pdf",
    "frrwiki-Tigrinya-20200726.pdf",
    "frwiki-Tigrigna-20200726.pdf",
    "hifwiki-Tigrigna_bhasa-20200726.pdf",
    "huwiki-Tigrinya_nyelv-20200726.pdf",
    "idwiki-Bahasa_Tigrinya-20200726.pdf",
    "lawiki-Lingua_Tigrinya-20200726.pdf",
    "pmswiki-Lenga_Tigrigna-20200726.pdf",
    "rowiki-Limba_tigrinya-20200726.pdf",
    "scowiki-Tigrinya_leid-20200726.pdf",
    "tlwiki-Wikang_Tigrinya-20200726.pdf",
    "trwiki-Tigrinya_dili-20200726.pdf",
    # European grammar books (Italian, French, German)
    "GrammaticaElementareDellaLinguaTigrigna",
    "grammaticaeleme00vitogoog",
    "ManuelDeLangueTigrai",
    "manuel-de-la-langue-tigrai",
    "VocabolarioItaliano-tigrai",
    "wolf-leslau-documents-tigrigna-ethiopien-septentrional-tigrinya-grammar",
    "dictionnairedel00schrgoog",
    # English linguistics / research papers
    "leslau-fifty-years-of-research-1988",
    "10.11591eei.v12i1.4209",
    "42-tigrinya-dialect-identificatio",
    # Encrypted items (DRM-locked, can't extract text)
    "amarignatigrigna0000ally",
    "bwb_T3-BZD-304",
    "identityjiltedor0000alem",
    "maiweinihighland0000tron",
    "whoneedsstorycon0000unse",
    # Rosetta Project grammar excerpts (European-language descriptions)
    "rosettaproject_tir_contents-1",
    "rosettaproject_tir_detail-1",
    "rosettaproject_tir_detail-3",
    "rosettaproject_tir_detail-4",
    "rosettaproject_tir_detail-5",
    "rosettaproject_tir_morsyn-2",
    "rosettaproject_tir_num-1",
    "rosettaproject_tir_number-1",
    "rosettaproject_tir_ortho-1",
    "rosettaproject_tir_ortho-2",
    "rosettaproject_tir_ortho-3",
    "rosettaproject_tir_phon-2",
    "rosettaproject_tir_phon-3",
    "rosettaproject_tir_phon-4",
    "rosettaproject_tir_references-1",
    "rosettaproject_tir_vertxt-1",
    "rosettaproject_tir_vertxt-2",
    "rosettaproject_tir_vertxt-3",
}

# KEEP (actual Tigrinya content):
# 20260513_20260513_1638          — Tigrinya biography
# 3_20230521_202305               — Quran parts in Tigrinya
# IslamInTigrinyaBook1            — Islamic books in Tigrinya
# TranslationOfTheMeaning...      — Quran in Tigrinya
# animal-farm-tigrigna-final      — Animal Farm (Tigrinya)
# grenfell-tower-...-tigrinya     — UK fire report translated to Tigrinya
# multi-level-annotated-tigrinya  — NLP-annotated Tigrinya corpus
# the-four-gospels-of-our-lord    — Bible in Tigrinya
# tigrinya-raw-veganism           — Tigrinya health book
# tiwiki-Main_Page-20200721.pdf   — Tigrinya Wikipedia dump
# toblahta-tigrinya-book-by-...   — Tigrinya novel
# rosettaproject_tir_gen-1        — Genesis in Tigrinya
# rosettaproject_tir_undec-1      — Universal Declaration in Tigrinya

deleted = 0
kept = 0

for item in sorted(BASE.iterdir()):
    if item.name in DELETE_NAMES:
        if item.is_dir():
            shutil.rmtree(item)
        else:
            item.unlink()
        print(f"  DELETED  {item.name}")
        deleted += 1
    else:
        print(f"  KEPT     {item.name}")
        kept += 1

print(f"\nDeleted: {deleted}   Kept: {kept}")
