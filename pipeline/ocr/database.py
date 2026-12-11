"""
============================================================
database.py
Corpus Processing Database
============================================================
"""

import sqlite3
from pathlib import Path
from datetime import datetime

DB_DIR = Path("db")
DB_DIR.mkdir(exist_ok=True)

DB_PATH = DB_DIR / "corpus.db"


class CorpusDatabase:

    def __init__(self):

        self.conn = sqlite3.connect(DB_PATH)

        self.create_tables()

    def create_tables(self):

        cursor = self.conn.cursor()

        cursor.execute("""
        CREATE TABLE IF NOT EXISTS documents (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            file_id TEXT UNIQUE,

            filename TEXT,

            sha256 TEXT,

            downloaded_at TEXT,

            cleaned_at TEXT,

            status TEXT,

            language TEXT,

            word_count INTEGER,

            character_count INTEGER,

            quality_score REAL

        )
        """)

        self.conn.commit()

    def exists(self, file_id):

        cursor = self.conn.cursor()

        cursor.execute(

            "SELECT 1 FROM documents WHERE file_id=?",

            (file_id,)

        )

        return cursor.fetchone() is not None

    def add_document(self,
                     file_id,
                     filename,
                     sha256="",
                     status="downloaded"):

        cursor = self.conn.cursor()

        cursor.execute("""

        INSERT OR IGNORE INTO documents(

            file_id,
            filename,
            sha256,
            downloaded_at,
            status

        )

        VALUES(?,?,?,?,?)

        """,

        (

            file_id,
            filename,
            sha256,
            datetime.now().isoformat(),
            status

        )

        )

        self.conn.commit()

    def mark_cleaned(self,
                     file_id,
                     words,
                     characters,
                     language="unknown",
                     quality=0):

        cursor = self.conn.cursor()

        cursor.execute("""

        UPDATE documents

        SET

            cleaned_at=?,
            status=?,
            word_count=?,
            character_count=?,
            language=?,
            quality_score=?

        WHERE file_id=?

        """,

        (

            datetime.now().isoformat(),
            "cleaned",
            words,
            characters,
            language,
            quality,
            file_id

        )

        )

        self.conn.commit()

    def close(self):

        self.conn.close()