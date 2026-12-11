"""
============================================================
drive_service.py
Google Drive Service
Downloads NEW OCR text files from Google Drive
============================================================
"""

import hashlib

from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload

from auth import get_credentials
from config import OUTPUT_DIR, OCR_OUTPUT_FOLDER
from database import CorpusDatabase


class DriveService:

    def __init__(self):

        creds = get_credentials()

        self.service = build(
            "drive",
            "v3",
            credentials=creds
        )

        self.db = CorpusDatabase()

    def list_text_files(self):

        query = (
            f"'{OCR_OUTPUT_FOLDER}' in parents "
            "and mimeType='text/plain' "
            "and trashed=false"
        )

        result = self.service.files().list(

            q=query,

            fields="files(id,name,size,modifiedTime)"

        ).execute()

        return result.get("files", [])

    def download_new_files(self):

        files = self.list_text_files()

        downloaded = 0
        skipped = 0

        print(f"\nFound {len(files)} text files.\n")

        for file in files:

            file_id = file["id"]
            filename = file["name"]

            if self.db.exists(file_id):

                print(f"Skipping: {filename}")

                skipped += 1

                continue

            print(f"Downloading: {filename}")

            request = self.service.files().get_media(
                fileId=file_id
            )

            filepath = OUTPUT_DIR / filename

            with open(filepath, "wb") as f:

                downloader = MediaIoBaseDownload(f, request)

                done = False

                while not done:

                    status, done = downloader.next_chunk()

                    if status:

                        progress = int(status.progress() * 100)

                        print(
                            f"   {progress}%"
                        )

            sha = self.calculate_sha256(filepath)

            self.db.add_document(

                file_id=file_id,

                filename=filename,

                sha256=sha,

                status="downloaded"

            )

            downloaded += 1

        print("\n==============================")
        print(f"Downloaded : {downloaded}")
        print(f"Skipped    : {skipped}")
        print("==============================\n")

    @staticmethod
    def calculate_sha256(filepath):

        sha = hashlib.sha256()

        with open(filepath, "rb") as f:

            while True:

                block = f.read(8192)

                if not block:
                    break

                sha.update(block)

        return sha.hexdigest()

    def close(self):

        self.db.close()