"""Checkpoint Files API uploads separately from the local chunk manifest."""

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

from openai import OpenAI


@dataclass(frozen=True)
class Document:
    filename: str
    article_id: str
    section: str
    content: bytes
    chunk_index: int = 0

    # The SHA-256 of the content is used to detect changes and avoid re-uploading.
    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.content).hexdigest()

    # The remote filename is used to recover uploads even if the local state is lost.
    @property
    def remote_name(self) -> str:
        # Recover a successful upload even if the response never reached us.
        return f"vv-{Path(self.filename).stem}-{self.content_hash}.md"

    # The attributes are used to index the document in the vector stores.
    def attributes(self) -> dict:
        return {
            "article_id": self.article_id,
            "section": self.section,
            "chunk_index": self.chunk_index,
            "content_hash": self.content_hash,
        }


class UploadState:
    """One writer per benchmark run. OpenAI remains authoritative for indexing."""

    def __init__(self, path: Path):
        self.path = path
        self.files = {}
        self.stores = {}
        self.batches = {}
        self.pending_attributes = {}
        self.last_saved_text = None

        if path.exists():
            self.last_saved_text = path.read_text(encoding="utf-8")
            saved = json.loads(self.last_saved_text)
            self.files = saved["files"]
            self.stores = saved["stores"]
            self.batches = saved["batches"]
            # Older manifests did not record unfinished metadata updates.
            self.pending_attributes = saved.get("pending_attributes", {})

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "files": self.files,
            "stores": self.stores,
            "batches": self.batches,
            "pending_attributes": self.pending_attributes,
        }
        manifest_text = json.dumps(data, indent=2)
        if manifest_text == self.last_saved_text and self.path.exists():
            return

        # An interrupted write must leave the previous checkpoint readable.
        temporary_path = self.path.with_suffix(".tmp")
        temporary_path.write_text(manifest_text, encoding="utf-8")
        # Windows may briefly lock the checkpoint while another process reads it.
        # Retry only the local rename, never the upload.
        for delay in (0.1, 0.2, 0.4, 0.8, 1.6):
            try:
                temporary_path.replace(self.path)
                break
            except PermissionError:
                time.sleep(delay)
        else:
            temporary_path.replace(self.path)
        self.last_saved_text = manifest_text

    def remember_file(self, document: Document, file_id: str) -> None:
        """Update memory only. The caller chooses when to save the checkpoint."""
        self.files[document.filename] = {
            "file_id": file_id,
            "content_hash": document.content_hash,
        }


def upload_files(client: OpenAI, documents: list[Document], state: UploadState) -> None:
    if not documents:
        return

    # Reconcile uploads which have not yet been attached to any store.
    remote_files = {}
    for file in client.files.list(purpose="assistants", limit=100):
        if file.filename.startswith("vv-"):
            remote_files.setdefault(file.filename, []).append(file.id)

    uploaded = 0
    for position, document in enumerate(documents, start=1):
        if position % 20 == 0:
            print(f"Checking file {position}/{len(documents)}")
        candidates = remote_files.get(document.remote_name, [])
        saved = state.files.get(document.filename, {})
        saved_id = saved.get("file_id")

        if saved_id in candidates and saved.get("content_hash") == document.content_hash:
            continue

        if candidates:
            # The name contains both the source identity and the full SHA-256.
            file_id = candidates[0]
        else:
            result = client.files.create(
                file=(document.remote_name, document.content, "text/markdown"),
                purpose="assistants",
            )
            file_id = result.id
            uploaded += 1

        state.remember_file(document, file_id)
        # Keep the checkpoint current even if the next upload fails.
        state.save()

    print(f"Files API: {uploaded} uploaded, {len(documents) - uploaded} reused")
