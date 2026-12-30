"""Attach Files API IDs to the benchmark stores and verify the indexed versions."""

import time
from dataclasses import dataclass

from openai import OpenAI

from src.indexing.upload_state import Document, UploadState


STORE_METADATA = {"project": "velvet-viper", "purpose": "chunking-benchmark"}
BATCH_SIZE = 500


@dataclass(frozen=True)
class Strategy:
    name: str
    size: int
    overlap: int

    def settings(self) -> dict:
        if self.name == "vv-default":
            return {"type": "auto"}

        return {
            "type": "static",
            "static": {
                "max_chunk_size_tokens": self.size,
                "chunk_overlap_tokens": self.overlap,
            },
        }


DEFAULT = Strategy("vv-default", 800, 400)
STATIC = Strategy("vv-static", 900, 100)
HYBRID = Strategy("vv-hybrid", 4096, 0)


def prepare_stores(client: OpenAI, state: UploadState) -> None:
    names = [DEFAULT.name, STATIC.name, HYBRID.name]
    store_ids = {}
    for store in client.vector_stores.list(limit=100):
        if store.name not in names or store.status == "expired":
            continue
        if store.name in store_ids or store.metadata != STORE_METADATA:
            raise RuntimeError(f"{store.name}: duplicate name or unrelated store")
        store_ids[store.name] = store.id

    for name in names:
        if name not in store_ids:
            store = client.vector_stores.create(name=name, metadata=STORE_METADATA)
            store_ids[name] = store.id
        state.stores[name] = store_ids[name]


def wait_for_batch(client: OpenAI, store_id: str, state: UploadState) -> None:
    pending = state.batches[store_id]
    batch_id = pending["batch_id"]
    expected = pending["expected"]
    batches = client.vector_stores.file_batches

    deadline = time.monotonic() + 600
    while True:
        batch = batches.retrieve(batch_id, vector_store_id=store_id)
        counts = batch.file_counts
        if batch.status != "in_progress" and counts.in_progress == 0:
            break
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Batch {batch_id} is still running. Rerun to resume.")
        time.sleep(2)

    if counts.failed:
        failed_files = batches.list_files(batch_id, vector_store_id=store_id, filter="failed")
        for file in failed_files:
            print(f"Failed file {file.id}: {file.last_error}")

    # A terminal batch is never polled again. The next run checks each attachment.
    del state.batches[store_id]
    state.save()

    if (
        batch.status != "completed"
        or counts.total != expected
        or counts.completed != expected
        or counts.failed
        or counts.cancelled
    ):
        raise RuntimeError(f"Batch {batch_id}: expected {expected} files, got {counts}")


def chunk_settings(file, strategy: Strategy) -> tuple[int, int]:
    actual = file.chunking_strategy
    if actual is None or actual.type != "static":
        raise RuntimeError(f"{strategy.name}: cannot verify chunk settings for {file.id}")

    return actual.static.max_chunk_size_tokens, actual.static.chunk_overlap_tokens


def check_strategy(file, strategy: Strategy) -> None:
    size, overlap = chunk_settings(file, strategy)
    if (size, overlap) != (strategy.size, strategy.overlap):
        raise RuntimeError(
            f"{strategy.name}: {file.id} uses {size}/{overlap}, "
            f"expected {strategy.size}/{strategy.overlap}"
        )


def list_attachments(client: OpenAI, store_id: str) -> dict:
    attachments = {}
    for file in client.vector_stores.files.list(store_id, limit=100):
        attachments[file.id] = file
    return attachments


def read_store(client: OpenAI, strategy: Strategy, state: UploadState) -> dict:
    store_id = state.stores[strategy.name]
    if store_id in state.batches:
        wait_for_batch(client, store_id, state)
    return list_attachments(client, store_id)


def recover_indexed_files(documents: list[Document], attachments: dict, state: UploadState) -> set[str]:
    """Rebuild missing checkpoints using the attributes on indexed files."""
    indexed = {}
    for file in attachments.values():
        if file.status == "completed" and file.attributes:
            attributes = file.attributes
            key = (attributes.get("article_id"), attributes.get("chunk_index"))
            indexed.setdefault(key, {})[attributes.get("content_hash")] = file

    recovered = set()
    for document in documents:
        key = (document.article_id, document.chunk_index)
        versions = indexed.get(key, {})
        file = versions.get(document.content_hash)
        if file and file.attributes == document.attributes():
            state.remember_file(document, file.id)
            recovered.add(document.filename)
    return recovered


def submit_batch(client: OpenAI, strategy: Strategy, state: UploadState, files: list[dict]) -> None:
    store_id = state.stores[strategy.name]
    batches = client.vector_stores.file_batches

    # Keep the original file IDs even if a later upload changes the same article.
    pending_attributes = state.pending_attributes.setdefault(store_id, {})
    for item in files:
        pending_attributes[item["file_id"]] = item["attributes"]
    state.save()

    if strategy == DEFAULT:
        batch = batches.create(store_id, files=files)
    else:
        # Per-file overrides can silently fall back to 800/400. These stores
        # use one setting for the entire batch, then add metadata separately.
        file_ids = [item["file_id"] for item in files]
        batch = batches.create(store_id, file_ids=file_ids, chunking_strategy=strategy.settings())

    state.batches[store_id] = {"batch_id": batch.id, "expected": len(files)}
    state.save()
    wait_for_batch(client, store_id, state)


def restore_attributes(client: OpenAI, store_id: str, strategy: Strategy, current: dict, expected: dict) -> None:
    # Also handles an interruption between indexing and writing attributes.
    missing = []
    for file_id in expected:
        file = current.get(file_id)
        if file and file.status == "completed" and not file.attributes:
            check_strategy(file, strategy)
            missing.append(file_id)

    for position, file_id in enumerate(missing, start=1):
        if position == 1 or position % 20 == 0:
            print(f"{strategy.name}: setting attributes {position}/{len(missing)}")
        current[file_id] = client.vector_stores.files.update(
            file_id, vector_store_id=store_id, attributes=expected[file_id]
        )


def index_documents(
    client: OpenAI,
    strategy: Strategy,
    documents: list[Document],
    state: UploadState,
    current: dict,
) -> None:
    store_id = state.stores[strategy.name]

    expected = {}
    pending = []
    to_detach = []

    for document in documents:
        file_id = state.files[document.filename]["file_id"]
        attributes = document.attributes()
        expected[file_id] = attributes
        existing = current.get(file_id)

        if existing and existing.status == "completed":
            if existing.attributes and existing.attributes != attributes:
                raise RuntimeError(f"{file_id}: unexpected attributes in {strategy.name}")
            if chunk_settings(existing, strategy) == (strategy.size, strategy.overlap):
                continue

            # Check the individual record before detaching a completed file.
            existing = client.vector_stores.files.retrieve(file_id, vector_store_id=store_id)
            current[file_id] = existing
            if existing.status != "completed" or (existing.attributes and existing.attributes != attributes):
                raise RuntimeError(f"{strategy.name}: {file_id} changed during verification")
            if chunk_settings(existing, strategy) == (strategy.size, strategy.overlap):
                continue
            if strategy == DEFAULT:
                check_strategy(existing, strategy)
            to_detach.append(file_id)
        elif existing:
            if existing.status not in ("failed", "cancelled"):
                raise RuntimeError(f"{file_id} is already indexing. Rerun later.")
            to_detach.append(file_id)

        pending.append({
            "file_id": file_id,
            "attributes": attributes,
            "chunking_strategy": strategy.settings(),
        })

    if to_detach:
        print(f"{strategy.name}: reindexing {len(to_detach)} existing files")
        for file_id in to_detach:
            client.vector_stores.files.delete(file_id, vector_store_id=store_id)

        # Deletion can take a moment to become visible to the store.
        for attempt in range(15):
            remaining = list_attachments(client, store_id)
            if not set(to_detach).intersection(remaining):
                break
            time.sleep(2)
        else:
            raise TimeoutError(f"{strategy.name}: detach still pending. Rerun later.")

    for start in range(0, len(pending), BATCH_SIZE):
        submit_batch(client, strategy, state, pending[start:start + BATCH_SIZE])

    if pending:
        current = list_attachments(client, store_id)

    restore_attributes(client, store_id, strategy, current, expected)
    verify_index(strategy, current, expected)
    pending_attributes = state.pending_attributes.get(store_id, {})
    detach_old_versions(client, store_id, current, expected, pending_attributes)
    if store_id in state.pending_attributes:
        del state.pending_attributes[store_id]
        state.save()
    print(f"{strategy.name}: {len(expected)} indexed files, {len(pending)} newly attached")


def verify_index(strategy: Strategy, current: dict, expected: dict) -> None:
    for file_id, attributes in expected.items():
        file = current.get(file_id)
        if not file or file.status != "completed" or file.attributes != attributes:
            raise RuntimeError(f"{strategy.name}: {file_id} not verified. Rerun to reconcile.")
        check_strategy(file, strategy)


def detach_old_versions(
    client: OpenAI,
    store_id: str,
    current: dict,
    expected: dict,
    pending_attributes: dict,
) -> None:
    """Detach outdated versions only after all replacements pass verification."""
    article_ids = {attributes["article_id"] for attributes in expected.values()}
    old_ids = []
    for file_id, file in current.items():
        if file_id in expected:
            continue
        attributes = file.attributes
        if not attributes:
            # Only trust a checkpoint for this exact store and file.
            attributes = pending_attributes.get(file_id, {})
        if attributes.get("article_id") not in article_ids or not attributes.get("content_hash"):
            raise RuntimeError(f"{store_id}: unexpected file {file_id}. Review before benchmarking.")
        old_ids.append(file_id)

    for file_id in old_ids:
        client.vector_stores.files.delete(file_id, vector_store_id=store_id)
