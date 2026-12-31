"""Preview five sync cases offline. Use --run for the isolated OpenAI test."""

import argparse
import os
import time
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import httpx
from dotenv import load_dotenv
from openai import OpenAI, OpenAIError

from main import collect_documents
from src.indexing.upload_state import Document
from src.indexing.vector_stores import STATIC
from src.retry import describe_error, retry
from src.sync.pipeline import sync_verified_store
from src.sync.store import read_attachments, verify_version


TEST_STORE = "vv-integration-test"
YOUTUBE_ID = "360051014713"
NEW_ID = "999999999999999"
REPORT = Path("deployment/integration-report.md")


@dataclass
class Scenario:
    name: str
    documents: list[Document]
    added: int
    updated: int
    skipped: int
    missing: int = 0
    upload: Document | None = None


def build_scenarios(originals: list[Document], run_id: str) -> list[Scenario]:
    by_id = {doc.article_id: doc for doc in originals}
    if len(by_id) != len(originals) or YOUTUBE_ID not in by_id or NEW_ID in by_id:
        raise ValueError("Expected unique IDs, the YouTube guide and an unused test ID.")

    # Run-specific content gives both test uploads unique hashes and filenames.
    marker = f"Integration test {run_id}"
    markdown = f"# Test guide\n\nArticle URL: https://example.invalid/{NEW_ID}\n\nSection: Google Apps\n\n{marker}\n"
    new = Document(f"{NEW_ID}.md", NEW_ID, "Google Apps", markdown.encode())
    youtube = by_id[YOUTUBE_ID]
    revised = replace(youtube, content=youtube.content + f"\n{marker}\n".encode())
    changed = [revised if doc.article_id == YOUTUBE_ID else doc for doc in originals]

    size = len(originals)
    return [
        Scenario("Initial sync", originals, size, 0, 0),
        Scenario("Unchanged rerun", originals, 0, 0, size),
        Scenario("Add article", originals + [new], 1, 0, size, upload=new),
        Scenario("Edit YouTube", changed + [new], 0, 1, size, upload=revised),
        Scenario("Missing article", changed, 0, 0, size, missing=1),
    ]


def file_inventory(client: OpenAI) -> dict[str, str]:
    return retry(lambda: {file.id: file.filename for file in client.files.list(limit=100)})


def store_inventory(client: OpenAI) -> dict[str, set[str]]:
    stores = retry(lambda: list(client.vector_stores.list(limit=100)))
    return {store.id: set(read_attachments(client, store.id)) for store in stores}


def verify_store_owner(client: OpenAI, store_id: str, run_id: str) -> None:
    store = retry(lambda: client.vector_stores.retrieve(store_id))
    if store.id != store_id or store.name != TEST_STORE or store.metadata != {"run_id": run_id}:
        raise RuntimeError("Temporary store ownership could not be verified.")


def cleanup(client, store_id, run_id, original_files, created_files):
    verify_store_owner(client, store_id, run_id)
    if not client.vector_stores.delete(store_id).deleted:
        raise RuntimeError("Temporary store deletion failed. All files retained.")
    print("Deleted the temporary vector store.")

    if not created_files:
        return
    # A new ID alone is insufficient. It must come from this run's upload
    # response and no other store may still reference it.
    stores = store_inventory(client)
    errors = []
    for file_id, filename in created_files.items():
        if file_id in original_files or any(file_id in ids for ids in stores.values()):
            errors.append(f"Protected file retained: {file_id}")
            continue
        try:
            file = retry(lambda: client.files.retrieve(file_id))
            if file.id != file_id or file.filename != filename:
                errors.append(f"Unexpected file retained: {file_id}")
                continue
            if not client.files.delete(file_id).deleted:
                errors.append(f"Deletion not confirmed: {file_id}")
        except OpenAIError as error:
            errors.append(f"Cleanup failed for {file_id} ({describe_error(error)})")
    if errors:
        raise RuntimeError(" ".join(errors))
    print(f"Deleted {len(created_files)} test uploads.")


def verify_snapshot(client, store_id, expected):
    # The list endpoint can still return a detached file briefly. Retry reads
    # only. Never repeat a sync or relax the final set of expected IDs.
    expected_ids = {file_id for file_id, document in expected.values()}
    for delay in (0, 2, 4, 8, 16, 30):
        if delay:
            time.sleep(delay)
        actual = read_attachments(client, store_id)
        if set(actual) == expected_ids:
            for file_id, document in expected.values():
                verify_version(actual[file_id], document)
            return len(actual)
        extra = set(actual) - expected_ids
        missing = expected_ids - set(actual)
        print(f"Checking store visibility: extra={len(extra)} missing={len(missing)}")
    raise RuntimeError(f"Store did not settle. Extra IDs: {extra}, missing IDs: {missing}")


def run_scenario(client, store_id, scenario, created_files, expected):
    # Forward real SDK calls, but reject any upload outside cases 3 and 4.
    create_file = client.files.create

    def record_upload(*, file, purpose):
        allowed = scenario.upload
        if allowed is None or file[0] != allowed.remote_name or file[1] != allowed.content:
            raise RuntimeError("Unexpected upload blocked.")
        result = create_file(
            file=file, purpose=purpose, expires_after={"anchor": "created_at", "seconds": 86400}
        )
        # Record the ID immediately, even if attachment or polling fails later.
        created_files[result.id] = allowed.remote_name
        return result

    with patch.object(client.files, "create", side_effect=record_upload):
        counts = sync_verified_store(client, store_id, scenario.documents, dry_run=False)

    if counts != dict(added=scenario.added, updated=scenario.updated, skipped=scenario.skipped,
                      failed=0, missing=scenario.missing):
        raise RuntimeError(f"Unexpected counts for {scenario.name}: {counts}")

    if scenario.upload:
        matches = [key for key, name in created_files.items() if name == scenario.upload.remote_name]
        if len(matches) != 1:
            raise RuntimeError("Expected exactly one new upload.")
        expected[scenario.upload.article_id] = (matches[0], scenario.upload)

    # Keep the missing article in expected. Every other ID must stay stable.
    size = verify_snapshot(client, store_id, expected)
    print(f"Verified {scenario.name}: {size} files", flush=True)
    return counts, size


def run_integration(client: OpenAI, production_id: str, documents: list[Document]):
    run_id = uuid4().hex
    scenarios = build_scenarios(documents, run_id)
    original_files = file_inventory(client)
    original_stores = store_inventory(client)
    production = client.vector_stores.retrieve(production_id)
    if production.name != STATIC.name or production.status != "completed":
        raise RuntimeError("Expected an active vv-static store.")
    expected = {}
    for file_id in original_stores[production_id]:
        expected[original_files[file_id]] = file_id
    if set(expected) != {doc.remote_name for doc in documents} or len(original_stores[production_id]) != len(documents):
        raise RuntimeError("Crawl differs from vv-static. No test resources created.")
    expected_versions = {doc.article_id: (expected[doc.remote_name], doc) for doc in documents}

    created_files = {}
    rows = []
    store_id = None
    try:
        store = client.vector_stores.create(
            name=TEST_STORE, metadata={"run_id": run_id},
            expires_after={"anchor": "last_active_at", "days": 1},
        )
        if store.id in original_stores or store.id == production_id:
            raise RuntimeError("Refusing to use an existing store.")
        store_id = store.id
        verify_store_owner(client, store_id, run_id)
        if read_attachments(client, store_id):
            raise RuntimeError("Expected a new empty store.")
        for scenario in scenarios:
            counts, size = run_scenario(client, store_id, scenario, created_files, expected_versions)
            rows.append((scenario.name, counts, size))
    finally:
        if store_id is not None:
            cleanup(client, store_id, run_id, original_files, created_files)

    for delay in (0, 2, 4, 8):
        if delay:
            time.sleep(delay)
        if file_inventory(client) == original_files and store_inventory(client) == original_stores:
            return rows, len(original_files), len(original_stores)
    raise RuntimeError("The final file or store inventory differs from the initial snapshot.")


def write_report(rows, file_count, store_count):
    completed = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# Daily sync integration test", "",
        f"Passed on {completed}. The test reused {rows[0][2]} Zendesk articles in a temporary "
        "OpenAI vector store. Only the new article and the YouTube edit were synthetic.", "",
        "| Scenario | Added | Updated | Skipped | Failed | Missing | Files in store |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, counts, size in rows:
        lines.append(f"| {name} | {counts['added']} | {counts['updated']} | {counts['skipped']} "
                     f"| {counts['failed']} | {counts['missing']} | {size} |")
    lines.extend([
        "",
        "After each sync the script checked every attached file ID, completed status, "
        "article metadata, SHA-256 and 900/100 chunk settings. If IDs differ immediately "
        "after a write, the test repeats only the reads and requires an exact match. The unchanged run made "
        "no uploads. Removing the synthetic article from the crawl kept its indexed copy.", "",
        f"Cleanup removed the temporary store first, then the two test uploads. All {file_count} "
        f"pre-existing file IDs and filenames matched the original snapshot, as did the "
        f"attachments of all {store_count} existing stores.", "",
        "This was a local Python run against the live APIs. The three-article partial "
        "failure case uses a simulated API in [the sync tests](../tests/test_sync.py). "
        "See the separate [manual Render run](last-run.log).", "",
        "Run `python integration_test.py` for an offline preview. Use "
        "`python integration_test.py --run` with a synchronized vv-static store to repeat "
        "the live test. This can incur API costs and replaces this report on success.", "",
    ])
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Use live Zendesk and OpenAI APIs")
    if not parser.parse_args().run:
        print("Offline preview: initial sync, rerun, add, edit YouTube, then omit the new article.")
        print("Use --run to test in a temporary store and clean up afterwards.")
        return

    load_dotenv()
    production_id = os.getenv("VECTOR_STORE_ID", "").strip()
    if not production_id or not os.getenv("OPENAI_API_KEY"):
        parser.error("Set OPENAI_API_KEY and VECTOR_STORE_ID.")
    with httpx.Client(timeout=30) as zendesk:
        documents = collect_documents(zendesk)
    with OpenAI(max_retries=0, timeout=60) as client:
        results = run_integration(client, production_id, documents)
    write_report(*results)
    print(f"All five scenarios passed. Report: {REPORT}")


if __name__ == "__main__":
    try:
        main()
    except (OpenAIError, httpx.HTTPError, RuntimeError, ValueError, TimeoutError) as error:
        raise SystemExit(describe_error(error)) from None
