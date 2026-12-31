"""Compare a full Zendesk crawl with vv-static and sync one article at a time."""

from collections import Counter
from dataclasses import dataclass

from openai import OpenAI, OpenAIError
from openai.types.vector_stores import VectorStoreFile

from src.indexing.upload_state import Document
from src.indexing.vector_stores import STATIC, check_strategy
from src.retry import describe_error, retry
from src.sync.store import (
    attach_document,
    detach_file,
    find_uploaded_files,
    read_attachments,
    restore_attributes,
    upload_document,
    verify_version,
)


@dataclass
class ArticlePlan:
    document: Document
    action: str
    current: VectorStoreFile | None
    versions: list[VectorStoreFile]


def needs_metadata(file: VectorStoreFile) -> bool:
    required = {"article_id", "content_hash", "section", "chunk_index"}
    return not required.issubset(file.attributes or {})


def group_versions(
    client: OpenAI, documents: list[Document], attachments: dict[str, VectorStoreFile]
) -> dict[str, list[VectorStoreFile]]:
    by_name = {document.remote_name: document for document in documents}
    versions = {}
    for file in attachments.values():
        attributes = file.attributes or {}
        article_id = attributes.get("article_id")
        if file.status == "completed" and needs_metadata(file):
            # Only the exact article ID + full SHA-256 can prove which metadata belongs here.
            original = retry(lambda: client.files.retrieve(file.id))
            document = by_name.get(original.filename)
            if original.id != file.id or document is None:
                raise RuntimeError(f"Cannot recover metadata on {file.id} from this crawl.")
            article_id = document.article_id
        elif not article_id or not attributes.get("content_hash"):
            raise RuntimeError(f"Missing article metadata on {file.id}. Check vv-static.")

        versions.setdefault(article_id, []).append(file)
    return versions


def plan_article(document: Document, versions: list[VectorStoreFile]) -> ArticlePlan:
    action = "added"
    for file in versions:
        if file.status != "completed":
            continue
        action = "updated"
        # For missing attributes, group_versions already checked the exact filename.
        if needs_metadata(file) or file.attributes["content_hash"] == document.content_hash:
            return ArticlePlan(document, "skipped", file, versions)
    return ArticlePlan(document, action, None, versions)


def index_document(
    client: OpenAI, store_id: str, plan: ArticlePlan, uploaded: dict
) -> VectorStoreFile:
    document = plan.document
    file_id = uploaded.get(document.remote_name)
    if file_id is None:
        file_id = upload_document(client, document)
    else:
        for file in plan.versions:
            if file.id == file_id:
                # Retry a failed attachment using the original upload.
                if file.status not in ("failed", "cancelled"):
                    raise RuntimeError(f"Unexpected attachment {file_id} in vv-static.")
                detach_file(client, store_id, file_id)
    return attach_document(client, store_id, file_id, document)


def sync_article(
    client: OpenAI, store_id: str, plan: ArticlePlan, uploaded: dict, dry_run: bool,
) -> None:
    document = plan.document
    for file in plan.versions:
        if file.status == "in_progress":
            raise RuntimeError(f"{file.id} is still indexing. Rerun later.")

    current = plan.current
    if current is None:
        if dry_run:
            return
        current = index_document(client, store_id, plan, uploaded)

    repair = current.status == "completed" and needs_metadata(current)
    if repair:
        check_strategy(current, STATIC)
        expected = document.attributes()
        for key, value in (current.attributes or {}).items():
            if key not in expected or expected[key] != value:
                raise RuntimeError(f"Conflicting metadata on {current.id}.")
        if dry_run:
            print(f"Would restore metadata for article {document.article_id}.")
            return
        current = restore_attributes(client, store_id, current, document)

    verify_version(current, document)
    if repair:
        print(f"Restored metadata for article {document.article_id}.")

    # Finish this article before starting the next. A later failure cannot undo it.
    for file in plan.versions:
        if file.status != "completed" or file.id == current.id:
            continue
        if dry_run:
            print(f"Would detach old version {file.id} for article {document.article_id}.")
        else:
            detach_file(client, store_id, file.id)


def sync_articles(
    client: OpenAI, store_id: str, documents: list[Document], *, dry_run: bool
) -> dict[str, int]:
    if not documents:
        raise ValueError("Refusing to sync an empty crawl.")
    store = retry(lambda: client.vector_stores.retrieve(store_id))
    if store.id != store_id or store.name != STATIC.name or store.status != "completed":
        raise RuntimeError("VECTOR_STORE_ID must point to an active vv-static store.")
    return sync_verified_store(client, store_id, documents, dry_run=dry_run)


def sync_verified_store(
    client: OpenAI, store_id: str, documents: list[Document], *, dry_run: bool
) -> dict[str, int]:
    """The caller must verify the production or temporary store before syncing."""
    attachments = read_attachments(client, store_id)
    versions = group_versions(client, documents, attachments)
    plans = []
    for document in documents:
        plans.append(plan_article(document, versions.get(document.article_id, [])))

    missing = versions.keys() - {document.article_id for document in documents}
    for article_id in sorted(missing):
        print(f"WARNING: Article {article_id} missing from Zendesk sections. Keeping it in the store.")

    uploaded = {}
    if not dry_run and any(plan.current is None for plan in plans):
        uploaded = find_uploaded_files(client)

    counts = Counter()
    failures = []
    for plan in plans:
        article_id = plan.document.article_id
        try:
            sync_article(client, store_id, plan, uploaded, dry_run)
            counts[plan.action] += 1
            if not dry_run and plan.action != "skipped":
                print(f"Article {article_id} {plan.action}", flush=True)
        except (OpenAIError, RuntimeError, TimeoutError) as error:
            if getattr(error, "status_code", None) in (401, 403):
                raise
            message = f"Article {article_id}: {describe_error(error)}"
            print(f"ERROR: {message}", flush=True)
            failures.append(message)

    label = "Dry run" if dry_run else "Sync complete"
    if failures:
        label = "Dry run failed" if dry_run else "Sync incomplete"
    print(
        f"{label}: added={counts['added']} updated={counts['updated']} "
        f"skipped={counts['skipped']} failed={len(failures)} missing={len(missing)}",
        flush=True,
    )
    if failures:
        raise RuntimeError(f"{len(failures)} article(s) failed. {failures[0]}")
    return {
        "added": counts["added"],
        "updated": counts["updated"],
        "skipped": counts["skipped"],
        "failed": len(failures),
        "missing": len(missing),
    }
