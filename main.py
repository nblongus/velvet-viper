"""Sync Zendesk articles to vv-static or export Markdown for inspection."""

import argparse
import os
from datetime import UTC, datetime
from pathlib import Path

import httpx
from dotenv import load_dotenv
from openai import OpenAI, OpenAIError

from src.indexing.upload_state import Document
from src.ingestion.converter import render_article
from src.ingestion.zendesk import SECTION_NAMES, fetch_section
from src.retry import describe_error
from src.sync.pipeline import sync_articles


def collect_documents(client: httpx.Client) -> list[Document]:
    """Finish all three sections before writing anything."""
    documents = []
    seen_ids = set()
    for section_id in SECTION_NAMES:
        for article in fetch_section(client, section_id):
            article_id = str(article.id)
            if article_id in seen_ids:
                raise ValueError(f"Duplicate Zendesk article {article_id}. Check the sections.")
            seen_ids.add(article_id)

            markdown = render_article(article)
            document = Document(
                filename=f"{article_id}.md",
                article_id=article_id,
                section=article.section_name,
                content=markdown.encode("utf-8"),
            )
            documents.append(document)

    if not documents:
        raise ValueError("Zendesk returned zero articles. Stopping without changes.")
    return documents


def export_documents(documents: list[Document], directory: Path) -> None:
    directory.mkdir(exist_ok=True)
    for document in documents:
        path = directory / document.filename
        path.write_bytes(document.content)
    print(f"Wrote {len(documents)} Markdown files to {directory.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--export", action="store_true", help="Save Markdown locally without OpenAI")
    modes.add_argument("--dry-run", action="store_true", help="Preview changes without writing to OpenAI")
    arguments = parser.parse_args()

    if not arguments.export:
        load_dotenv()
        store_id = os.getenv("VECTOR_STORE_ID", "").strip()
        if not store_id or not os.getenv("OPENAI_API_KEY", "").strip():
            parser.error("Set OPENAI_API_KEY and VECTOR_STORE_ID for vv-static, or use --export.")

    mode = "sync"
    if arguments.export:
        mode = "export"
    elif arguments.dry_run:
        mode = "dry-run"
    print(f"Started {datetime.now(UTC).isoformat(timespec='seconds')} mode={mode}", flush=True)

    try:
        with httpx.Client(timeout=30.0) as zendesk:
            documents = collect_documents(zendesk)
        print(f"Zendesk: {len(documents)} articles across {len(SECTION_NAMES)} sections", flush=True)

        if arguments.export:
            export_documents(documents, Path("articles"))
            return

        with OpenAI(max_retries=0, timeout=60.0) as openai:
            sync_articles(openai, store_id, documents, dry_run=arguments.dry_run)
    except OpenAIError as error:
        raise SystemExit(f"OpenAI request failed ({describe_error(error)}).") from None
    except (httpx.HTTPError, KeyError, ValueError, RuntimeError, TimeoutError) as error:
        raise SystemExit(describe_error(error)) from None


if __name__ == "__main__":
    main()
