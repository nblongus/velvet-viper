"""Preview a benchmark upload locally. Only --apply contacts OpenAI."""

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError

from src.chunking.chunker import chunk_parsed_article, count_tokens, parse_article_metadata
from src.indexing.upload_state import Document, UploadState, upload_files
from src.indexing.vector_stores import (
    DEFAULT,
    HYBRID,
    STATIC,
    index_documents,
    prepare_stores,
    read_store,
    recover_indexed_files,
)

# read the local articles and chunks, verifying that the manifest is up to date.
def load_documents(root: Path) -> tuple[list[Document], list[Document]]:
    articles = []
    chunks = []
    chunk_directory = root / "chunks"
    manifest_path = chunk_directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Never upload stale chunks left over from a previous local run.
    expected_manifest = []
    for path in sorted((root / "articles").glob("*.md")):
        article_id = path.stem
        if not article_id.isdigit():
            raise ValueError(f"Unexpected article filename: {path.name}")

        markdown = path.read_text(encoding="utf-8")
        try:
            parsed_article = parse_article_metadata(markdown)
        except ValueError as error:
            raise ValueError(f"{path.name}: {error}") from error

        parts = chunk_parsed_article(parsed_article)
        section = parsed_article.section_name
        article = Document(path.name, article_id, section, markdown.encode("utf-8"))
        articles.append(article)

        for position, text in enumerate(parts, start=1):
            filename = f"{article_id}-{position:03d}.md"
            content = (chunk_directory / filename).read_bytes()
            if content != text.encode("utf-8"):
                raise ValueError(f"Stale {filename}. Run chunk_articles.py again.")

            chunks.append(Document(filename, article_id, section, content, position))
            expected_manifest.append({
                "article_id": article_id,
                "filename": filename,
                "tokens": count_tokens(text),
            })

    if not articles or manifest != expected_manifest:
        raise ValueError("Missing or outdated articles. Check main.py and rerun chunk_articles.py.")
    return articles, chunks

# Upload the benchmark articles and chunks to OpenAI, then index them in three vector stores.
def upload_benchmark(client: OpenAI, articles: list[Document], chunks: list[Document], state_path: Path) -> None:
    state = UploadState(state_path)
    prepare_stores(client, state)
    plans = {DEFAULT: articles, STATIC: articles, HYBRID: chunks}
    snapshots = {}
    recovered = set()
    for strategy, documents in plans.items():
        attachments = read_store(client, strategy, state)
        snapshots[strategy] = attachments
        recovered.update(recover_indexed_files(documents, attachments, state))

    # All recovered IDs already exist remotely. Save them together.
    state.save()

    # Both managed strategies reference the same uploaded original.
    remaining = []
    for document in articles + chunks:
        if document.filename not in recovered:
            remaining.append(document)
    print(f"Recovered from store attributes: {len(recovered)} files")
    upload_files(client, remaining, state)

    for strategy, documents in plans.items():
        index_documents(client, strategy, documents, state, snapshots[strategy])


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Upload and sync the three benchmark stores")
    arguments = parser.parse_args()

    articles, chunks = load_documents(Path.cwd())
    print(f"Local input: {len(articles)} articles, {len(chunks)} hybrid chunks")
    print(f"Plan: {len(articles) + len(chunks)} files, {2 * len(articles) + len(chunks)} attachments")
    if not arguments.apply:
        print("Preview only. No requests sent to OpenAI.")
        return

    # A lost response to POST can mean the upload succeeded. Reconcile on rerun
    # instead of retrying a write blindly.
    try:
        with OpenAI(max_retries=0, timeout=60.0) as client:
            upload_benchmark(client, articles, chunks, Path("state/upload_manifest.json"))
    except OpenAIError as error:
        # Raw authentication errors may include parts of the key.
        status = getattr(error, "status_code", None)
        message = f"OpenAI request failed ({type(error).__name__}, HTTP {status})."
        raise SystemExit(message + " Check credentials and connectivity, then rerun.") from None


if __name__ == "__main__":
    main()
