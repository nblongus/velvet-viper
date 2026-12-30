"""Build a local preview of the hybrid chunks without uploading anything."""

import json
from pathlib import Path

from src.chunking.chunker import MAX_CHUNK_TOKENS, chunk_article, count_tokens


def main() -> None:
    # take list of all Markdown files
    article_paths = sorted(Path("articles").glob("*.md"))
    if not article_paths:
        raise SystemExit("No Markdown articles found. Run main.py first.")

    # create a new directory for the chunks and a manifest file
    output_directory = Path("chunks")
    output_directory.mkdir(exist_ok=True)
    manifest = []
    total_tokens = 0

    for article_path in article_paths:
        # read the Markdown file, chunk it
        markdown = article_path.read_text(encoding="utf-8")
        chunks = chunk_article(markdown)
        article_id = article_path.stem

        # write each chunk to a separate file and record its metadata in the manifest
        for position, chunk in enumerate(chunks, start=1):
            token_count = count_tokens(chunk)
            filename = f"{article_id}-{position:03d}.md"
            if token_count > MAX_CHUNK_TOKENS:
                raise ValueError(f"{filename} exceeds the token limit")

            file_path = output_directory / filename
            file_path.write_text(chunk, encoding="utf-8", newline="\n")
            total_tokens += token_count
            manifest.append({
                "article_id": article_id,
                "filename": filename,
                "tokens": token_count,
            })

        print(f"Article {article_id}: {len(chunks)} chunks")

    # This list identifies the current files even when an article gets shorter.
    manifest_path = output_directory / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Local preview: {len(article_paths)} articles, {len(manifest)} chunks, {total_tokens} tokens")


if __name__ == "__main__":
    main()
