"""Save each Zendesk article as a Markdown file."""

from pathlib import Path

import httpx

from src.ingestion.converter import render_article
from src.ingestion.zendesk import SECTION_NAMES, fetch_section


def main() -> None:
    output_directory = Path("articles")
    output_directory.mkdir(exist_ok=True)
    total_articles = 0

    with httpx.Client(timeout=30.0) as client:
        for section_id in SECTION_NAMES:
            articles_in_section = 0

            for article in fetch_section(client, section_id):
                markdown_content = render_article(article)

                # The article ID stays the same even if the title changes.
                file_path = output_directory / f"{article.id}.md"
                file_path.write_text(markdown_content, encoding="utf-8", newline="\n")

                articles_in_section += 1

            total_articles += articles_in_section
            print(f"Section {section_id}: {articles_in_section} articles")

    print(f"Wrote {total_articles} Markdown files to {output_directory.resolve()}")


if __name__ == "__main__":
    main()
