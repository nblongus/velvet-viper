"""Read English articles from the selected Zendesk sections."""

from collections.abc import Iterator
from dataclasses import dataclass

import httpx


BASE_URL = "https://support.optisigns.com/api/v2/help_center/en-us"
SECTION_NAMES = {
    26324076807315: "YouTube & Other Video Platforms",
    26324064516755: "Google Apps",
    26324023523603: "Microsoft Apps",
}


@dataclass(frozen=True)
class Article:
    id: int
    title: str
    url: str
    body: str
    section_name: str


def fetch_section(client: httpx.Client, section_id: int) -> Iterator[Article]:
    """Fetch one page at a time and yield each article to the caller."""
    section_url = f"{BASE_URL}/sections/{section_id}"
    page_url = f"{section_url}/articles.json?page[size]=100"
    visited_page_urls = set()

    # Zendesk can omit the .json suffix from the next page URL.
    headers = {"Accept": "application/json"}

    while True:
        # Stop if Zendesk sends us back to a page we already read.
        if page_url in visited_page_urls:
            raise ValueError(f"Repeated pagination URL for section {section_id}")

        visited_page_urls.add(page_url)

        response = client.get(page_url, headers=headers)
        response.raise_for_status()
        page = response.json()

        for article_data in page["articles"]:
            article = Article(
                id=int(article_data["id"]),
                title=article_data["title"],
                url=article_data["html_url"],
                body=article_data["body"],
                section_name=SECTION_NAMES[section_id],
            )
            yield article

        has_more_pages = page["meta"]["has_more"]
        if not has_more_pages:
            return

        page_url = page["links"]["next"]
