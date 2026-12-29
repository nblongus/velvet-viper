"""Convert Zendesk article bodies from HTML to Markdown."""

from html import escape

from bs4 import BeautifulSoup
from markdownify import MarkdownConverter

from zendesk import Article


IMAGE_EXTENSIONS = ("png", "jpg", "jpeg", "gif", "webp", "svg", "bmp", "avif")


class ArticleConverter(MarkdownConverter):
    def convert_a(self, link, text, parent_tags):
        """Keep the targets of links in the article's table of contents."""
        markdown_link = super().convert_a(link, text, parent_tags)

        # Zendesk often puts an empty <a name="Setup"></a> before a heading.
        anchor_name = link.get("name") or link.get("id")
        if not anchor_name:
            return markdown_link

        safe_anchor_name = escape(anchor_name)
        anchor = f'<a id="{safe_anchor_name}"></a>'
        return anchor + markdown_link


def is_image_filename(description: str) -> bool:
    # Keep descriptions like "Select a file.png" even if they end in .png.
    if " " in description:
        return False

    filename, separator, extension = description.rpartition(".")
    if not separator or not filename:
        return False

    return extension.lower() in IMAGE_EXTENSIONS


def replace_images_with_descriptions(document: BeautifulSoup) -> None:
    for image in document.find_all("img"):
        alternative_text = image.get("alt", "")
        words = alternative_text.split()
        description = " ".join(words)

        if not description or is_image_filename(description):
            image.decompose()
            continue

        image.replace_with(f"[Image: {description}]")


def convert_body(html: str) -> str:
    document = BeautifulSoup(html, "html.parser")

    unwanted_elements = document.select(
        "script, style, nav, [role='navigation'], .advertisement"
    )
    for element in unwanted_elements:
        element.decompose()

    replace_images_with_descriptions(document)

    for table in document.find_all("table"):
        table_text = table.get_text(strip=True)
        if not table_text:
            table.decompose()

    # ATX headings use # for titles, ## for sections, and so on.
    converter = ArticleConverter(heading_style="ATX", bullets="-")
    markdown_body = converter.convert_soup(document)
    return markdown_body.strip()


def render_article(article: Article) -> str:
    html_body = article.body or ""
    markdown_body = convert_body(html_body)

    if not markdown_body:
        raise ValueError(f"Empty article after conversion: {article.id}")

    title = f"# {article.title}"
    source = f"Article URL: {article.url}"
    return f"{title}\n\n{source}\n\n{markdown_body}\n"
