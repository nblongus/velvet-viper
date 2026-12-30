"""Convert Zendesk article bodies from HTML to Markdown."""

from bs4 import BeautifulSoup, Tag
from markdownify import MarkdownConverter

from src.ingestion.zendesk import Article


IMAGE_EXTENSIONS = ("png", "jpg", "jpeg", "gif", "webp", "svg", "bmp", "avif")

PROMOTIONAL_SENTENCE = "OptiSigns is the leader in digital signage software."
SUPPORT_MESSAGE = (
    "If you have any additional questions, concerns or any feedback about OptiSigns, "
    "feel free to reach out to our support team at support@optisigns.com"
)
FEEDBACK_MESSAGE = (
    "If you have feedback on how to make the how-to guides better, "
    "please let us know at: support@optisigns.com"
)

# delete hidden space "\u00a0" in prose but not in code examples
def normalize_spaces(document: BeautifulSoup) -> None:
    """Replace non-breaking spaces in prose without changing code examples."""
    for text in document.find_all(string=True):
        if "\u00a0" not in text:
            continue
        if text.find_parent(["pre", "code"]):
            continue

        normalized_text = text.replace("\u00a0", " ")
        text.replace_with(normalized_text)

def is_standard_footer(text: str) -> bool:
    # Compare complete messages so we keep troubleshooting instructions.
    text = " ".join(text.split())
    text = text.removesuffix(".")
    text = text.replace("concerns, or", "concerns or")

    if text == SUPPORT_MESSAGE or text == FEEDBACK_MESSAGE:
        return True

    return text == PROMOTIONAL_SENTENCE + " " + SUPPORT_MESSAGE


def is_at_end_of_article(paragraph: Tag) -> bool:
    # A list of related links can follow the article's closing message.
    last_text = paragraph.find_all(string=True)[-1]
    for text in last_text.find_all_next(string=True):
        next_text = text.strip()
        if next_text:
            return next_text == "Related Articles"
    return True


def remove_standard_footer(document: BeautifulSoup) -> None:
    for paragraph in document.find_all(["p", "div"]):
        if not is_standard_footer(paragraph.get_text()):
            continue
        if paragraph.find(["pre", "code"]) or paragraph.find_parent(["pre", "code"]):
            continue
        if not is_at_end_of_article(paragraph):
            continue

        heading = paragraph.find_previous_sibling()
        if heading and heading.name == "h3":
            if heading.get_text(strip=True) in ("That's all!", "That’s all!"):
                heading.decompose()

        divider = paragraph.find_previous_sibling()
        if divider and divider.name == "hr":
            divider.decompose()

        paragraph.decompose()
        return


# check if the description looks like a filename with an image extension
def is_image_filename(description: str) -> bool:
    if " " in description:
        return False

    filename, separator, extension = description.rpartition(".")
    if not separator or not filename:
        return False

    return extension.lower() in IMAGE_EXTENSIONS

# Replace image tags with their descriptions.
def replace_images_with_descriptions(document: BeautifulSoup) -> None:
    for image in document.find_all("img"):
        alternative_text = image.get("alt") or ""
        words = alternative_text.split()
        description = " ".join(words)

        if not description or is_image_filename(description):
            image.decompose()
            continue

        image.replace_with(f"[Image: {description}]")

# Convert HTML to Markdown using markdownify, with some customizations.
def convert_body(html: str) -> str:
    document = BeautifulSoup(html, "html.parser")

    unwanted_elements = document.select("script, style, nav, [role='navigation'], .advertisement")
    for element in unwanted_elements:
        element.decompose()

    normalize_spaces(document)
    replace_images_with_descriptions(document)
    remove_standard_footer(document)

    for table in document.find_all("table"):
        table_text = table.get_text(strip=True)
        if not table_text:
            table.decompose()

    # ATX headings use # for titles, ## for sections, and so on.
    converter = MarkdownConverter(heading_style="ATX", bullets="-")
    markdown_body = converter.convert_soup(document)
    return markdown_body.strip()

# create a Markdown file with the article title, URL, and converted body
def render_article(article: Article) -> str:
    html_body = article.body or ""
    markdown_body = convert_body(html_body)

    if not markdown_body:
        raise ValueError(f"Empty article after conversion: {article.id}")

    clean_title = article.title.replace("\u00a0", " ")
    title = f"# {clean_title}"
    source = f"Article URL: {article.url}"
    section = f"Section: {article.section_name}"
    return f"{title}\n\n{source}\n\n{section}\n\n{markdown_body}\n"
