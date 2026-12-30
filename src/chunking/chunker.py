"""Split one exported article into self-contained Markdown chunks."""

from dataclasses import dataclass

import tiktoken
from markdown_it import MarkdownIt


MAX_CHUNK_TOKENS = 900
MIN_SECTION_TOKENS = 150
MAX_OVERLAP_TOKENS = 100
MAX_SECTION_LENGTH = 512

parser = MarkdownIt().enable("table")
tokenizer = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(tokenizer.encode_ordinary(text))


@dataclass
class Block:
    tag: str
    text: str

# use MarkdownIt to parse the article body into blocks, preserving headings, lists, tables, code fences, and paragraphs
def read_blocks(body: str) -> list[Block]:
    lines = body.split("\n")
    blocks = []
    previous_end = 0

    for token in parser.parse(body):
        # A list, table or code fence is one block, including all its children.
        if token.level != 0 or token.map is None:
            continue

        start_line, end_line = token.map
        # Reference link definitions may have no visible token of their own.
        skipped_text = "\n".join(lines[previous_end:start_line]).strip("\n")
        if skipped_text.strip():
            blocks.append(Block("reference", skipped_text))

        text = "\n".join(lines[start_line:end_line]).rstrip("\n")
        blocks.append(Block(token.tag, text))
        previous_end = end_line

    remaining_text = "\n".join(lines[previous_end:]).strip("\n")
    if remaining_text.strip():
        blocks.append(Block("reference", remaining_text))

    return blocks


def block_text(blocks: list[Block]) -> str:
    return "\n\n".join(block.text for block in blocks)


def split_by_heading(blocks: list[Block], heading: str) -> list[list[Block]]:
    sections = []
    current_section = []

    for block in blocks:
        if block.tag == heading and current_section:
            sections.append(current_section)
            current_section = []
        current_section.append(block)

    if current_section:
        sections.append(current_section)
    return sections


def merge_sections(
    sections: list[list[Block]], prefix: str, heading: str
) -> list[list[Block]]:
    """Keep independent H2 topics apart. H3 siblings share the same parent."""
    merged = []
    for index, section in enumerate(sections):
        if not merged:
            merged.append(section)
            continue

        previous = merged[-1]
        combined = previous + section
        if count_tokens(prefix + block_text(combined)) > MAX_CHUNK_TOKENS:
            merged.append(section)
            continue

        is_introduction = index == 1 and previous[0].tag != heading
        has_short_section = (
            count_tokens(block_text(previous)) < MIN_SECTION_TOKENS
            or count_tokens(block_text(section)) < MIN_SECTION_TOKENS
        )
        if heading == "h3" or is_introduction or has_short_section:
            merged[-1] = combined
        else:
            merged.append(section)

    return merged


def split_oversized_block(block: Block, prefix: str) -> list[str]:
    """Last resort when even one paragraph is too long."""
    text = block.text
    suffix = ""
    if block.tag == "code" and text.startswith(("```", "~~~")):
        opening_fence, _, code = text.partition("\n")
        content, _, closing_fence = code.rpartition("\n")
        if closing_fence.startswith(opening_fence[:3]):
            prefix += opening_fence + "\n"
            suffix = "\n" + closing_fence
            text = content

    budget = MAX_CHUNK_TOKENS - count_tokens(prefix) - count_tokens(suffix)
    if budget <= MAX_OVERLAP_TOKENS or not text:
        raise ValueError("Article metadata and headings leave too little space for content")

    tokens = tokenizer.encode_ordinary(text)
    # Several tokens can encode one Unicode character. Slice the original text
    # at character boundaries to avoid inserting replacement characters.
    _, offsets = tokenizer.decode_with_offsets(tokens)
    offsets.append(len(text))
    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + budget, len(tokens))
        while end > start:
            content = text[offsets[start]:offsets[end]]
            chunk = prefix + content + suffix
            if count_tokens(chunk) <= MAX_CHUNK_TOKENS:
                break
            end -= 1

        if end <= start + MAX_OVERLAP_TOKENS and end < len(tokens):
            raise ValueError("Too little space for a chunk with overlap")

        chunks.append(chunk)
        if end == len(tokens):
            break
        start = end - MAX_OVERLAP_TOKENS

    return chunks


def split_by_paragraph(blocks: list[Block], prefix: str) -> list[str]:
    chunks = []
    current = []
    for block in blocks:
        if count_tokens(prefix + block_text(current + [block])) <= MAX_CHUNK_TOKENS:
            current.append(block)
            continue

        if current:
            chunks.append(prefix + block_text(current))
            previous = current[-1]
            current = []
            # Repeat a short preceding paragraph only if the next block still fits.
            if previous.tag == "p" and count_tokens(previous.text) <= MAX_OVERLAP_TOKENS:
                if count_tokens(prefix + block_text([previous, block])) <= MAX_CHUNK_TOKENS:
                    current.append(previous)

        if count_tokens(prefix + block.text) > MAX_CHUNK_TOKENS:
            chunks.extend(split_oversized_block(block, prefix))
        else:
            current.append(block)

    if current:
        chunks.append(prefix + block_text(current))
    return chunks


def split_sections(blocks: list[Block], prefix: str, heading: str) -> list[str]:
    """Try H2 first. Only oversized sections need H3 or paragraph splitting."""
    sections = split_by_heading(blocks, heading)
    sections = merge_sections(sections, prefix, heading)
    chunks = []

    for section in sections:
        content = prefix + block_text(section)
        if count_tokens(content) <= MAX_CHUNK_TOKENS:
            chunks.append(content)
            continue

        # Repeat the parent heading on every smaller chunk.
        child_prefix = prefix
        if section[0].tag == heading:
            child_prefix += section[0].text + "\n\n"
            section = section[1:]
            if not section:
                raise ValueError("A heading alone exceeds the chunk limit")

        if heading == "h2":
            chunks.extend(split_sections(section, child_prefix, "h3"))
        else:
            chunks.extend(split_by_paragraph(section, child_prefix))

    return chunks


@dataclass
class ParsedArticle:
    header: str
    section_name: str
    body: str


def parse_article_metadata(markdown: str) -> ParsedArticle:
    """Read the same three header lines for both chunking and upload."""
    markdown = markdown.strip("\r\n").replace("\r\n", "\n")
    parts = markdown.split("\n\n", maxsplit=3)
    if len(parts) != 4:
        raise ValueError("Expected an article with a title, URL, section and body")

    title, source, section_line, body = parts
    if not title.startswith("# ") or not body.strip():
        raise ValueError("Missing article title or body")
    if not source.startswith("Article URL: "):
        raise ValueError("Missing Article URL")
    if not section_line.startswith("Section: ") or "\n" in section_line:
        raise ValueError("Expected a single Section: line after Article URL")

    section_name = section_line.removeprefix("Section: ").strip()
    if not section_name or len(section_name) > MAX_SECTION_LENGTH:
        raise ValueError(f"Section must contain 1 to {MAX_SECTION_LENGTH} characters")

    header = f"{title}\n\n{source}\n\n{section_line}\n\n"
    return ParsedArticle(header, section_name, body)


def chunk_parsed_article(article: ParsedArticle) -> list[str]:
    markdown = article.header + article.body
    if count_tokens(markdown) <= MAX_CHUNK_TOKENS:
        return [markdown]

    blocks = read_blocks(article.body)
    return split_sections(blocks, article.header, "h2")


def chunk_article(markdown: str) -> list[str]:
    article = parse_article_metadata(markdown)
    return chunk_parsed_article(article)
