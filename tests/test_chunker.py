import unittest

from src.chunking.chunker import (
    MAX_CHUNK_TOKENS,
    chunk_article,
    count_tokens,
    parse_article_metadata,
    read_blocks,
)


HEADER = "# Test guide\n\nArticle URL: https://example.com/guide\n\nSection: Apps\n\n"


class ChunkingTests(unittest.TestCase):
    def test_short_article_stays_intact(self):
        article = HEADER + "## Setup\n\nPress **Save**."
        self.assertEqual(chunk_article(article), [article])

    def test_rejects_missing_source_metadata(self):
        with self.assertRaises(ValueError):
            chunk_article("# Guide\n\nJust a paragraph.")

    def test_rejects_invalid_section_before_chunking(self):
        invalid_sections = [
            "Wrong field: Apps",
            "Section:    ",
            "Section: Apps\nUnexpected text",
            "Section: " + "x" * 513,
        ]
        for section in invalid_sections:
            with self.subTest(section=section):
                markdown = HEADER.replace("Section: Apps", section) + "Body"
                with self.assertRaisesRegex(ValueError, "Section"):
                    chunk_article(markdown)

    def test_section_accepts_512_characters(self):
        name = "x" * 512
        markdown = HEADER.replace("Section: Apps", "Section: " + name) + "Body"
        self.assertEqual(parse_article_metadata(markdown).section_name, name)

    def test_keeps_reference_link_definitions(self):
        body = "Open [the guide][help].\n\n[help]: ../guide"
        blocks = read_blocks(body)
        self.assertEqual(blocks[-1].text, "[help]: ../guide")

    def test_code_comments_and_nested_headings_do_not_split_sections(self):
        body = (
            "## Setup\n\n"
            "```python\n## A comment\nprint('hello')\n```\n\n"
            "> ## Quoted title\n\n"
            "- Item\n  - Nested item\n\n"
            "| Setting | Value |\n| --- | --- |\n| Volume | 5 |"
        )
        blocks = read_blocks(body)
        tags = [block.tag for block in blocks]
        self.assertEqual(tags, ["h2", "code", "blockquote", "ul", "table"])

    def test_intro_and_short_section_merge_without_absorbing_next_topic(self):
        introduction = "Overview."
        setup = "## Setup\n\n" + "Start " * 450
        playback = "## Playback\n\n" + "Play " * 500
        note = "## Note\n\nClick Save."
        article = HEADER + "\n\n".join([introduction, setup, playback, note])

        chunks = chunk_article(article)

        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0], HEADER + introduction + "\n\n" + setup)
        self.assertEqual(chunks[1], HEADER + playback + "\n\n" + note)

    def test_large_section_repeats_parent_heading_and_metadata(self):
        parent = "## Creating an app\n\n"
        display = "### Display\n\n" + "Display " * 500
        playback = "### Playback\n\n" + "Play " * 500
        article = HEADER + parent + display + "\n\n" + playback

        chunks = chunk_article(article)

        self.assertEqual(chunks, [HEADER + parent + display, HEADER + parent + playback])

    def test_paragraph_split_carries_over_one_short_step(self):
        headings = "## Setup\n\n### Connect\n\n"
        first = "First " * 500
        step = "Select your device."
        last = "Save " * 500
        article = HEADER + headings + "\n\n".join([first, step, last])

        chunks = chunk_article(article)

        self.assertEqual(len(chunks), 2)
        self.assertTrue(chunks[0].endswith(step))
        self.assertEqual(chunks[1], HEADER + headings + step + "\n\n" + last)

    def test_keeps_table_and_list_whole_at_a_chunk_boundary(self):
        table = "| App | Name |\n| --- | --- |\n" + "| YouTube | Video |\n" * 65
        steps = "- Select an app\n- Save it"
        article = HEADER + "## Setup\n\n" + "Start " * 650 + "\n\n" + table + "\n" + steps

        chunks = chunk_article(article)

        self.assertEqual(len(chunks), 2)
        self.assertIn(table, chunks[1])
        self.assertIn(steps, chunks[1])

    def test_long_unicode_paragraph_has_no_broken_characters(self):
        article = HEADER + "Bắt đầu 🚀 " * 600 + "Kết thúc"
        chunks = chunk_article(article)

        self.assertGreater(len(chunks), 1)
        self.assertEqual(chunks, chunk_article(article))
        self.assertTrue(chunks[-1].endswith("Kết thúc"))
        for chunk in chunks:
            self.assertTrue(chunk.startswith(HEADER))
            self.assertNotIn("\ufffd", chunk)
            self.assertLessEqual(count_tokens(chunk), MAX_CHUNK_TOKENS)

    def test_long_code_block_repeats_opening_and_closing_fences(self):
        code = "```python\n" + "print(42)\n" * 450 + "```"
        chunks = chunk_article(HEADER + code)

        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertTrue(chunk.startswith(HEADER + "```python\n"))
            self.assertTrue(chunk.endswith("\n```"))
            self.assertLessEqual(count_tokens(chunk), MAX_CHUNK_TOKENS)
