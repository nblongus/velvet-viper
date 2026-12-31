import unittest
from unittest.mock import call, patch

import httpx
from bs4 import BeautifulSoup

from src.ingestion.converter import convert_body, render_article, replace_images_with_descriptions
from src.ingestion.zendesk import Article, fetch_section
from src.retry import retry_delay


class ZendeskTests(unittest.TestCase):
    def test_retry_after_accepts_bounded_integer_seconds_only(self):
        for header in (None, "", "-1", "1.5", "nan", "Wed, 31 Dec 2026 10:00:00 GMT"):
            self.assertEqual(retry_delay(header, 4), 4)
        self.assertEqual(retry_delay(" 05 ", 1), 5)
        self.assertEqual(retry_delay("0", 2), 0)
        self.assertEqual(retry_delay("3600", 1), 30)
        self.assertEqual(retry_delay("9" * 5000, 1), 30)

    @patch("src.retry.time.sleep")
    def test_retries_only_the_failed_page_with_bounded_wait(self, sleep):
        urls = []
        second_page = "https://support.optisigns.com/articles?page=2"

        def respond(request):
            urls.append(str(request.url))
            if len(urls) == 1:
                return httpx.Response(200, json={
                    "articles": [], "meta": {"has_more": True}, "links": {"next": second_page}
                })
            if len(urls) == 2:
                raise httpx.ReadTimeout("Timeout", request=request)
            if len(urls) == 3:
                return httpx.Response(429, headers={"Retry-After": "3600"})
            if len(urls) == 4:
                return httpx.Response(503, headers={"Retry-After": "bad date"})
            return httpx.Response(200, json={"articles": [], "meta": {"has_more": False}})

        with httpx.Client(transport=httpx.MockTransport(respond)) as client:
            self.assertEqual(list(fetch_section(client, 42)), [])
        self.assertEqual(urls[1:], [second_page] * 4)
        self.assertEqual(sleep.call_args_list, [call(1), call(30), call(4)])

    def test_follows_cursor_verbatim_until_last_page(self):
        second_page_url = "https://support.optisigns.com/articles?page%5Bafter%5D=abc%2B123"
        requested_urls = []

        def respond_to_request(request):
            self.assertEqual(request.headers["Accept"], "application/json")
            requested_urls.append(request.url)

            if len(requested_urls) == 1:
                article_id = 1
                next_page_url = second_page_url
            else:
                article_id = 2
                next_page_url = None

            article = {
                "id": article_id,
                "title": "Example",
                "html_url": "https://example.com/guide",
                "body": "<p>Body</p>",
            }
            page = {
                "articles": [article],
                "meta": {"has_more": next_page_url is not None},
                "links": {"next": next_page_url},
            }
            return httpx.Response(200, json=page)

        transport = httpx.MockTransport(respond_to_request)
        with httpx.Client(transport=transport) as client:
            articles = list(fetch_section(client, 26324064516755))

        self.assertEqual(len(requested_urls), 2)
        first_request_url = requested_urls[0]
        self.assertIn("/sections/26324064516755/articles.json", first_request_url.path)
        self.assertEqual(first_request_url.params["page[size]"], "100")
        self.assertEqual(str(requested_urls[1]), second_page_url)

        self.assertEqual(len(articles), 2)
        self.assertEqual(articles[0].id, 1)
        self.assertEqual(articles[1].id, 2)
        self.assertEqual(articles[0].section_name, "Google Apps")
        self.assertEqual(articles[1].section_name, "Google Apps")

    @patch("src.retry.time.sleep")
    def test_failed_request_is_not_treated_as_an_empty_section(self, sleep):
        def respond_with_rate_limit(request):
            return httpx.Response(429)

        transport = httpx.MockTransport(respond_with_rate_limit)
        with httpx.Client(transport=transport) as client:
            with self.assertRaises(httpx.HTTPStatusError):
                list(fetch_section(client, 42))
        self.assertEqual(sleep.call_args_list, [call(1), call(2), call(4)])


class MarkdownTests(unittest.TestCase):
    def test_preserves_source_heading_links_and_code(self):
        body = """
            <a href="#Setup">Jump</a><a name="Setup"></a>
            <h2>Setup</h2><a href="../guide">Guide</a>
            <pre><code>if ready:\n    start()</code></pre>
        """
        article = Article(
            id=42,
            title="Demo",
            url="https://example.com/demo",
            body=body,
            section_name="Google Apps",
        )
        result = render_article(article)

        self.assertTrue(result.startswith("# Demo\n\nArticle URL: https://example.com/demo"))
        self.assertIn("\nSection: Google Apps\n", result)
        self.assertIn("[Jump](#Setup)", result)
        self.assertNotIn("<a ", result)
        self.assertIn("## Setup", result)
        self.assertIn("[Guide](../guide)", result)
        self.assertIn("```\nif ready:\n    start()\n```", result)

    def test_image_description_stays_between_steps(self):
        html = """
            <p>Open Apps.</p>
            <img src="1.png" alt="  Select   YouTube  ">
            <p>Save.</p>
            <img src="2.png" alt="mceclip1.PNG"><img src="3.png"><img alt=" ">
        """
        expected = "Open Apps.\n\n[Image: Select YouTube]\n\nSave."
        self.assertEqual(convert_body(html), expected)

    def test_removes_image_when_alt_is_none(self):
        document = BeautifulSoup('<img src="example.png">', "html.parser")
        document.img.attrs["alt"] = None

        replace_images_with_descriptions(document)

        self.assertIsNone(document.find("img"))

    def test_keeps_a_description_that_mentions_a_filename(self):
        html = '<img alt="Select a file.png">'
        self.assertEqual(convert_body(html), "[Image: Select a file.png]")

    def test_removes_noise_and_keeps_article_text(self):
        html = """
            <nav>Menu</nav><div class="advertisement">Ad</div>
            <script>track()</script><style>h2 { color: red }</style>
            <table><tr><td>&nbsp;</td></tr></table>
            <p>Press <strong>Save</strong>.</p>
        """
        self.assertEqual(convert_body(html), "Press **Save**.")

    def test_normalizes_spaces_except_in_code(self):
        html = """
            <p>Click&nbsp;Save and select <code>a&nbsp;b</code>.</p>
            <pre>first&nbsp;line</pre>
        """
        result = convert_body(html)

        self.assertIn("Click Save", result)
        self.assertIn("a\u00a0b", result)
        self.assertIn("first\u00a0line", result)

    def test_removes_closing_promotion_and_support_message(self):
        html = """
            <p>Click Save.</p>
            <hr>
            <h3>That’s all!</h3>
            <p>OptiSigns is the leader in <a href="/">digital signage software</a>.
            If you have any additional questions, concerns or any feedback about
            OptiSigns, feel free to reach out to our support team at&nbsp;<a
            href="mailto:support@optisigns.com">support@optisigns.com</a>.</p>
        """
        self.assertEqual(convert_body(html), "Click Save.")

    def test_removes_feedback_before_related_links(self):
        html = """
            <p>Open Apps.</p>
            <div>If you have feedback on how to make the how-to guides better,
            please let us know at: support@optisigns.com</div>
            <hr>
            <h2>Related Articles</h2>
            <p><a href="../guide">Guide</a></p>
        """
        result = convert_body(html)

        self.assertNotIn("support@optisigns.com", result)
        self.assertIn("## Related Articles", result)
        self.assertIn("[Guide](../guide)", result)

    def test_keeps_support_instructions_and_messages_in_the_body(self):
        html = """
            <p>If you have any additional questions, concerns or any feedback about
            OptiSigns, feel free to reach out to our support team at support@optisigns.com.</p>
            <h2>Contact Support</h2>
            <p>For help with the Dropbox app, contact support@optisigns.com.</p>
        """
        result = convert_body(html)
        self.assertEqual(result.count("support@optisigns.com"), 2)

    def test_preserves_footer_text_inside_a_code_example(self):
        html = """
            <div><pre>If you have feedback on how to make the how-to guides better,
            please let us know at: support@optisigns.com</pre></div>
        """
        self.assertIn("support@optisigns.com", convert_body(html))

    def test_empty_article_is_rejected(self):
        article = Article(
            id=42,
            title="Demo",
            url="https://example.com",
            body="<img>",
            section_name="Google Apps",
        )

        with self.assertRaises(ValueError):
            render_article(article)


if __name__ == "__main__":
    unittest.main()
