import unittest

import httpx

from converter import convert_body, render_article
from zendesk import Article, fetch_section


class ZendeskTests(unittest.TestCase):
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
            articles = list(fetch_section(client, 42))

        self.assertEqual(len(requested_urls), 2)
        first_request_url = requested_urls[0]
        self.assertIn("/sections/42/articles.json", first_request_url.path)
        self.assertEqual(first_request_url.params["page[size]"], "100")
        self.assertEqual(str(requested_urls[1]), second_page_url)

        self.assertEqual(len(articles), 2)
        self.assertEqual(articles[0].id, 1)
        self.assertEqual(articles[1].id, 2)

    def test_failed_request_is_not_treated_as_an_empty_section(self):
        def respond_with_rate_limit(request):
            return httpx.Response(429)

        transport = httpx.MockTransport(respond_with_rate_limit)
        with httpx.Client(transport=transport) as client:
            with self.assertRaises(httpx.HTTPStatusError):
                list(fetch_section(client, 42))


class MarkdownTests(unittest.TestCase):
    def test_preserves_source_heading_links_and_code(self):
        body = """
            <a href="#Setup">Jump</a><a name="Setup"></a>
            <h2>Setup</h2><a href="../guide">Guide</a>
            <pre><code>if ready:\n    start()</code></pre>
        """
        article = Article(id=42, title="Demo", url="https://example.com/demo", body=body)
        result = render_article(article)

        self.assertTrue(result.startswith("# Demo\n\nArticle URL: https://example.com/demo"))
        self.assertIn("[Jump](#Setup)", result)
        self.assertIn('<a id="Setup"></a>', result)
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

    def test_empty_article_is_rejected(self):
        article = Article(id=42, title="Demo", url="https://example.com", body="<img>")

        with self.assertRaises(ValueError):
            render_article(article)


if __name__ == "__main__":
    unittest.main()
