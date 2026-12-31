"""Exercise the daily job without calling Zendesk or OpenAI."""

import io
import json
import os
import tempfile
import unittest
from contextlib import chdir, redirect_stdout
from pathlib import Path
from unittest.mock import call, patch

import httpx
import httpx2
from openai import AuthenticationError, OpenAI

from main import collect_documents, main
from src.indexing.upload_state import Document
from src.indexing.vector_stores import STATIC
from src.sync.pipeline import sync_articles
from tests.test_upload import FakeOpenAI


class SyncServer(FakeOpenAI):
    """Add store lookup and single-file attachment to the benchmark stub."""

    def __init__(self):
        super().__init__()
        self.requests = []
        self.store = {"id": "vs_test", "name": "vv-static", "status": "completed"}
        self.attachments["vs_test"] = {}
        self.fail_article = None
        self.errors = {}
        self.lose_response = None

    def respond(self, request):
        path = request.url.path.removeprefix("/v1/")
        self.requests.append((request.method, path))
        route = (request.method, path)
        if self.errors.get(route):
            status = self.errors[route].pop(0)
            return httpx2.Response(status, json={"message": "sensitive response"})
        if path.startswith("files/") and request.method == "GET":
            return httpx2.Response(200, json=self.files[path.split("/")[1]])
        if path == "vector_stores/vs_test" and request.method == "GET":
            return httpx2.Response(200, json=self.store)
        if path == "vector_stores/vs_test/files" and request.method == "POST":
            body = json.loads(request.read())
            if body["attributes"]["article_id"] == self.fail_article:
                self.fail_next_file = True
            self.create_batch("vs_test", [body])
            file = self.attachments["vs_test"][body["file_id"]]
            response = httpx2.Response(200, json=file)
        else:
            response = super().respond(request)
        if route == self.lose_response:
            self.lose_response = None
            raise httpx2.ReadTimeout("Lost response after write", request=request)
        return response


class SyncTests(unittest.TestCase):
    def setUp(self):
        self.server = SyncServer()
        self.sleep = self.enterContext(patch("src.retry.time.sleep"))
        self.files = self.server.attachments["vs_test"]
        transport = httpx2.MockTransport(self.server.respond)
        self.client = OpenAI(
            api_key="test-only",
            base_url="https://offline.example/v1",
            http_client=httpx2.Client(transport=transport),
            max_retries=0,
        )
        self.addCleanup(self.client.close)
        self.original = Document("42.md", "42", "Apps", b"First version")
        self.revised = Document("42.md", "42", "Apps", b"Revised")
        self.other = Document("43.md", "43", "Apps", b"Another guide")

    def sync(self, documents, dry_run=False):
        output = io.StringIO()
        with redirect_stdout(output):
            sync_articles(self.client, "vs_test", documents, dry_run=dry_run)
        return output.getvalue()

    def test_only_uploads_changes_and_rerun_is_read_only(self):
        self.sync([self.original, self.other])
        new = Document("44.md", "44", "Apps", b"New guide")
        documents = [self.revised, self.other, new]
        self.server.requests.clear()

        preview = self.sync(documents, dry_run=True)
        self.assertIn("added=1 updated=1 skipped=1", preview)
        self.assertTrue(all(method == "GET" for method, path in self.server.requests))

        result = self.sync(documents)
        self.assertIn("added=1 updated=1 skipped=1", result)
        self.assertEqual(self.server.requests.count(("POST", "files")), 2)
        self.assertNotIn("file-1", self.files)
        self.assertIn("file-1", self.server.files)  # Shared with vv-default.
        self.assertIn("file-2", self.files)
        self.assertEqual(len(self.files), 3)
        for file in self.files.values():
            self.assertEqual(file["chunking_strategy"], STATIC.settings())

        self.server.requests.clear()
        self.assertIn("added=0 updated=0 skipped=3", self.sync(documents))
        self.assertEqual(self.server.requests, [
            ("GET", "vector_stores/vs_test"),
            ("GET", "vector_stores/vs_test/files"),
        ])

    def test_missing_article_is_kept_and_warned_about(self):
        self.sync([self.original, self.other])
        result = self.sync([self.revised])
        self.assertIn("WARNING: Article 43", result)
        self.assertIn("added=0 updated=1 skipped=0", result)
        self.assertEqual(self.files["file-2"]["attributes"], self.other.attributes())

    def test_failed_replacement_keeps_original_and_reuses_upload_on_rerun(self):
        self.sync([self.original])
        self.server.fail_next_file = True
        with self.assertRaisesRegex(RuntimeError, "failed"):
            self.sync([self.revised])
        self.assertEqual(self.files["file-1"]["attributes"], self.original.attributes())
        self.sync([self.revised])
        self.assertEqual(len(self.server.files), 2)
        self.assertEqual(list(self.files), ["file-2"])
        self.assertEqual(self.files["file-2"]["attributes"], self.revised.attributes())

    def test_lost_upload_response_does_not_duplicate_file(self):
        self.server.lose_upload_response = True
        self.sync([self.original])
        self.sleep.assert_called_once_with(1)
        self.assertEqual(self.server.requests.count(("GET", "files")), 2)
        self.assertEqual(self.server.requests.count(("POST", "files")), 1)
        self.assertEqual(list(self.files), ["file-1"])

    def test_unmatched_filename_stops_before_writing(self):
        self.sync([self.original])
        self.files["file-1"]["attributes"] = {}
        self.server.requests.clear()
        with self.assertRaisesRegex(RuntimeError, "metadata"):
            self.sync([self.revised])
        self.assertTrue(all(method == "GET" for method, path in self.server.requests))

    def test_missing_attributes_are_previewed_and_repaired_without_upload(self):
        self.sync([self.original])
        self.files["file-1"]["attributes"] = None
        self.server.requests.clear()
        self.assertIn("Would restore metadata", self.sync([self.original], dry_run=True))
        self.assertTrue(all(method == "GET" for method, path in self.server.requests))
        self.assertIsNone(self.files["file-1"]["attributes"])

        self.server.lose_response = ("POST", "vector_stores/vs_test/files/file-1")
        self.assertIn("skipped=1", self.sync([self.original]))
        self.sync([self.original])
        self.assertEqual(self.server.metadata_updates, 1)
        self.assertEqual(self.files["file-1"]["attributes"], self.original.attributes())
        self.assertNotIn(("POST", "files"), self.server.requests)

    def test_failed_upload_rechecks_files_before_repeating_post(self):
        self.server.errors[("POST", "files")] = [503, 429]
        self.sync([self.original])
        self.assertEqual(self.sleep.call_args_list, [call(1), call(2)])
        file_requests = [method for method, path in self.server.requests if path == "files"]
        self.assertEqual(file_requests, ["GET", "POST", "GET", "POST", "GET", "POST"])

    def test_partial_metadata_is_repaired_only_when_remaining_fields_match(self):
        self.sync([self.original])
        original = self.files["file-1"]
        del original["attributes"]["section"]
        self.server.interrupt_metadata = True
        self.sync([self.original])
        self.assertEqual(original["attributes"], self.original.attributes())
        original["attributes"] = {"article_id": "999"}
        with self.assertRaisesRegex(RuntimeError, "Conflicting metadata"):
            self.sync([self.original])
        self.assertEqual(self.server.metadata_updates, 1)
        self.assertEqual(len(self.server.files), 1)

    def test_failed_recovery_read_never_repeats_upload(self):
        self.server.lose_upload_response = True
        with patch("src.sync.store.find_uploaded_files", side_effect=TimeoutError):
            with self.assertRaisesRegex(RuntimeError, "TimeoutError"):
                self.sync([self.original])
        self.assertEqual(self.server.requests.count(("POST", "files")), 1)
        self.sync([self.original])
        self.assertEqual(self.server.requests.count(("POST", "files")), 1)

    def test_lost_attachment_and_poll_failure_do_not_repeat_post(self):
        attach = ("POST", "vector_stores/vs_test/files")
        poll = ("GET", "vector_stores/vs_test/files/file-1")
        self.server.lose_response = attach
        self.server.errors[poll] = [502, 504]
        self.sync([self.original])
        self.assertEqual(self.server.requests.count(attach), 1)
        self.assertEqual(self.server.requests.count(poll), 3)
        self.assertEqual(self.sleep.call_args_list, [call(1), call(1), call(2)])

    def test_lost_detach_response_does_not_repeat_delete(self):
        self.sync([self.original])
        detach = ("DELETE", "vector_stores/vs_test/files/file-1")
        self.server.lose_response = detach
        self.sync([self.revised])
        self.assertEqual(self.server.requests.count(detach), 1)
        self.assertEqual(list(self.files), ["file-2"])
        self.assertIn("file-1", self.server.files)

    def test_authentication_failure_is_immediate(self):
        self.server.errors[("GET", "vector_stores/vs_test")] = [401]
        with self.assertRaises(AuthenticationError):
            self.sync([self.original])
        self.sleep.assert_not_called()
        self.assertEqual(len(self.server.requests), 1)

    def test_failed_article_keeps_old_version_and_other_articles_finish(self):
        originals = [Document(f"{n}.md", str(n), "Apps", b"old") for n in (1, 2, 3)]
        revisions = [Document(f"{n}.md", str(n), "Apps", b"new") for n in (1, 2, 3)]
        self.sync(originals)
        self.server.fail_article = "2"
        output = io.StringIO()
        with redirect_stdout(output), self.assertRaisesRegex(RuntimeError, "Article 2"):
            sync_articles(self.client, "vs_test", revisions, dry_run=False)
        self.assertIn("added=0 updated=2 skipped=0 failed=1", output.getvalue())
        self.assertNotIn("file-1", self.files)
        self.assertNotIn("file-3", self.files)
        self.assertEqual(self.files["file-2"]["attributes"], originals[1].attributes())
        self.assertEqual(self.files["file-4"]["attributes"], revisions[0].attributes())
        self.assertEqual(self.files["file-6"]["attributes"], revisions[2].attributes())
        self.server.fail_article = None
        self.assertIn("updated=1 skipped=2 failed=0", self.sync(revisions))
        self.assertEqual(len(self.server.files), 6)

    def test_wrong_chunk_settings_never_detach_original(self):
        self.sync([self.original])
        self.server.ignore_strategy = True
        with self.assertRaisesRegex(RuntimeError, "800/400"):
            self.sync([self.revised])
        self.assertIn("file-1", self.files)

    def test_interrupted_cleanup_resumes_without_uploading(self):
        self.sync([self.original])
        with patch.object(self.client.vector_stores.files, "delete", side_effect=TimeoutError):
            with self.assertRaisesRegex(RuntimeError, "TimeoutError"):
                self.sync([self.revised])
        self.assertEqual(len(self.files), 2)
        self.sync([self.revised], dry_run=True)
        self.assertEqual(len(self.files), 2)
        self.sync([self.revised])
        self.assertEqual(list(self.files), ["file-2"])
        self.assertEqual(len(self.server.files), 2)

    def test_empty_crawl_and_wrong_store_cannot_write(self):
        with self.assertRaises(ValueError):
            self.sync([])
        self.assertEqual(self.server.requests, [])
        self.server.store["name"] = "vv-default"
        with self.assertRaisesRegex(RuntimeError, "vv-static"):
            self.sync([self.original])
        self.assertEqual(self.server.requests, [("GET", "vector_stores/vs_test")])

    def test_cli_exit_is_nonzero_after_retries_without_printing_response_body(self):
        self.server.errors[("POST", "files")] = [503] * 4
        output = io.StringIO()
        with (
            patch("sys.argv", ["main.py"]),
            patch.dict(os.environ, {"OPENAI_API_KEY": "test-only", "VECTOR_STORE_ID": "vs_test"}),
            patch("main.load_dotenv"),
            patch("main.collect_documents", return_value=[self.original]),
            patch("main.OpenAI", return_value=self.client) as sdk,
            redirect_stdout(output),
            self.assertRaises(SystemExit) as exit_error,
        ):
            main()
        sdk.assert_called_once_with(max_retries=0, timeout=60.0)
        self.assertNotEqual(exit_error.exception.code, 0)
        self.assertIn("Article 42: HTTP 503", output.getvalue())
        self.assertNotIn("sensitive response", output.getvalue() + str(exit_error.exception))
        self.assertEqual(self.sleep.call_args_list, [call(1), call(2), call(4)])


class CrawlTests(unittest.TestCase):
    def setUp(self):
        self.article = {
            "id": 42, "title": "Demo", "html_url": "https://example.com", "body": "<p>Hello.</p>"
        }

    def client_for_pages(self, pages):
        def respond(request):
            articles = pages.pop(0)
            if articles is None:
                return httpx.Response(503)
            return httpx.Response(200, json={"articles": articles, "meta": {"has_more": False}})

        return httpx.Client(transport=httpx.MockTransport(respond))

    def test_export_writes_exact_document_bytes_without_openai(self):
        pages = [[self.article], [], []]
        with tempfile.TemporaryDirectory() as directory, chdir(directory):
            with (
                patch("sys.argv", ["main.py", "--export"]),
                patch("main.httpx") as zendesk,
                patch("main.OpenAI") as openai,
                redirect_stdout(io.StringIO()),
            ):
                zendesk.Client.return_value = self.client_for_pages(pages)
                main()
            openai.assert_not_called()
            with self.client_for_pages([[self.article], [], []]) as client:
                document = collect_documents(client)[0]
            self.assertEqual(Path("articles/42.md").read_bytes(), document.content)
            self.assertIn(b"Section: YouTube & Other Video Platforms\n\nHello.", document.content)

    def test_default_command_syncs_in_memory_and_dry_run_only_reads(self):
        server = SyncServer()
        config = {"OPENAI_API_KEY": "test-only", "VECTOR_STORE_ID": "vs_test"}
        with tempfile.TemporaryDirectory() as directory, chdir(directory):
            for arguments in (["--dry-run"], []):
                client = OpenAI(
                    api_key="test-only",
                    base_url="https://offline.example/v1",
                    http_client=httpx2.Client(transport=httpx2.MockTransport(server.respond)),
                    max_retries=0,
                )
                pages = [[self.article], [], []]
                with (
                    patch("sys.argv", ["main.py", *arguments]),
                    patch.dict(os.environ, config),
                    patch("main.load_dotenv"),
                    patch("main.httpx") as zendesk,
                    patch("main.OpenAI", return_value=client),
                    redirect_stdout(io.StringIO()),
                ):
                    zendesk.Client.return_value = self.client_for_pages(pages)
                    main()
                self.assertEqual(list(Path.cwd().iterdir()), [])
                if arguments:
                    self.assertTrue(all(method == "GET" for method, path in server.requests))
            self.assertEqual(len(server.attachments["vs_test"]), 1)

    @patch("src.retry.time.sleep")
    def test_rejects_empty_duplicate_and_incomplete_crawls(self, sleep):
        for pages, error in [
            ([[], [], []], ValueError),
            ([[self.article], [self.article], []], ValueError),
            ([[self.article], [], None, None, None, None], httpx.HTTPStatusError),
        ]:
            with self.subTest(pages=pages), self.client_for_pages(pages) as client:
                with self.assertRaises(error):
                    collect_documents(client)


if __name__ == "__main__":
    unittest.main()
