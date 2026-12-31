"""Test the cleanup boundary with the real SDK and simulated HTTP responses."""

import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import httpx2
from openai import OpenAI

from integration_test import NEW_ID, TEST_STORE, YOUTUBE_ID, cleanup, run_integration, verify_snapshot
from src.indexing.upload_state import Document
from tests.test_upload import FakeOpenAI


class IntegrationServer(FakeOpenAI):
    def __init__(self, documents):
        super().__init__()
        self.fail_article = None
        self.share_new_file = False
        self.deletions = []
        for name in ("vv-static", "vv-default", "vv-hybrid"):
            self.stores[name] = {"name": name, "id": name, "status": "completed"}
            self.attachments[name] = {}
        for index, doc in enumerate(documents, start=1):
            file_id = f"file-{index}"
            self.files[file_id] = {"id": file_id, "filename": doc.remote_name}
            self.attachments["vv-static"][file_id] = {"id": file_id}
            self.attachments["vv-default"][file_id] = {"id": file_id}

    def respond(self, request):
        path = request.url.path.removeprefix("/v1/")
        method = request.method
        if path.startswith("vector_stores/") and path.count("/") == 1:
            store_id = path.split("/")[1]
            if method == "GET":
                return httpx2.Response(200, json=self.stores[store_id])
            if method == "DELETE":
                self.deletions.append(store_id)
                del self.stores[store_id]
                del self.attachments[store_id]
                return httpx2.Response(200, json={"id": store_id, "deleted": True})
        if path.startswith("files/"):
            file_id = path.split("/")[1]
            if method == "GET":
                return httpx2.Response(200, json=self.files[file_id])
            if method == "DELETE":
                self.deletions.append(file_id)
                del self.files[file_id]
                return httpx2.Response(200, json={"id": file_id, "deleted": True})
        if path == f"vector_stores/{TEST_STORE}/files" and method == "POST":
            body = json.loads(request.read())
            file_id = body["file_id"]
            article_id = body["attributes"]["article_id"]
            if self.share_new_file and article_id == NEW_ID:
                self.attachments["vv-default"][file_id] = {"id": file_id}
            if self.fail_article == article_id and file_id not in self.attachments["vv-static"]:
                self.fail_next_file = True
            self.create_batch(TEST_STORE, [body])
            return httpx2.Response(200, json=self.attachments[TEST_STORE][file_id])
        return super().respond(request)


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.docs = [
            Document(f"{key}.md", key, section, b"original")
            for key, section in [(YOUTUBE_ID, "Video"), ("2", "Google Apps"), ("3", "Microsoft Apps")]
        ]
        self.server = IntegrationServer(self.docs)
        self.client = self.enterContext(OpenAI(
            api_key="test-only", base_url="https://offline.example/v1", max_retries=0,
            http_client=httpx2.Client(transport=httpx2.MockTransport(self.server.respond)),
        ))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.originals = dict(self.server.files)

    def run_cases(self):
        return run_integration(self.client, "vv-static", self.docs)

    def test_five_cases_and_cleanup(self):
        rows, file_count, store_count = self.run_cases()
        self.assertEqual((file_count, store_count), (3, 3))
        self.assertEqual([size for name, counts, size in rows], [3, 3, 4, 4, 4])
        self.assertEqual(rows[-1][1]["missing"], 1)
        self.assertEqual(self.server.deletions, [TEST_STORE, "file-4", "file-5"])
        self.assertEqual(self.server.files, self.originals)

    def test_cleanup_after_new_article_fails_to_index(self):
        self.server.fail_article = NEW_ID
        with self.assertRaisesRegex(RuntimeError, "failed"):
            self.run_cases()
        self.assertEqual(self.server.deletions, [TEST_STORE, "file-4"])
        self.assertEqual(self.server.files, self.originals)

    def test_cleanup_after_youtube_update_fails_to_index(self):
        self.server.fail_article = YOUTUBE_ID
        with self.assertRaisesRegex(RuntimeError, "failed"):
            self.run_cases()
        self.assertEqual(self.server.deletions, [TEST_STORE, "file-4", "file-5"])
        self.assertEqual(self.server.files, self.originals)

    def test_file_shared_during_test_is_retained(self):
        self.server.share_new_file = True
        with self.assertRaisesRegex(RuntimeError, "Protected file"):
            self.run_cases()
        self.assertIn("file-4", self.server.files)
        self.assertEqual(self.server.deletions, [TEST_STORE, "file-5"])

    def test_changed_baseline_never_creates_any_resources(self):
        self.docs.pop()
        with self.assertRaisesRegex(RuntimeError, "differs"):
            self.run_cases()
        self.assertNotIn(TEST_STORE, self.server.stores)
        self.assertEqual(self.server.deletions, [])

    def test_keyboard_interrupt_after_upload_still_cleans_up(self):
        attach = self.client.vector_stores.files.create

        def interrupt_new_article(**kwargs):
            if kwargs["attributes"]["article_id"] == NEW_ID:
                raise KeyboardInterrupt
            return attach(**kwargs)

        with patch.object(self.client.vector_stores.files, "create", side_effect=interrupt_new_article):
            with self.assertRaises(KeyboardInterrupt):
                self.run_cases()
        self.assertEqual(self.server.deletions, [TEST_STORE, "file-4"])
        self.assertEqual(self.server.files, self.originals)

    def test_original_id_cannot_be_deleted_even_if_listed_as_created(self):
        store = self.client.vector_stores.create(name=TEST_STORE, metadata={"run_id": "one"})
        # Simulate a previously uploaded file that is no longer attached anywhere.
        for files in self.server.attachments.values():
            files.pop("file-1", None)
        created = {"file-1": self.originals["file-1"]["filename"]}
        with self.assertRaisesRegex(RuntimeError, "Protected file"):
            cleanup(self.client, store.id, "one", self.originals, created)
        self.assertEqual(self.server.deletions, [TEST_STORE])
        self.assertEqual(self.server.files, self.originals)

    def test_another_runs_store_cannot_be_deleted(self):
        store = self.client.vector_stores.create(name=TEST_STORE, metadata={"run_id": "one"})
        with self.assertRaisesRegex(RuntimeError, "ownership"):
            cleanup(self.client, store.id, "two", self.originals, {})
        self.assertEqual(self.server.deletions, [])
        self.assertIn(store.id, self.server.stores)

    @patch("integration_test.time.sleep")
    def test_delayed_detach_repeats_only_the_read(self, sleep):
        with patch("integration_test.read_attachments", side_effect=[{"old": None}, {}]) as read:
            self.assertEqual(verify_snapshot(self.client, TEST_STORE, {}), 0)
        self.assertEqual(read.call_count, 2)
        sleep.assert_called_once_with(2)
        self.assertFalse(self.server.deletions)

    @patch("integration_test.time.sleep")
    def test_persistent_extra_file_still_fails(self, sleep):
        with patch("integration_test.read_attachments", return_value={"old": None}):
            with self.assertRaisesRegex(RuntimeError, "did not settle"):
                verify_snapshot(self.client, TEST_STORE, {})
        self.assertEqual(sleep.call_count, 5)
