"""Run the real synchronous SDK against a small, in-memory HTTP server stub."""

import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx2
from openai import APIConnectionError, OpenAI

from src.chunking.chunker import count_tokens
from src.indexing.upload_state import Document, UploadState
from upload import load_documents, upload_benchmark


class FakeOpenAI:
    def __init__(self):
        self.stores = {}
        self.files = {}
        self.attachments = {}
        self.batches = {}
        self.fail_next_file = False
        self.lose_upload_response = False
        self.lose_batch_response = False
        self.ignore_strategy = False
        self.interrupt_metadata = False
        self.metadata_updates = 0
        self.failed_queries = 0
        self.second_page_reads = 0

    def respond(self, request):
        path = request.url.path.removeprefix("/v1/")
        method = request.method

        if path == "files" and method == "POST":
            match = re.search(b'filename="([^"]+)"', request.read())
            file_id = f"file-{len(self.files) + 1}"
            self.files[file_id] = {"id": file_id, "filename": match.group(1).decode()}
            if self.lose_upload_response:
                self.lose_upload_response = False
                raise httpx2.ReadTimeout("Lost response after upload", request=request)
            return httpx2.Response(200, json=self.files[file_id])

        if path == "vector_stores" and method == "POST":
            store = json.loads(request.read())
            store_id = store["name"]
            store.update(id=store_id, status="completed")
            self.stores[store_id] = store
            self.attachments[store_id] = {}
            return httpx2.Response(200, json=store)

        if path == "files" and method == "GET":
            return self.page(self.files.values())
        if path == "vector_stores" and method == "GET":
            return self.page(self.stores.values())

        if not path.startswith("vector_stores/"):
            raise AssertionError(f"Unexpected request: {method} {path}")

        _, store_id, route = path.split("/", 2)
        files = self.attachments[store_id]
        if route == "files" and method == "GET":
            limit = int(request.url.params.get("limit", 100))
            after = request.url.params.get("after")
            start = 0
            if after:
                self.second_page_reads += 1
                start = list(files).index(after) + 1
            end = start + limit
            return self.page(list(files.values())[start:end], has_more=end < len(files))
        if route.startswith("files/") and method == "GET":
            file_id = route.split("/")[1]
            return httpx2.Response(200, json=files[file_id])
        if route.startswith("files/") and method == "POST":
            if self.interrupt_metadata:
                self.interrupt_metadata = False
                raise httpx2.ReadTimeout("Metadata update interrupted", request=request)
            file_id = route.split("/")[1]
            files[file_id]["attributes"] = json.loads(request.read())["attributes"]
            self.metadata_updates += 1
            return httpx2.Response(200, json=files[file_id])
        if route.startswith("files/") and method == "DELETE":
            file_id = route.split("/")[1]
            del files[file_id]
            return httpx2.Response(200, json={"id": file_id, "deleted": True})
        if route == "file_batches" and method == "POST":
            body = json.loads(request.read())
            if "file_ids" in body:
                if "files" in body:
                    raise AssertionError("The two batch formats are mutually exclusive")
                items = []
                for file_id in body["file_ids"]:
                    items.append({
                        "file_id": file_id,
                        "attributes": {},
                        "chunking_strategy": body["chunking_strategy"],
                    })
            else:
                items = body["files"]
                # Simulate the service ignoring per-file overrides.
                for item in items:
                    item["chunking_strategy"] = {"type": "auto"}
            batch = self.create_batch(store_id, items)
            return httpx2.Response(200, json=batch)

        if route.endswith("/files") and request.url.params.get("filter") == "failed":
            self.failed_queries += 1
            return self.page(file for file in files.values() if file["status"] == "failed")
        if route.startswith("file_batches/") and method == "GET":
            if self.lose_batch_response:
                self.lose_batch_response = False
                raise httpx2.ReadTimeout("Polling interrupted", request=request)
            return httpx2.Response(200, json=self.batches[route.split("/")[1]])

        raise AssertionError(f"Unexpected request: {method} {path}")

    def page(self, items, has_more=False):
        return httpx2.Response(200, json={"object": "list", "data": list(items), "has_more": has_more})

    def create_batch(self, store_id, items):
        failed = 0
        for item in items:
            file_id = item["file_id"]
            settings = item["chunking_strategy"]
            if settings["type"] == "auto" or self.ignore_strategy:
                settings = {
                    "type": "static",
                    "static": {"max_chunk_size_tokens": 800, "chunk_overlap_tokens": 400},
                }

            file = {
                "id": file_id,
                "status": "completed",
                "chunking_strategy": settings,
                "attributes": item["attributes"],
            }
            if self.fail_next_file:
                self.fail_next_file = False
                failed += 1
                file["status"] = "failed"
                file["last_error"] = {"code": "server_error", "message": "Indexing failed"}

            self.attachments[store_id][file_id] = file

        batch_id = f"batch-{len(self.batches) + 1}"
        batch = {
            "id": batch_id,
            "status": "completed",
            "file_counts": {
                "total": len(items),
                "completed": len(items) - failed,
                "failed": failed,
                "cancelled": 0,
                "in_progress": 0,
            },
        }
        self.batches[batch_id] = batch
        return batch


class UploadTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.state_path = Path(directory.name) / "state" / "upload_manifest.json"
        self.server = FakeOpenAI()
        transport = httpx2.MockTransport(self.server.respond)
        self.client = OpenAI(
            api_key="test-only",
            base_url="https://offline.example/v1",
            http_client=httpx2.Client(transport=transport),
            max_retries=0,
        )
        self.addCleanup(self.client.close)
        self.articles = [Document("42.md", "42", "Apps", b"First version")]
        self.chunks = [
            Document("42-001.md", "42", "Apps", b"Part one", 1),
            Document("42-002.md", "42", "Apps", b"Part two", 2),
        ]

    def sync(self):
        with patch("builtins.print"):
            upload_benchmark(self.client, self.articles, self.chunks, self.state_path)

    def test_upload_reads_the_same_section_as_chunker_after_blank_lines(self):
        root = self.state_path.parent.parent
        articles = root / "articles"
        chunks = root / "chunks"
        articles.mkdir()
        chunks.mkdir()
        markdown = "# Guide\n\nArticle URL: https://example.com\n\nSection: Apps\n\nBody"
        (articles / "42.md").write_text("\n\n" + markdown, encoding="utf-8")
        (chunks / "42-001.md").write_bytes(markdown.encode("utf-8"))
        manifest = [{"article_id": "42", "filename": "42-001.md", "tokens": count_tokens(markdown)}]
        (chunks / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        originals, fragments = load_documents(root)
        self.assertEqual(originals[0].section, "Apps")
        self.assertEqual(fragments[0].section, "Apps")

    def test_default_restores_missing_attributes_without_reindexing(self):
        self.sync()
        file = self.server.attachments["vv-default"]["file-1"]
        for missing in (None, {}):
            with self.subTest(missing=missing):
                file["attributes"] = missing
                updates_before = self.server.metadata_updates
                self.sync()
                self.sync()
                self.assertEqual(file["attributes"], self.articles[0].attributes())
                self.assertEqual(self.server.metadata_updates, updates_before + 1)
                self.assertEqual(len(self.server.batches), 3)

    def test_manifest_rebuild_saves_all_three_stores_once(self):
        self.sync()
        self.state_path.unlink()
        original_save = UploadState.save
        with patch.object(UploadState, "save", autospec=True, side_effect=original_save) as save:
            self.sync()
            save.assert_called_once()
        restored = UploadState(self.state_path)
        self.assertEqual(len(restored.files), 3)
        self.assertEqual(len(restored.stores), 3)

    def test_checkpoint_keeps_first_upload_when_second_fails(self):
        create_file = self.client.files.create
        calls = 0

        def interrupt_second_upload(**kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise TimeoutError("Second upload interrupted")
            return create_file(**kwargs)

        with patch.object(self.client.files, "create", side_effect=interrupt_second_upload):
            with self.assertRaises(TimeoutError):
                self.sync()

        checkpoint = UploadState(self.state_path)
        self.assertEqual(checkpoint.files["42.md"]["file_id"], "file-1")
        self.sync()
        self.assertEqual(len(self.server.files), 3)

    def test_article_changes_before_interrupted_metadata_write_resumes(self):
        self.server.interrupt_metadata = True
        with self.assertRaises(APIConnectionError):
            self.sync()
        static = self.server.attachments["vv-static"]
        self.assertFalse(static["file-1"]["attributes"])

        self.articles = [Document("42.md", "42", "Apps", b"Second version")]
        self.sync()

        self.assertEqual(set(static), {"file-4"})
        self.assertEqual(static["file-4"]["attributes"], self.articles[0].attributes())
        self.assertIn("file-1", self.server.files)
        self.assertFalse(UploadState(self.state_path).pending_attributes)

    def test_unknown_attachment_is_not_detached_without_proof(self):
        self.sync()
        static = self.server.attachments["vv-static"]
        static["unknown"] = {"id": "unknown", "status": "completed", "attributes": {}}
        state = UploadState(self.state_path)
        state.pending_attributes["vv-hybrid"] = {"unknown": self.chunks[0].attributes()}
        state.save()

        with self.assertRaisesRegex(RuntimeError, "unexpected file unknown"):
            self.sync()
        self.assertIn("unknown", static)

    def test_shares_original_and_rebuilds_missing_manifest_without_writes(self):
        self.sync()
        stores = self.server.attachments
        self.assertEqual(set(stores["vv-default"]), set(stores["vv-static"]))
        self.assertEqual(len(stores["vv-hybrid"]), 2)
        self.assertEqual(stores["vv-hybrid"]["file-2"]["attributes"]["chunk_index"], 1)
        self.assertEqual(stores["vv-static"]["file-1"]["attributes"]["section"], "Apps")
        self.state_path.unlink()
        self.sync()
        state = json.loads(self.state_path.read_text())
        self.assertEqual(state["files"]["42.md"]["file_id"], "file-1")
        self.assertEqual(len(self.server.files), 3)
        self.assertEqual(len(self.server.batches), 3)

    def test_lost_upload_response_reuses_remote_name(self):
        self.server.lose_upload_response = True
        with self.assertRaises(APIConnectionError):
            self.sync()
        self.sync()
        self.assertEqual(len(self.server.files), 3)

    def test_pagination_and_identical_chunk_text_keep_distinct_ids(self):
        self.chunks = []
        for number in range(1, 102):
            filename = f"42-{number:03d}.md"
            self.chunks.append(Document(filename, "42", "Apps", b"Repeated text", number))
        self.sync()
        self.state_path.unlink()
        self.sync()
        self.assertEqual(self.server.second_page_reads, 2)
        self.assertEqual(len(self.server.attachments["vv-hybrid"]), 101)
        self.assertEqual(len(self.server.batches), 3)

    def test_unrelated_store_does_not_get_modified(self):
        self.server.stores["other"] = {
            "id": "other", "name": "vv-hybrid", "status": "completed", "metadata": {}
        }
        with self.assertRaisesRegex(RuntimeError, "unrelated store"):
            self.sync()
        self.assertEqual(len(self.server.stores), 1)
        self.assertFalse(self.server.files)

    def test_interrupted_poll_resumes_saved_batch(self):
        self.server.lose_batch_response = True
        with self.assertRaises(APIConnectionError):
            self.sync()
        state = json.loads(self.state_path.read_text())
        self.assertEqual(len(state["files"]), 3)
        self.assertTrue(state["batches"])
        self.sync()
        self.assertEqual(len(self.server.batches), 3)

    def test_failed_file_in_completed_batch_keeps_old_version_until_retry(self):
        self.sync()
        self.chunks = [Document("42-001.md", "42", "Apps", b"New single chunk", 1)]
        self.server.fail_next_file = True
        with self.assertRaisesRegex(RuntimeError, "expected 1 files"):
            self.sync()
        self.assertEqual(self.server.failed_queries, 1)
        hybrid = self.server.attachments["vv-hybrid"]
        self.assertEqual(hybrid["file-2"]["status"], "completed")
        self.assertEqual(hybrid["file-3"]["status"], "completed")
        self.sync()
        self.assertEqual(set(hybrid), {"file-4"})
        self.assertEqual(len(self.server.files), 4)

    def test_detects_ignored_custom_chunk_settings(self):
        self.server.ignore_strategy = True
        with self.assertRaisesRegex(RuntimeError, "expected 900/100"):
            self.sync()

    def test_repairs_wrong_static_strategy_without_touching_shared_original(self):
        self.sync()
        stores = self.server.attachments
        original = stores["vv-default"]["file-1"]
        stores["vv-static"]["file-1"]["chunking_strategy"] = original["chunking_strategy"]
        self.sync()
        self.assertEqual(len(self.server.batches), 4)
        self.assertEqual(len(self.server.files), 3)
        self.assertIs(stores["vv-default"]["file-1"], original)
        self.assertEqual(original["chunking_strategy"]["static"]["max_chunk_size_tokens"], 800)
        repaired = stores["vv-static"]["file-1"]
        self.assertEqual(repaired["chunking_strategy"]["static"]["max_chunk_size_tokens"], 900)
        self.assertEqual(repaired["chunking_strategy"]["static"]["chunk_overlap_tokens"], 100)
        self.assertEqual(repaired["attributes"], original["attributes"])
        self.sync()
        self.assertEqual(len(self.server.batches), 4)

    def test_interrupted_attribute_update_resumes_without_reindexing(self):
        self.server.interrupt_metadata = True
        with self.assertRaises(APIConnectionError):
            self.sync()
        self.assertFalse(self.server.attachments["vv-static"]["file-1"]["attributes"])
        self.sync()
        self.assertEqual(len(self.server.batches), 3)
        self.assertEqual(len(self.server.files), 3)
        self.assertEqual(self.server.attachments["vv-static"]["file-1"]["attributes"]["article_id"], "42")

    def test_changed_article_is_uploaded_only_once_for_both_stores(self):
        self.sync()
        self.articles = [Document("42.md", "42", "Apps", b"Second version")]
        self.sync()
        self.assertEqual(len(self.server.files), 4)
        for name in ["vv-default", "vv-static"]:
            self.assertEqual(set(self.server.attachments[name]), {"file-4"})
