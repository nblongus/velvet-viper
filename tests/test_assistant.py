"""Exercise the Responses SDK without credentials or a network connection."""

import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import httpx2
from openai import OpenAI

from chat import SAMPLE_QUESTION, main
from src.chatbot.assistant import SYSTEM_PROMPT, ask_question, format_answer, get_store_id


class AssistantTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.requests = []
        self.search = {
            "type": "file_search_call",
            "id": "fs_1",
            "status": "completed",
            "queries": ["add a YouTube video"],
            "results": [{
                "file_id": "file-1",
                "filename": "vv-42-001.md",
                "attributes": {"article_id": "42", "chunk_index": 1},
                "score": 0.95,
                "text": "Open Apps and select YouTube.",
            }],
        }
        self.message = {
            "type": "message",
            "id": "msg_1",
            "status": "completed",
            "role": "assistant",
            "content": [{
                "type": "output_text",
                "text": "Select YouTube in Apps.",
                "annotations": [{
                    "type": "file_citation",
                    "file_id": "file-1",
                    "filename": "vv-42-001.md",
                    "index": 23,
                }],
            }],
        }
        self.output = [self.search, self.message]
        transport = httpx2.MockTransport(self.respond)
        self.client = OpenAI(
            api_key="offline-test",
            base_url="https://offline.example/v1",
            http_client=httpx2.Client(transport=transport),
            max_retries=0,
        )
        self.addCleanup(self.client.close)

    def respond(self, request):
        self.assertEqual(request.url.path, "/v1/responses")
        self.requests.append(json.loads(request.read()))
        return httpx2.Response(200, json={
            "id": "resp_1",
            "object": "response",
            "status": "completed",
            "model": "gpt-6-luna",
            "output": self.output,
            "usage": {"input_tokens": 300, "output_tokens": 40, "total_tokens": 340},
        })

    def test_one_request_returns_answer_and_evidence_for_selected_store(self):
        result = ask_question(self.client, SAMPLE_QUESTION, "vs_hybrid")
        self.assertEqual(len(self.requests), 1)
        request = self.requests[0]
        self.assertEqual(request["model"], "gpt-6-luna")
        self.assertEqual(request["instructions"], SYSTEM_PROMPT)
        self.assertEqual(request["input"], "How do I add a YouTube video?")
        self.assertEqual(request["tools"], [{
            "type": "file_search", "vector_store_ids": ["vs_hybrid"], "max_num_results": 5,
        }])
        self.assertEqual(request["tool_choice"], "required")
        self.assertEqual(request["max_tool_calls"], 1)
        self.assertEqual(request["include"], ["file_search_call.results"])
        self.assertFalse(request["store"])
        self.assertEqual(result["queries"], self.search["queries"])
        self.assertEqual(result["results"][0]["attributes"]["article_id"], "42")
        self.assertEqual(result["results"][0]["score"], 0.95)
        self.assertEqual(result["cited_file_ids"], ["file-1"])
        self.assertEqual(result["usage"]["total_tokens"], 340)
        self.assertEqual(result["answer"], "Select YouTube in Apps.")

    def test_display_deduplicates_chunks_and_ignores_uncited_results(self):
        url = "https://support.optisigns.com/hc/en-us/articles/42-Video"
        (self.folder / "42.md").write_text(f"# Video\n\nArticle URL: {url}\n", encoding="utf-8")
        result = ask_question(self.client, SAMPLE_QUESTION, "vs_hybrid")
        result["results"].append({"file_id": "file-2", "attributes": {"article_id": "42"}})
        result["results"].append({"file_id": "file-3", "attributes": {"article_id": "73"}})
        result["cited_file_ids"].append("file-2")
        text = format_answer(result, self.folder)
        self.assertEqual(text, f"Select YouTube in Apps.\n\nArticle URL: {url}")
        self.assertEqual(result["answer"], "Select YouTube in Apps.")

    def test_source_labels_and_bare_links_render_once_per_article(self):
        result = ask_question(self.client, SAMPLE_QUESTION, "vs_default")
        url = "https://support.optisigns.com/hc/en-us/articles/42"
        canonical = url + "-Guide"
        (self.folder / "42.md").write_text(f"Article URL: {canonical}", encoding="utf-8")
        for source in (
            f"Article: {url}",
            f"**Article URL:** {canonical}",
            f"Setup details: [Guide]({url})",
            f"Article URLs:\n{canonical}\n{url}#Setup",
        ):
            with self.subTest(source=source):
                original = "Click Save.\n\n" + source
                result["answer"] = original
                displayed = format_answer(result, self.folder)
                self.assertEqual(displayed, f"Click Save.\n\nArticle URL: {canonical}")
                self.assertEqual(result["answer"], original)

    def test_inline_links_keep_the_sentence_and_unrelated_links(self):
        result = ask_question(self.client, SAMPLE_QUESTION, "vs_static")
        base = "https://support.optisigns.com/hc/en-us/articles/"
        result["results"].append({"file_id": "file-2", "attributes": {"article_id": "73"}})
        result["answer"] = (
            f"Setup guides: [Sites]({base}42-Sites) and [News]({base}73-News).\n"
            f"See {base}42#Setup. Open [the portal](https://app.optisigns.com/)."
        )
        displayed = format_answer(result, self.folder)
        self.assertIn("Setup guides: Sites and News.", displayed)
        self.assertIn("See [1]. Open [the portal](https://app.optisigns.com/).", displayed)
        self.assertEqual(displayed.count(base + "42"), 1)
        self.assertEqual(displayed.count(base + "73"), 1)

    def test_empty_search_does_not_display_a_fabricated_answer(self):
        self.search["results"] = []
        result = ask_question(self.client, "Unrelated question", "vs_static")
        self.assertIn("couldn't find", format_answer(result, self.folder))

    def test_only_displays_three_matching_article_urls(self):
        result = ask_question(self.client, SAMPLE_QUESTION, "vs_static")
        base = "https://support.optisigns.com/hc/en-us/articles/"
        result["cited_file_ids"] = []
        result["results"] = []
        for article_id in ["21", "22", "23", "24"]:
            result["results"].append({"attributes": {"article_id": article_id}})
            result["answer"] += f"\nArticle URL: {base}{article_id}"
        result["answer"] += f"\nArticle URL: {base}999"

        displayed = format_answer(result, self.folder)
        self.assertEqual(displayed.count("Article URL:"), 3)
        self.assertNotIn("999", displayed)
        self.assertIn("999", result["answer"])

    def test_command_saves_raw_answer_and_results_only_on_request(self):
        directory = self.folder / "state"
        directory.mkdir()
        manifest = {"stores": {"vv-default": "vs_1"}, "files": {}, "batches": {}}
        (directory / "upload_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        saved = directory / "last_answer_default.json"

        with (
            patch("chat.PROJECT_ROOT", self.folder),
            patch.dict(os.environ, {"OPENAI_API_KEY": "offline-test"}),
            patch("chat.OpenAI", return_value=self.client),
            patch("sys.argv", ["chat.py", "--save"]),
            redirect_stdout(StringIO()),
        ):
            self.assertFalse(saved.exists())
            main()

        report = json.loads(saved.read_text(encoding="utf-8"))
        self.assertEqual(report["store"], "vv-default")
        self.assertEqual(report["answer"], "Select YouTube in Apps.")
        self.assertEqual(report["results"][0]["text"], "Open Apps and select YouTube.")
        self.assertNotIn("offline-test", saved.read_text(encoding="utf-8"))

    def test_missing_or_failed_search_is_reported(self):
        self.output = [self.message]
        with self.assertRaisesRegex(RuntimeError, "File Search"):
            ask_question(self.client, SAMPLE_QUESTION, "vs_default")
        self.search["status"] = "failed"
        self.output = [self.search, self.message]
        with self.assertRaisesRegex(RuntimeError, "File Search"):
            ask_question(self.client, SAMPLE_QUESTION, "vs_default")

    def test_benchmark_records_skipped_search_without_fabricating_results(self):
        self.output = [self.message]
        result = ask_question(self.client, SAMPLE_QUESTION, "vs_default", allow_missing_search=True)
        self.assertEqual(result["search_calls"], 0)
        self.assertEqual(result["results"], [])

    def test_missing_results_are_allowed_only_when_grading_a_refusal(self):
        self.search["results"] = None
        with self.assertRaisesRegex(RuntimeError, "completed without a results field"):
            ask_question(self.client, "Question", "vs_default")

        result = ask_question(self.client, "Question", "vs_default", allow_missing_results=True)
        self.assertTrue(result["missing_results"])
        self.assertEqual(result["answer"], "Select YouTube in Apps.")
        self.assertEqual(result["search_calls"], 1)

    def test_structured_refusal_survives_missing_search_details(self):
        self.search["results"] = None
        self.message["content"] = [{"type": "refusal", "refusal": "No documented answer."}]
        result = ask_question(self.client, "Question", "vs_default", allow_missing_results=True)
        self.assertEqual(result["answer"], "No documented answer.")

    def test_failed_search_is_never_a_refusal(self):
        self.search["status"] = "failed"
        self.search["results"] = None
        with self.assertRaisesRegex(RuntimeError, "status=failed"):
            ask_question(self.client, "Question", "vs_default", allow_missing_results=True)

    def test_searching_requires_evidence_for_chat_and_answerable_questions(self):
        self.search["status"] = "searching"
        for benchmark in (False, True):
            with self.assertRaisesRegex(RuntimeError, "status=searching"):
                ask_question(self.client, "Question", "vs_default", allow_missing_search=benchmark)

    def test_refusal_grading_keeps_raw_answer_but_drops_unfinished_search_hits(self):
        self.search["status"] = "searching"
        result = ask_question(self.client, "Question", "vs_static", allow_missing_results=True)
        self.assertEqual(result["answer"], "Select YouTube in Apps.")
        self.assertEqual(result["search_statuses"], ["searching"])
        self.assertEqual(result["queries"], self.search["queries"])
        self.assertTrue(result["missing_results"])
        self.assertEqual(result["results"], [])
        self.assertEqual(result["search_calls"], 1)
        self.assertEqual(len(self.requests), 1)

    def test_searching_without_final_answer_is_not_a_refusal(self):
        self.search["status"] = "searching"
        self.search["results"] = None
        self.message["status"] = "incomplete"
        with self.assertRaisesRegex(RuntimeError, "No final answer"):
            ask_question(self.client, "Question", "vs_hybrid", allow_missing_results=True)
        self.output = [self.search]
        with self.assertRaisesRegex(RuntimeError, "No final answer"):
            ask_question(self.client, "Question", "vs_hybrid", allow_missing_results=True)

    def test_multiple_searches_keep_first_five_results_and_count_every_call(self):
        second = self.search.copy()
        second["id"] = "fs_2"
        second["results"] = [{"file_id": f"file-{i}", "score": 0.5} for i in range(2, 8)]
        self.output = [self.search, second, self.message]
        result = ask_question(self.client, SAMPLE_QUESTION, "vs_default")
        self.assertEqual(result["search_calls"], 2)
        file_ids = [match["file_id"] for match in result["results"]]
        self.assertEqual(file_ids, ["file-1", "file-2", "file-3", "file-4", "file-5"])

    def test_missing_or_unfinished_store_is_rejected(self):
        manifest = self.folder / "manifest.json"
        with self.assertRaisesRegex(ValueError, "missing"):
            get_store_id(manifest, "vv-static")

        state = {"stores": {"vv-static": "vs_2"}, "files": {}, "batches": {"vs_2": {}}}
        manifest.write_text(json.dumps(state), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "unfinished"):
            get_store_id(manifest, "vv-static")

        state["batches"] = {}
        manifest.write_text(json.dumps(state), encoding="utf-8")
        self.assertEqual(get_store_id(manifest, "vv-static"), "vs_2")
