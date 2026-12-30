"""Exercise scoring, the actual SDK response parser and resume logic offline."""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import httpx2
from openai import OpenAI

from benchmark import ROOT, load_cases, run_benchmark, run_case
from src.chatbot.assistant import FileSearchError
from src.evaluation.judge import JUDGE_MODEL, grade_answer
from src.evaluation.metrics import estimate_cost, retrieval_scores, score_case, summarize


USAGE = {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}


def sample_response():
    return {
        "answer": "Open Apps.\nArticle URL: https://support.optisigns.com/hc/en-us/articles/42-Guide",
        "results": [{"attributes": {"article_id": "42"}, "text": "Open Apps."}],
        "search_calls": 1,
        "latency_seconds": 2.5,
        "usage": USAGE,
    }


class ScoringTests(unittest.TestCase):
    def test_q13_missing_source_and_duplicate_chunks(self):
        response = sample_response()
        ids = ["31", "42", "42", "42", "19", "88"]
        response["results"] = [{"attributes": {"article_id": value}} for value in ids]
        case = {"expected_article_ids": ["42", "88"]}
        scores = retrieval_scores(case, response)
        self.assertEqual(scores["recall_at_5"], 0.5)
        self.assertEqual(scores["reciprocal_rank"], 0.5)
        self.assertFalse(scores["citation_match"])

    def test_citation_matches_url_id_and_rejects_missing_or_extra_sources(self):
        case = {"expected_article_ids": ["42"]}
        response = sample_response()
        self.assertTrue(retrieval_scores(case, response)["citation_match"])
        response["answer"] += "\nArticle URL: https://support.optisigns.com/hc/en-us/articles/123"
        self.assertFalse(retrieval_scores(case, response)["citation_match"])
        response["answer"] = "No source."
        self.assertFalse(retrieval_scores(case, response)["citation_match"])

    def test_completeness_is_computed_from_the_individual_checks(self):
        case = {"answerable": True, "expected_article_ids": ["42"], "expected_facts": ["a", "b", "c"]}
        grade = {"fact_checks": [True, False, True], "correct": True, "faithful": True}
        response = sample_response()
        scores = score_case(case, response, grade)
        self.assertAlmostEqual(scores["completeness"], 2 / 3)
        response["results"] = []
        self.assertFalse(score_case(case, response, grade)["faithfulness"])

    def test_tool_charges_and_cached_tokens(self):
        usage = dict(USAGE, input_tokens_details={"cached_tokens": 40})
        expected = (60 * 0.10 + 40 * 0.01 + 20 * 0.50) / 1_000_000 + 0.005
        self.assertAlmostEqual(estimate_cost("gpt-6-luna", usage, 2), expected)


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.cases = load_cases(ROOT / "evaluation" / "dataset.json")
        self.calls = []
        self.invalid_checks = False
        transport = httpx2.MockTransport(self.respond)
        self.client = OpenAI(
            api_key="test-only",
            base_url="https://offline.example/v1",
            http_client=httpx2.Client(transport=transport),
            max_retries=0,
        )
        self.addCleanup(self.client.close)

    def respond(self, request):
        body = json.loads(request.read())
        self.calls.append(body)
        self.assertEqual(body["model"], JUDGE_MODEL)
        self.assertEqual(body["reasoning"], {"effort": "low"})
        self.assertEqual(body["text"]["format"]["type"], "json_schema")
        self.assertTrue(body["text"]["format"]["strict"])
        self.assertNotIn("vv-", body["input"])
        prompt = json.loads(body["input"])
        if prompt["answerable"]:
            checks = [True] * len(prompt["expected_facts"])
            if self.invalid_checks:
                checks.pop()
            verdict = {"fact_checks": checks, "correct": True, "faithful": True, "reason": "Mock"}
        else:
            verdict = {"refused": False, "reason": "Mock"}
        return httpx2.Response(200, json={
            "id": "resp_mock",
            "object": "response",
            "status": "completed",
            "model": JUDGE_MODEL,
            "usage": USAGE,
            "output": [{
                "id": "msg_mock", "type": "message", "role": "assistant", "status": "completed",
                "content": [{"type": "output_text", "text": json.dumps(verdict), "annotations": []}],
            }],
        })

    def test_blind_judge_does_not_receive_strategy_or_external_answers(self):
        response = sample_response()
        response["results"][0]["filename"] = "vv-hybrid-001.md"
        grade_answer(self.client, self.cases[0], response)
        payload = json.loads(self.calls[0]["input"])
        self.assertNotIn("optibot_answer", payload)
        self.assertEqual(payload["retrieved_passages"], ["Open Apps."])

    def test_failed_judge_resumes_without_generating_again(self):
        case = self.cases[0]
        args = (self.client, case, "vv-default", "vs_1", "hash", self.root)
        with patch("benchmark.ask_question", return_value=sample_response()) as generator:
            self.invalid_checks = True
            with self.assertRaisesRegex(ValueError, "number of fact checks"):
                run_case(*args)
            self.invalid_checks = False
            run_case(*args)
            run_case(*args)
            self.assertEqual(generator.call_count, 1)
            self.assertEqual(len(self.calls), 2)
            case["reference_answer"] = "Updated reference"
            run_case(*args)
            self.assertEqual(generator.call_count, 1)
            self.assertEqual(len(self.calls), 3)

    def test_out_of_scope_uses_raw_answer_when_search_details_are_missing(self):
        case = next(item for item in self.cases if item["id"] == "Q14")
        response = sample_response()
        response.update(results=[], missing_results=True)
        with patch("benchmark.ask_question", return_value=response) as generator:
            row = run_case(self.client, case, "vv-default", "vs_1", "hash", self.root)
        self.assertTrue(generator.call_args.kwargs["allow_missing_results"])
        self.assertEqual(json.loads(self.calls[0]["input"])["answer"], response["answer"])
        self.assertEqual(row["scores"], {"refusal": False})

    def test_searching_for_q14_and_q15_is_flagged_and_not_automatically_passed(self):
        from src.evaluation.report import build_report

        response = sample_response()
        response.update(results=[], missing_results=True, search_statuses=["searching"])
        rows = []
        with patch("benchmark.ask_question", return_value=response) as generator:
            for case in self.cases:
                if case["id"] in ("Q14", "Q15"):
                    row = run_case(self.client, case, "vv-static", "vs_2", "hash", self.root)
                    self.assertTrue(generator.call_args.kwargs["allow_missing_results"])
                    self.assertEqual(row["scores"], {"refusal": False})
                    rows.append(row)
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(build_report(rows).count("retrieval unverified (searching)"), 2)

    def test_search_failure_is_excluded_and_only_that_case_is_retried(self):
        state = self.root / "state"
        state.mkdir()
        stores = {"vv-default": "vs_1", "vv-static": "vs_2", "vv-hybrid": "vs_3"}
        manifest = {"stores": stores, "files": {}, "batches": {}}
        (state / "upload_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        cases = [case for case in self.cases if not case["answerable"]]
        outcomes = [FileSearchError("status=failed")] + [sample_response()] * 6
        with patch("benchmark.ask_question", side_effect=outcomes) as generator:
            with redirect_stdout(StringIO()):
                with self.assertRaisesRegex(RuntimeError, "1 search errors"):
                    run_benchmark(self.client, cases, self.root, False)
                self.assertEqual(len(self.calls), 5)
                partial = state / "benchmark" / "report_partial.md"
                self.assertIn("Q14 / vv-default", partial.read_text(encoding="utf-8"))
                run_benchmark(self.client, cases, self.root, False)
            self.assertEqual(generator.call_count, 7)
            self.assertEqual(len(self.calls), 6)

    def test_full_report_excludes_sanity_and_separates_refusals(self):
        state = self.root / "state"
        state.mkdir()
        stores = {"vv-default": "vs_1", "vv-static": "vs_2", "vv-hybrid": "vs_3"}
        manifest = {"stores": stores, "files": {}, "batches": {}}
        (state / "upload_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        sanity = [case for case in self.cases if case["is_sanity_check"]]
        with patch("benchmark.ask_question", return_value=sample_response()) as generator:
            with redirect_stdout(StringIO()):
                run_benchmark(self.client, sanity, self.root, True)
                self.assertEqual(len(self.calls), 0)
                run_benchmark(self.client, self.cases, self.root, False)
                run_benchmark(self.client, self.cases, self.root, False)
            self.assertEqual(generator.call_count, 48)
            self.assertEqual(len(self.calls), 45)

        report = state / "benchmark"
        rows = json.loads((report / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(len(rows), 48)
        for row in rows:
            if row["id"] in ("Q14", "Q15"):
                self.assertEqual(row["scores"], {"refusal": False})
            if row["id"] == "S01":
                self.assertNotIn("judge", row)
        summary = summarize([row for row in rows if row["store"] == "vv-static"])
        self.assertEqual(summary["questions"], 15)
        self.assertEqual(summary["answerable"], 13)
        self.assertEqual(summary["out_of_scope"], 2)
        self.assertEqual(summary["refusal"], 0)
        self.assertEqual(summary["completeness"], 1)
        self.assertEqual(summary["input_tokens"], 1500)
        self.assertIn("S01 / vv-static", (report / "report.md").read_text(encoding="utf-8"))
