"""Preview the benchmark, or pass --run to call the paid OpenAI API."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError

from src.chatbot.assistant import (
    MAX_RESULTS, MODEL, SYSTEM_PROMPT, FileSearchError, ask_question, get_store_id,
)
from src.evaluation.judge import INSTRUCTIONS, JUDGE_MODEL, REASONING_EFFORT, grade_answer
from src.evaluation.metrics import estimate_cost, retrieval_scores, score_case
from src.evaluation.report import build_report
from src.indexing.vector_stores import DEFAULT, STATIC, HYBRID


ROOT = Path(__file__).resolve().parent
STRATEGIES = (DEFAULT, STATIC, HYBRID)


def load_cases(path: Path) -> list[dict]:
    cases = json.loads(path.read_text(encoding="utf-8"))
    seen = set()
    for case in cases:
        case_id = case["id"]
        if not case_id.isalnum() or case_id in seen:
            raise ValueError(f"Invalid or repeated case ID: {case_id}")
        seen.add(case_id)
        if not case["human_verified"] or not isinstance(case["answerable"], bool):
            raise ValueError(f"{case_id} needs verified labels.")
        if case["answerable"] and not (case["expected_article_ids"] and case["expected_facts"]):
            raise ValueError(f"{case_id} is missing expected articles or facts.")
    return cases


def fingerprint(data) -> str:
    serialized = json.dumps(data, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def save_json(path: Path, data) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def run_case(client, case, store_name, store_id, corpus_hash, directory):
    """Persist generation before grading so a failed judge does not repeat it."""
    path = directory / f"{case['id']}-{store_name}.json"
    cached = {}
    if path.exists():
        cached = json.loads(path.read_text(encoding="utf-8"))

    generation_key = fingerprint([
        case["question"], store_id, corpus_hash, SYSTEM_PROMPT, MODEL, MAX_RESULTS,
    ])
    refusal_only = not case["answerable"] and not case["is_sanity_check"]
    needs_evidence = cached.get("response", {}).get("missing_results") and not refusal_only
    if cached.get("generation_key") != generation_key or needs_evidence:
        response = ask_question(
            client, case["question"], store_id,
            allow_missing_search=True,
            allow_missing_results=refusal_only,
        )
        cached = {"generation_key": generation_key, "response": response}
        save_json(path, cached)
    else:
        print("  Using cached answer")

    response = cached["response"]
    if not response["usage"]:
        raise ValueError(f"{case['id']}: missing generation usage.")
    row = {
        "id": case["id"],
        "store": store_name,
        "answerable": case["answerable"],
        "is_sanity_check": case["is_sanity_check"],
        "response": response,
        "generation_usd": estimate_cost(MODEL, response["usage"], response["search_calls"]),
        "judge_usd": 0.0,
    }
    if case["is_sanity_check"]:
        row["scores"] = retrieval_scores(case, response)
        return row

    judge_key = fingerprint([
        generation_key, JUDGE_MODEL, REASONING_EFFORT, INSTRUCTIONS,
        case["answerable"], case["reference_answer"], case["expected_facts"],
    ])
    if cached.get("judge_key") != judge_key:
        cached["judge"] = grade_answer(client, case, response)
        cached["judge_key"] = judge_key
        save_json(path, cached)

    judgement = cached["judge"]
    if not judgement["usage"]:
        raise ValueError(f"{case['id']}: missing judge usage.")
    row["judge"] = judgement
    row["judge_usd"] = estimate_cost(JUDGE_MODEL, judgement["usage"])
    row["scores"] = score_case(case, response, judgement["grade"])
    return row


def run_benchmark(client, cases: list[dict], root: Path, sanity_only: bool) -> None:
    manifest_path = root / "state" / "upload_manifest.json"
    store_ids = {}
    for strategy in STRATEGIES:
        store_ids[strategy.name] = get_store_id(manifest_path, strategy.name)
    if len(set(store_ids.values())) != len(STRATEGIES):
        raise ValueError("Each strategy needs its own vector store.")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    corpus_hash = fingerprint(manifest["files"])
    output = root / "state" / "benchmark"
    cache = output / "cache"
    cache.mkdir(parents=True, exist_ok=True)

    rows = []
    errors = []
    for case in cases:
        for store_name, store_id in store_ids.items():
            print(f"{case['id']} / {store_name}", flush=True)
            try:
                row = run_case(client, case, store_name, store_id, corpus_hash, cache)
            except FileSearchError as error:
                message = f"{case['id']} / {store_name} — {error}"
                errors.append(message)
                print(f"  Skipped: {error}")
                continue
            rows.append(row)
            if row["response"].get("missing_results"):
                statuses = row["response"].get("search_statuses", [])
                print(f"  File Search: {statuses}. Only the original answer was graded.")
            if case["is_sanity_check"]:
                print(row["response"]["answer"])

    name = "sanity" if sanity_only else "report"
    report = build_report(rows)
    if errors:
        name += "_partial"
        skipped = "\n".join(f"- {message}" for message in errors)
        report = f"# Incomplete run\n\nSearch errors excluded from scores and costs:\n\n{skipped}\n\n{report}"
    save_json(output / f"{name}.json", rows)
    report_path = output / f"{name}.md"
    report_path.write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved {report_path}")
    if errors:
        raise RuntimeError(f"{len(errors)} search errors. Rerun to retry only unfinished cases.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Run or resume the benchmark")
    parser.add_argument("--sanity-only", action="store_true", help="Only check YouTube, without a judge")
    args = parser.parse_args()

    cases = load_cases(ROOT / "evaluation" / "dataset.json")
    sanity = [case for case in cases if case["is_sanity_check"]]
    scored = [case for case in cases if not case["is_sanity_check"]]
    if args.sanity_only:
        scored = []
    selected = sanity + scored
    if not selected:
        raise SystemExit("No matching evaluation cases.")

    print(f"{len(scored)} scored + {len(sanity)} sanity checks, {len(STRATEGIES)} stores")
    print(f"Before cache: {len(selected) * len(STRATEGIES)} Luna calls, "
          f"{len(scored) * len(STRATEGIES)} Sol calls")
    if not args.run:
        print("Preview only. Add --run to use the OpenAI API.")
        return

    load_dotenv(ROOT / ".env")
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("Missing OPENAI_API_KEY.")
    with OpenAI(max_retries=0, timeout=90) as client:
        run_benchmark(client, selected, ROOT, args.sanity_only)


if __name__ == "__main__":
    try:
        main()
    except OpenAIError as error:
        status = getattr(error, "status_code", None)
        raise SystemExit(f"OpenAI {type(error).__name__} (HTTP {status}). Rerun to resume.") from None
    except (OSError, RuntimeError, ValueError) as error:
        raise SystemExit(str(error)) from None
