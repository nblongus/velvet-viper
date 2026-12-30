"""Compute scores from raw Responses API output, before CLI citation formatting."""

import re
from statistics import mean, median

from src.chatbot.assistant import MAX_RESULTS, MODEL
from src.evaluation.judge import JUDGE_MODEL


# Standard short-context USD rates per million tokens: input, cached input, output.
# https://developers.openai.com/api/docs/pricing
TOKEN_RATES = {
    MODEL: (0.10, 0.01, 0.50),
    JUDGE_MODEL: (2.00, 0.10, 10.00),
}
FILE_SEARCH_USD = 0.0025
ARTICLE_LINK = re.compile(r"https://support\.optisigns\.com/hc/en-us/articles/(\d+)\b")


def estimate_cost(model: str, usage: dict, search_calls: int = 0) -> float:
    input_price, cached_price, output_price = TOKEN_RATES[model]
    details = usage.get("input_tokens_details") or {}
    cached = details.get("cached_tokens", 0)
    regular = usage["input_tokens"] - cached
    # Output tokens already include reasoning tokens.
    token_cost = regular * input_price + cached * cached_price + usage["output_tokens"] * output_price
    return token_cost / 1_000_000 + search_calls * FILE_SEARCH_USD


def retrieval_scores(case: dict, response: dict) -> dict:
    expected = set(case["expected_article_ids"])
    if not expected:
        raise ValueError(f"{case['id']}: no expected article IDs for retrieval scoring.")

    matched = set()
    reciprocal_rank = 0.0
    # Count a repeated article only once, but keep its actual chunk rank.
    for rank, result in enumerate(response["results"][:MAX_RESULTS], start=1):
        attributes = result.get("attributes") or {}
        article_id = str(attributes.get("article_id", ""))
        if article_id in expected:
            if not matched:
                reciprocal_rank = 1 / rank
            matched.add(article_id)

    # Slugs and anchors can differ for the same Zendesk article.
    cited = set(ARTICLE_LINK.findall(response["answer"]))
    return {
        "recall_at_5": len(matched) / len(expected),
        "reciprocal_rank": reciprocal_rank,
        "citation_match": cited == expected,
    }


def score_case(case: dict, response: dict, grade: dict) -> dict:
    if not case["answerable"]:
        return {"refusal": grade["refused"]}

    scores = retrieval_scores(case, response)
    fact_checks = grade["fact_checks"]
    if not fact_checks or len(fact_checks) != len(case["expected_facts"]):
        raise ValueError(f"{case['id']}: expected one verdict per fact.")
    scores["completeness"] = sum(fact_checks) / len(fact_checks)
    scores["correctness"] = grade["correct"]
    scores["faithfulness"] = bool(response["results"]) and grade["faithful"]
    return scores


def summarize(rows: list[dict]) -> dict:
    scored = [row for row in rows if not row["is_sanity_check"]]
    answers = [row for row in scored if row["answerable"]]
    refusals = [row for row in scored if not row["answerable"]]
    summary = {
        "questions": len(scored),
        "answerable": len(answers),
        "out_of_scope": len(refusals),
    }

    for metric in ("recall_at_5", "reciprocal_rank", "completeness", "correctness",
                   "faithfulness", "citation_match"):
        summary[metric] = mean(row["scores"][metric] for row in answers) if answers else None
    summary["refusal"] = mean(row["scores"]["refusal"] for row in refusals) if refusals else None

    latencies = [row["response"]["latency_seconds"] for row in scored]
    summary["latency_mean"] = mean(latencies)
    summary["latency_median"] = median(latencies)
    calls = [row["response"]["search_calls"] for row in scored]
    summary["search_calls"] = sum(calls)
    summary["no_search"] = calls.count(0)
    summary["multiple_searches"] = sum(count > 1 for count in calls)

    for field in ("input_tokens", "output_tokens"):
        summary[field] = sum(row["response"]["usage"][field] for row in scored)

    summary["generation_usd"] = sum(row["generation_usd"] for row in scored)
    summary["judge_usd"] = sum(row["judge_usd"] for row in scored)
    return summary
