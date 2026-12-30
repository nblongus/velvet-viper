"""Generate a compact Markdown report from the saved benchmark rows."""

from src.evaluation.metrics import summarize


def build_report(rows: list[dict]) -> str:
    lines = ["# Velvet Viper benchmark", ""]
    sanity = [row for row in rows if row["is_sanity_check"]]
    if sanity:
        lines.extend(["## Sanity check (excluded from scores)", ""])
        for row in sanity:
            result = row["response"]
            status = "matched" if row["scores"]["citation_match"] else "missing or different"
            lines.append(
                f"- {row['id']} / {row['store']} — URL {status}, "
                f"{result['search_calls']} searches, {result['latency_seconds']:.2f}s, "
                f"~${row['generation_usd']:.5f}"
            )

    stores = {}
    for row in rows:
        if not row["is_sanity_check"]:
            stores.setdefault(row["store"], []).append(row)
    if not stores:
        return "\n".join(lines) + "\n"

    summaries = [summarize(group) for group in stores.values()]
    lines.extend([
        "",
        "## Scored questions",
        "",
        "| Metric | " + " | ".join(stores) + " |",
        "| --- |" + " ---: |" * len(stores),
    ])
    metrics = [
        ("Answerable questions", "answerable", "d"),
        ("Recall@5", "recall_at_5", ".1%"),
        ("MRR@5", "reciprocal_rank", ".3f"),
        ("Completeness", "completeness", ".1%"),
        ("Correctness", "correctness", ".1%"),
        ("Faithfulness", "faithfulness", ".1%"),
        ("Citation exact match", "citation_match", ".1%"),
        ("Out-of-scope questions", "out_of_scope", "d"),
        ("Refusal accuracy", "refusal", ".1%"),
        ("Mean latency (s)", "latency_mean", ".2f"),
        ("Median latency (s)", "latency_median", ".2f"),
        ("Input tokens", "input_tokens", ",d"),
        ("Output tokens", "output_tokens", ",d"),
        ("File Search calls", "search_calls", "d"),
        ("Questions with no search", "no_search", "d"),
        ("Questions with multiple searches", "multiple_searches", "d"),
        ("Generation + File Search (USD)", "generation_usd", ".4f"),
        ("Judge (USD)", "judge_usd", ".4f"),
    ]
    for label, field, pattern in metrics:
        values = []
        for summary in summaries:
            value = summary[field]
            values.append(format(value, pattern) if value is not None else "—")
        lines.append(f"| {label} | " + " | ".join(values) + " |")

    estimated_total = sum(row["generation_usd"] + row["judge_usd"] for row in rows)
    lines.extend([
        "",
        "Quality scores are means over answerable questions. Only refusal accuracy uses "
        "out-of-scope questions. Citation match compares article IDs in raw answer URLs "
        "with the expected set. It does not assess support for individual claims.",
        "",
        "Latency and tokens cover generation for all scored questions. Costs use standard "
        "rates, including cached results at their original estimated cost. No storage charges.",
        "",
        f"Estimated cost including sanity checks and judging: ${estimated_total:.4f}.",
        "",
        "## Answers to review",
        "",
    ])
    for row in rows:
        if row["is_sanity_check"]:
            continue
        failures = [name for name, score in row["scores"].items()
                    if name != "reciprocal_rank" and score < 1]
        if row["response"]["search_calls"] != 1:
            failures.append("search count")
        if row["response"].get("missing_results"):
            statuses = row["response"].get("search_statuses", [])
            failures.append(f"refusal only, retrieval unverified ({', '.join(statuses) or 'unknown'})")
        if failures:
            reason = row["judge"]["grade"]["reason"].replace("\n", " ")
            lines.append(f"- {row['id']} / {row['store']} — {', '.join(failures)}. {reason}")
    if not lines[-1]:
        lines.append("No flagged answers.")
    return "\n".join(lines) + "\n"
