"""Retrieve evidence, generate a response and format OptiBot citations."""

import re
import time
from pathlib import Path

from openai import OpenAI

from src.indexing.upload_state import UploadState


MODEL = "gpt-6-luna"
MAX_RESULTS = 5

SYSTEM_PROMPT = """You are OptiBot, the customer-support bot for OptiSigns.com.
• Tone: helpful, factual, concise.
• Only answer using the uploaded docs.
• Max 5 bullet points; else link to the doc.
• Cite up to 3 "Article URL:" lines per reply."""


def get_store_id(manifest_path: Path, store_name: str) -> str:
    state = UploadState(manifest_path)
    store_id = state.stores.get(store_name)
    if not store_id:
        raise ValueError(f"{store_name} is missing from {manifest_path}. Check the upload first.")
    if store_id in state.batches or state.pending_attributes.get(store_id):
        raise ValueError(f"{store_name} has an unfinished upload. Resume it before asking questions.")
    return store_id


def get_cited_file_ids(message) -> list[str]:
    file_ids = []
    for part in message.content:
        if part.type != "output_text":
            continue
        for annotation in part.annotations:
            if annotation.type == "file_citation":
                file_ids.append(annotation.file_id)
    return file_ids


class FileSearchError(RuntimeError):
    """A failed search must not be scored as a correct refusal."""


def ask_question(
    client: OpenAI,
    question: str,
    store_id: str,
    *,
    allow_missing_search: bool = False,
    allow_missing_results: bool = False,
) -> dict:
    """Return both the answer and the evidence from the same request."""
    if not question.strip():
        raise ValueError("The question cannot be empty.")

    file_search = {
        "type": "file_search",
        "vector_store_ids": [store_id],
        "max_num_results": MAX_RESULTS,
    }

    start_time = time.perf_counter()
    response = client.responses.create(
        model=MODEL,
        instructions=SYSTEM_PROMPT,
        input=question,
        tools=[file_search],
        tool_choice="required",
        max_tool_calls=1,
        include=["file_search_call.results"],
        store=False,
    )
    elapsed_seconds = time.perf_counter() - start_time

    if response.status != "completed":
        raise RuntimeError(f"Response did not complete. Status: {response.status}")

    search_statuses = []
    missing_results = False
    queries = []
    results = []
    cited_file_ids = []
    refusals = []
    has_final_message = False
    for item in response.output:
        if item.type == "file_search_call":
            search_statuses.append(item.status)
            queries.extend(item.queries or [])
            # A completed response can contain a search still marked "searching".
            # Only a refusal-only evaluation can proceed without final evidence.
            if item.status == "searching" and allow_missing_results:
                missing_results = True
                continue
            if item.status != "completed":
                raise FileSearchError(f"File Search {item.id} returned status={item.status}")
            if item.results is None:
                # Missing retrieval details are different from a confirmed empty list.
                if not allow_missing_results:
                    raise FileSearchError(f"File Search {item.id} completed without a results field")
                missing_results = True
                continue
            for match in item.results:
                results.append(match.model_dump())
        elif item.type == "message":
            if item.status == "completed":
                has_final_message = True
            cited_file_ids.extend(get_cited_file_ids(item))
            for part in item.content:
                if part.type == "refusal":
                    refusals.append(part.refusal)

    if not search_statuses and not allow_missing_search:
        raise FileSearchError("The model skipped File Search.")
    answer = response.output_text
    if not answer.strip() and refusals:
        answer = "\n".join(refusals)
    if missing_results and (not has_final_message or not answer.strip()):
        raise FileSearchError(f"No final answer to grade. File Search statuses: {search_statuses}")
    if not answer.strip():
        raise RuntimeError("The model returned no answer.")

    return {
        "question": question,
        "model": response.model,
        "answer": answer,
        "search_calls": len(search_statuses),
        "search_statuses": search_statuses,
        "missing_results": missing_results,
        "queries": queries,
        "results": results[:MAX_RESULTS],
        "cited_file_ids": cited_file_ids,
        "usage": response.usage.model_dump() if response.usage else None,
        "latency_seconds": round(elapsed_seconds, 3),
    }


def get_article_url(article_id: str, article_directory: Path) -> str:
    # A chunk can refer to a page even when its own text omits the URL.
    base_url = f"https://support.optisigns.com/hc/en-us/articles/{article_id}"
    article_path = article_directory / f"{article_id}.md"
    if article_path.is_file():
        with article_path.open(encoding="utf-8") as article:
            for line in article:
                if line.startswith("Article URL: "):
                    url = line.removeprefix("Article URL: ").strip()
                    if url.startswith(base_url + "-"):
                        return url
                    break
    return base_url


def format_answer(result: dict, article_directory: Path) -> str:
    """Display source URLs from the original articles, even for hybrid chunks."""
    if not result["results"]:
        return "I couldn't find this information in the uploaded OptiSigns articles."

    answer = result["answer"]
    mentioned_articles = re.findall(r"https://support\.optisigns\.com/hc/en-us/articles/(\d+)", answer)
    sources = []
    for match in result["results"]:
        attributes = match.get("attributes") or {}
        article_id = str(attributes.get("article_id", ""))
        if not article_id.isdigit():
            continue

        # A retrieved file is not necessarily one the model cited.
        if match.get("file_id") not in result["cited_file_ids"] and article_id not in mentioned_articles:
            continue
        url = get_article_url(article_id, article_directory)
        if url not in sources:
            sources.append(url)

    lines = []
    for line in answer.splitlines():
        if not line.lstrip(" -*\t").startswith("Article URL:"):
            lines.append(line)

    text = "\n".join(lines).strip()
    if sources:
        citations = "\n".join(f"Article URL: {url}" for url in sources[:3])
        return f"{text}\n\n{citations}"
    return text or "I couldn't verify a source for this answer."
