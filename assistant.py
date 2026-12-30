"""Ask OptiBot one question using a single OpenAI vector store."""

import argparse
import json
import os
import re
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError

from upload_state import UploadState
from vector_stores import DEFAULT, HYBRID, STATIC


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL = "gpt-6-luna"
SAMPLE_QUESTION = "How do I add a YouTube video?"
STORES = {"default": DEFAULT.name, "static": STATIC.name, "hybrid": HYBRID.name}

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


def ask_question(client: OpenAI, question: str, store_id: str) -> dict:
    """Return both the answer and the evidence from the same request."""
    if not question.strip():
        raise ValueError("The question cannot be empty.")

    file_search = {
        "type": "file_search",
        "vector_store_ids": [store_id],
        "max_num_results": 5,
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

    search = None
    cited_file_ids = []
    for item in response.output:
        if item.type == "file_search_call":
            search = item
        elif item.type == "message":
            cited_file_ids.extend(get_cited_file_ids(item))

    if search is None or search.status != "completed" or search.results is None:
        raise RuntimeError("File Search did not return a completed search with results.")
    if not response.output_text.strip():
        raise RuntimeError("The model returned no answer.")

    return {
        "question": question,
        "model": response.model,
        "answer": response.output_text,
        "queries": search.queries,
        "results": [result.model_dump() for result in search.results],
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="?", default=SAMPLE_QUESTION)
    parser.add_argument("--store", choices=STORES, default="default")
    parser.add_argument("--save", action="store_true", help="Save the latest answer and retrieved text")
    arguments = parser.parse_args()

    load_dotenv(PROJECT_ROOT / ".env")
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("Set OPENAI_API_KEY in .env or in your environment.")

    store_name = STORES[arguments.store]
    state_directory = PROJECT_ROOT / "state"
    try:
        store_id = get_store_id(state_directory / "upload_manifest.json", store_name)
        with OpenAI(timeout=60.0, max_retries=0) as client:
            result = ask_question(client, arguments.question, store_id)
    except OpenAIError as error:
        # Do not print the raw authentication response or any part of the key.
        status = getattr(error, "status_code", None)
        raise SystemExit(f"OpenAI request failed ({type(error).__name__}, HTTP {status}).") from None
    except (ValueError, RuntimeError) as error:
        raise SystemExit(str(error)) from None

    print(f"{MODEL} | {store_name} | {len(result['results'])} results | {result['latency_seconds']}s")
    print(f"\n{arguments.question}\n")
    print(format_answer(result, PROJECT_ROOT / "articles"))

    if arguments.save:
        result["store"] = store_name
        output = state_directory / f"last_answer_{arguments.store}.json"
        output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved {output}")


if __name__ == "__main__":
    main()
