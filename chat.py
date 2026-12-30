"""Ask OptiBot one question using a single OpenAI vector store."""

import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError

from src.chatbot.assistant import MODEL, ask_question, format_answer, get_store_id
from src.indexing.vector_stores import DEFAULT, HYBRID, STATIC


PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLE_QUESTION = "How do I add a YouTube video?"
STORES = {"default": DEFAULT.name, "static": STATIC.name, "hybrid": HYBRID.name}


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
