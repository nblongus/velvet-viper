# Velvet Viper

A support chatbot that searches OptiSigns documentation and cites the original articles.

**Selected store:** `vv-static` (900 tokens, 100 overlap). It had the highest
mean completeness (97.4% across 13 answerable questions) while keeping one file
per article. [Compare the three strategies](evaluation/report.md).

[![OpenAI Playground showing the OptiBot prompt, YouTube setup steps and cited article](evaluation/playground-vv-static.png)](evaluation/playground-vv-static.png)

## Local setup

Use Python 3.12 and run the following commands in PowerShell from the repository root.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Tests mock Zendesk and OpenAI. On first use, `tiktoken` may download its vocabulary.

## Run the daily job with Docker

Copy `.env.sample` to `.env` and set `OPENAI_API_KEY` and `VECTOR_STORE_ID`
for the existing `vv-static` store. Preview first, then run the sync once.

```powershell
docker build -t velvet-viper:sync .
docker run --rm --env-file .env velvet-viper:sync --dry-run
docker run --rm --env-file .env velvet-viper:sync
```

The container runs `python main.py`, writes plain text logs to stdout and exits
with code 0 on success. For daily runs, use an external scheduler.
Supply both variables at runtime. The image includes only the sync code and
its dependencies. To keep a local export without credentials, run
`docker run --rm -v "${PWD}/articles:/app/articles" velvet-viper:sync --export`.

## Workflow and source layout

| Run from the repository root | Source | Result |
| --- | --- | --- |
| `python main.py --dry-run` | `src/sync/` | Read Zendesk and `vv-static` to preview added, updated and skipped counts. |
| `python main.py` | `src/sync/` | Sync new and changed articles to `vv-static` once and exit. |
| `python main.py --export` | `src/ingestion/` | Write cleaned Markdown to `articles/<id>.md` for inspection or benchmarking. |
| `python chunk_articles.py` | `src/chunking/` | Build hybrid chunks. `chunks/manifest.json` lists the current files and token counts. |
| `python upload.py` | `src/indexing/` | Validate local files and preview the upload without contacting OpenAI. |
| `python upload.py --apply` | `src/indexing/` | Upload documents and verify indexing in all three stores. |
| `python chat.py --store static` | `src/chatbot/` | Ask “How do I add a YouTube video?” using the selected store. |

Local sync uses the same variables. Export works without credentials. The benchmark
and chat commands use `OPENAI_API_KEY`. Upload, indexing and chat can incur costs.

Sync reads all three Zendesk sections into memory and compares each article ID
and Markdown SHA-256 with the store attributes. It keeps missing articles with a
warning and stops before writing if the crawl fails or returns zero articles.
It verifies replacements before detaching old versions and preserves shared files.

Network errors and HTTP 429/500/502/503/504 trigger up to three retries after
1, 2 and 4 seconds. An integer `Retry-After` overrides the delay up to 30 seconds.
Before repeating a write, the job checks what reached OpenAI. Missing attributes
can be recovered from an exact match on article ID and Markdown hash.

Check the final `added`, `updated`, `skipped`, `failed` and `missing` counts in
stdout. A failed article keeps its prior version if indexing fails. Other articles
can finish and the process exits nonzero. Rerun the same command to resume.

## Ask a question

```powershell
python chat.py "How do I enable captions?" --store static --save
```

Choose `default`, `static` or `hybrid`. GPT-6 Luna uses File Search with up to
five results per call. The benchmark scores the first five results overall.
The CLI maps citations to article URLs. `--save` overwrites
`state/last_answer_<store>.json` with the raw answer, queries, retrieval results,
citations, token usage and latency.

## Chunking and recovery

The two managed stores share original files. Default uses 800 tokens with 400 overlap,
Static uses 900 with 100 overlap. Hybrid keeps short articles intact and splits longer
ones at H2, H3, then block boundaries to preserve instructions. Each chunk includes
its source and headings within 900 tokens. Sections under 150 tokens are merged when
possible. Only paragraph and token splits can repeat up to 100 body tokens.
Hybrid uploads one file per local chunk with server settings 4096/0.

Run one uploader at a time. Only the benchmark uploader uses
`state/upload_manifest.json` for recovery. Daily sync reads the store directly
and reuses uploads by hashed filename after an interruption.

The [Static index audit](evaluation/vv-static-audit.json) verified 35 completed
files. Searches filtered by article ID returned 85 distinct passages covering
all non-whitespace text. This is an observed count. The API did not expose a
separate count of stored embeddings.

## Compare the three stores

Run `python benchmark.py` for a free preview. Use `python benchmark.py --run --sanity-only`
to check S01 on all stores without a judge. Run `python benchmark.py --run` to
generate `state/benchmark/report.md` and `report.json`. A fresh full run makes
48 Luna and 45 Sol requests. Rerun to resume using `state/benchmark/cache/`.

S01 is reported separately. For Q01–Q13, Python scores Recall@5, MRR@5 and
the exact set of Zendesk article IDs in raw answer URLs. GPT-6.2 Sol grades
each expected fact, correctness and grounding without store names. Q14–Q15
test refusal only. Costs are estimates. Review flagged cases before choosing a strategy.
