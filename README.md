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

## Workflow and source layout

| Run from the repository root | Source | Result |
| --- | --- | --- |
| `python main.py` | `src/ingestion/` | Fetch three Zendesk sections and write cleaned Markdown to `articles/<id>.md`. |
| `python chunk_articles.py` | `src/chunking/` | Build hybrid chunks. `chunks/manifest.json` lists the current files and token counts. |
| `python upload.py` | `src/indexing/` | Validate local files and preview the upload without contacting OpenAI. |
| `python upload.py --apply` | `src/indexing/` | Upload documents and verify indexing in all three stores. |
| `python chat.py --store static` | `src/chatbot/` | Ask “How do I add a YouTube video?” using the selected store. |

The last two commands use the paid API. Set `OPENAI_API_KEY` in the environment or
create `.env` from `.env.sample` and enter the key there.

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

Run one uploader at a time. Rerun after an interruption to reconcile
`state/upload_manifest.json` with remote attributes and hashed filenames.
Reindexing can temporarily affect search.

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
