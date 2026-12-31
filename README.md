# Velvet Viper

OptiBot answers support questions using 35 OptiSigns articles and cites the source URLs.

<a href="evaluation/playground-vv-static.png"><img src="evaluation/playground-vv-static.png" width="260" alt="Playground answer to the YouTube question with a source citation"></a>

## Local setup

Use PowerShell and Python 3.12. Copy `.env.sample` to `.env` and set `OPENAI_API_KEY`.
Sync and dry runs also need `VECTOR_STORE_ID` for `vv-static`.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python main.py --export
```

Export works without credentials. For a new index, run `python chunk_articles.py`,
then `python upload.py --apply`. Ask the sample question with
`python chat.py --store static`. OpenAI calls can incur charges.

## Retrieval

Static uses 900-token chunks and 100-token overlap to preserve most sections and
limit repetition. It scored 97.4% completeness on 13 answerable questions.
[Benchmark](evaluation/report.md) · [Index audit (35 files, 85 observed chunks)](evaluation/vv-static-audit.json)

## Daily sync

Render schedules `python main.py` at 20:00 UTC daily. The job compares Markdown
SHA-256 hashes and verifies replacements before detaching old versions.
Preview with `python main.py --dry-run` or sync once with Docker.

```powershell
docker build -t velvet-viper:sync .
docker run --rm --env-file .env velvet-viper:sync
```

[Run log](deployment/last-run.log) · [Manual run](deployment/render-manual-run.png) · [Integration report](deployment/integration-report.md) · [Workflow](docs/workflow.md)
