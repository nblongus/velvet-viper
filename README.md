# Velvet Viper

Fetch English articles from the YouTube, Google Apps and Microsoft Apps sections
of the OptiSigns Help Center. Each run writes one UTF-8 Markdown file per article
to `articles/<id>.md`. The article ID keeps the path stable across title changes.

## Run locally

Tested with Python 3.12. From the project directory in PowerShell, run

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe chunk_articles.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Neither step needs an API key. Tests mock Zendesk. On first use, `tiktoken`
may download the `cl100k_base` vocabulary and cache it locally.

## How it works

1. `zendesk.py` fetches each section in `SECTION_NAMES` and follows the next URL
   returned by Zendesk until the last page.
2. `converter.py` includes the article URL and section name in each file.
   It normalizes non-breaking spaces outside code and removes known footer
   messages while keeping app-specific support instructions. It replaces
   images with their alt text in reading order, skipping empty and filename-only
   descriptions. It does not download images or interpret pixels.
3. `main.py` writes the results. Running it again replaces matching files and
   leaves other files untouched. Generated articles are excluded from Git.
4. `chunk_articles.py` reads the existing articles without calling Zendesk.
   See `chunks/manifest.json` for the current filenames and local token counts.
   Older files can remain when an article shrinks. No files are uploaded.

## Hybrid chunking

Keep articles up to 900 tokens intact. For longer ones, use Markdown heading
boundaries (H2, then H3), then whole blocks. Merge short sections under 150
tokens when they fit. Each chunk includes the title, article URL, section and
relevant parent headings within the 900-token limit. Only paragraph and token
splits can repeat up to 100 tokens of body text. A single oversized block may
require a token split. Compare the local preview against managed chunking before
choosing a production strategy.
