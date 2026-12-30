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
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The scraper uses the public Zendesk API. No API key is needed for this step.
The tests use simulated HTTP responses and run offline.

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

For a quick check, open `articles/360051014713.md` and find the steps for adding
a YouTube video and the link to the original article.
