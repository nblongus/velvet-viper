# Daily sync integration test

Passed on 2026-12-31 09:36 UTC. The test reused 35 Zendesk articles in a temporary OpenAI vector store. Only the new article and the YouTube edit were synthetic.

| Scenario | Added | Updated | Skipped | Failed | Missing | Files in store |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial sync | 35 | 0 | 0 | 0 | 0 | 35 |
| Unchanged rerun | 0 | 0 | 35 | 0 | 0 | 35 |
| Add article | 1 | 0 | 35 | 0 | 0 | 36 |
| Edit YouTube | 0 | 1 | 35 | 0 | 0 | 36 |
| Missing article | 0 | 0 | 35 | 0 | 1 | 36 |

After each sync the script checked every attached file ID, completed status, article metadata, SHA-256 and 900/100 chunk settings. The unchanged run made no uploads. Removing the synthetic article from the crawl kept its indexed copy.

The first attempt stopped at the YouTube edit because the immediate file listing differed from the expected IDs. Cleanup still ran. On the second attempt the first listing after that edit contained one extra ID. After a two-second wait, a second read matched all 36 expected IDs without repeating the write.

Cleanup removed the temporary store first, then the two test uploads. All 168 pre-existing file IDs and filenames matched the original snapshot, as did the attachments of all 3 existing stores.

This was a local Python run against the live APIs. The three-article partial failure case uses a simulated API in [the sync tests](../tests/test_sync.py). See the separate [manual Render run](last-run.log).

Run `python integration_test.py` for an offline preview. Use `python integration_test.py --run` with a synchronized vv-static store to repeat the live test. This can incur API costs and replaces this report on success.
