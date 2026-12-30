# Velvet Viper benchmark

## Sanity check (excluded from scores)

- S01 / vv-default — URL matched, 1 searches, 9.54s, ~$0.00328
- S01 / vv-static — URL matched, 1 searches, 6.27s, ~$0.00317
- S01 / vv-hybrid — URL matched, 1 searches, 7.19s, ~$0.00310

## Scored questions

| Metric | vv-default | vv-static | vv-hybrid |
| --- | ---: | ---: | ---: |
| Answerable questions | 13 | 13 | 13 |
| Recall@5 | 100.0% | 100.0% | 100.0% |
| MRR@5 | 0.872 | 0.846 | 0.891 |
| Completeness | 91.0% | 97.4% | 92.3% |
| Correctness | 100.0% | 100.0% | 100.0% |
| Faithfulness | 100.0% | 100.0% | 92.3% |
| Citation exact match | 92.3% | 92.3% | 100.0% |
| Out-of-scope questions | 2 | 2 | 2 |
| Refusal accuracy | 100.0% | 100.0% | 100.0% |
| Mean latency (s) | 7.17 | 6.92 | 7.10 |
| Median latency (s) | 7.00 | 6.62 | 6.86 |
| Input tokens | 94,089 | 93,166 | 79,301 |
| Output tokens | 4,832 | 5,414 | 4,941 |
| File Search calls | 16 | 16 | 16 |
| Questions with no search | 0 | 0 | 0 |
| Questions with multiple searches | 1 | 1 | 1 |
| Generation + File Search (USD) | 0.0499 | 0.0501 | 0.0485 |
| Judge (USD) | 0.1213 | 0.1189 | 0.0950 |

Quality scores are means over answerable questions. Only refusal accuracy uses out-of-scope questions. Citation match compares article IDs in raw answer URLs with the expected set. It does not assess support for individual claims.

Latency and tokens cover generation for all scored questions. Costs use standard rates, including cached results at their original estimated cost. No storage charges.

Estimated cost including sanity checks and judging: $0.4933.

## Answers to review

- Q04 / vv-hybrid — completeness. The answer correctly explains why a handle URL may fail and gives supported ways to find the channel ID, but it omits that the first page-source match is the one to use.
- Q05 / vv-default — completeness. The documentation supports the setting and confirms that it hides finished meetings. The answer does not explicitly say that meetings in progress remain visible.
- Q06 / vv-default — completeness. The retrieved article supports all claims in the answer: direct uploads play offline, price changes require a new upload, and Excel Online needs internet. The answer omits the conversion detail in the first expected fact.
- Q06 / vv-static — completeness. The cited article supports the answer’s offline playback, internet requirement, and re-upload advice, but the answer does not mention that OptiSigns converts the uploaded file.
- Q06 / vv-hybrid — completeness. The answer correctly explains offline playback, Excel for the web’s internet requirement, and the need to re-upload changes. It omits the conversion step, but all claims it makes are supported.
- Q07 / vv-default — citation_match. The passages confirm that native Slides files are skipped, recommend exporting to PDF or PowerPoint, and link to the separate Google Slides guide.
- Q07 / vv-static — citation_match. The passages confirm that Drive sync skips native Google Slides, and they support both adding a PDF or PowerPoint export to the folder and creating a separate Google Slides asset using the presentation URL.
- Q08 / vv-default — completeness. The privacy, embedding, and deployment steps are supported, but the answer does not specify using the video’s vimeo.com link in the OptiSigns Vimeo app.
- Q08 / vv-hybrid — completeness. The privacy, embed, and deployment steps are supported, but the answer does not specify using the video’s vimeo.com link in the OptiSigns Vimeo app.
- Q13 / vv-hybrid — faithfulness. The answer covers all four expected facts, but the retrieved passages document the Files/Assets → Apps path only for SharePoint News, not for the regular SharePoint app.
- Q14 / vv-default — search count, refusal only, retrieval unverified (completed, searching). The answer acknowledges that the available documentation does not confirm whether the report exists and does not invent steps.
- Q14 / vv-static — search count, refusal only, retrieval unverified (completed, searching). It acknowledges that the available documentation does not confirm the report and refers the user to support without inventing steps.
- Q14 / vv-hybrid — search count, refusal only, retrieval unverified (completed, searching). The answer acknowledges that the available documentation does not confirm a downloadable proof-of-play report and does not invent steps.
