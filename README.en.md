<p align="center"><img src="docs/assets/logo.svg" width="160" alt="SIMPLE"></p>
<p align="center">English · <a href="README.md">한국어</a></p>

# SIMPLE

**S**ocial **I**ssue **M**ulti-view **P**rofiles of **L**ongitudinal **E**vidence

A research tool that measures a social issue from seven views as quantified values, and compares them over time and across issues.

**Demo**: https://2sangjun.github.io/SIMPLE/ — numbers, map points, time series and word shares for 16 Naver News issues (3 periods). No comment text or article titles.

> This repository ships neither data nor a collector. It fixes an input format; you obtain the data yourself and connect it with an adapter.

## Why

Quantitative indicators of how an issue affects society and people are limited. The ones in common use are opinion polls (who is ahead) and coverage or search volume (how much it was covered). They do not show how divided people were, how long the issue lasted, where the conversation moved, or what people asked for. SIMPLE splits an issue into seven questions and answers each with a quantified value.

## Seven views

| View | Question | What is measured | Source |
|---|---|---|---|
| Issue life | When does it break, how long does it last | Peak and fading speed from daily article and comment counts | Metadata |
| Conflict | How split are the reactions | How evenly likes and dislikes balance among neighbouring comments | Meaning + metadata |
| Reaction size | How strongly do people react | Likes plus dislikes per comment | Metadata |
| Diversity | How mixed is the conversation | How many distinct threads comments split into by meaning (effective number of clusters) | Meaning |
| Topic drift | Where does the conversation move | Distance the meaning centre of comments travels over time | Meaning |
| Emotion | Which emotions are carried | Share of emotions in a 4 × 4 valence × arousal grid (vs. the 16-issue mean) | Text reading (LLM) |
| Demand | What do people ask for | What demand sentences ("should ...") ask for (object words) | Text reading (demand patterns) |

Views are never merged into one score. Meaning comes from embeddings (bge-m3); metadata from time, likes, dislikes and the article a comment sits under; text reading from an LLM and demand-pattern words.

## What quantified answers let you see

| Scope | Question | Shown as |
|---|---|---|
| Within an issue | What is being said, and where | **Meaning map**: comments placed close together when their meaning is similar |
| Over time | When did it change | **Time series**: the same indicator re-measured per time bin |
| Across issues | Where does it stand against other issues | **Single indicator**: one value per issue, compared by rank |

## Method

```mermaid
flowchart LR
  IN["Input<br/>Articles: title · body · published at<br/>Comments: text · time · likes · dislikes · article"]
  IN --> M1["Meaning<br/>embeddings"]
  IN --> M2["Metadata"]
  IN --> M3["Text reading<br/>LLM · demand patterns"]
  M1 & M2 & M3 --> V1["Meaning map"]
  M1 & M2 & M3 --> V2["Time series"]
  M1 & M2 & M3 --> V3["Single indicator"]
  V1 & V2 & V3 --> S["SIMPLE screen"]
```

The **screen** puts one issue on one page.

1. **Seven tiles**: a value and a rank per view
2. **One shared map**: switch a view on to overlay it (conflict = dot colour, reaction size = dot size, topic drift = arrow)
3. **Time and evidence**: pick a moment on the time series, the map follows, and the comments from that moment open

## Example: Seoul mayoral race, 2026 local elections

- **Meaning map**: comments first gathered around incompetence · Cancún · debate, and by the end moved towards vote · election · fraud · election commission.
- **Time series**: articles peaked the day before the vote; comments peaked the day after.
- **Single indicator**: topic drift ranked 1st of 13 issues; conflict 5th of 16.
- **Across issues**: the 2nd-ranked issue for topic drift, exit polls and counting, moved to the same words.

## Data and limits

- **Development data**: Naver News, 16 political issues (3 topics, 3 periods), 4,379 articles. Map and time series use a sample of up to 12,000 comments per issue.
- **The sample is small.** One portal and 16 political issues; results are not generalised to other platforms, fields or periods.
- **Comments are not public opinion.** Commenters are a subset, and portal ranking and display shape what is seen. Since 2026 some portals show political-section comments newest-first only.
- Values are relative, compared within the same data. Nothing is judged good or bad.

## Usage

1. **Setup**: `pip install -r requirements.txt`
2. **Connect data**: copy [adapters/template.py](adapters/template.py) and turn your collector's output into the contract format.
3. **Validate**: `python pipeline/validate_input.py <topic folder>` (must report 0 errors)
4. **Run**: whole flow on synthetic input: `bash examples/run_synthetic.sh`. For real data, follow the docstring of each step file.
5. **View**: `SPLIT_DIR=cache/spread_synth python pipeline/multiview_ui.py` → http://localhost:8800. Without a server, see [examples/demo.html](examples/demo.html).

Embedding and LLM steps read `OPENROUTER_API_KEY`. Some steps use an OpenAI-compatible server (`SIMPLE_LLM_BASE`, key `DASHSCOPE_API_KEY`). Costly steps are cached, so re-running with the same input costs nothing.

## Input format

```
<topic folder>/
  search.json          article list (title, link, publication date)
  bodies.jsonl         article body + publication time (optional)
  recount.jsonl        comment count per article (optional)
  full_comments.jsonl  one line per article, all comments (timestamp required)
  full_replies.jsonl   replies (optional)
```

- Field definitions (Korean): [docs/data_schema.md](docs/data_schema.md)
- Connect your own collector: [adapters/README.md](adapters/README.md) · [adapters/template.py](adapters/template.py)
- Generate synthetic input: `python examples/make_synthetic.py` → `examples/synthetic_topic/`

Without a body, only the title is embedded. Title-based values are labelled in every result and cannot be compared directly with body-based ones ([pipeline/text_basis.py](pipeline/text_basis.py)).

## Layout

| Folder | What |
|---|---|
| [`pipeline/`](pipeline/) | Analysis code. Public flow vs. development records: [pipeline/README.md](pipeline/README.md) (Korean) |
| [`adapters/`](adapters/) | Template for turning your data into the input contract |
| [`examples/`](examples/) | Synthetic sample input generator |
| [`docs/`](docs/) | Input contract, design ledger, method documents |
| [`worker/`](worker/) | Cloudflare Workers setup that serves the public demo |

## Deploying the public demo (Cloudflare Workers)

The demo is served by the Cloudflare Worker in [`worker/`](worker/), which serves `worker/public/index.html` (a public snapshot) as a static file. `/api/health` reports status; `/api/data/*` serves indicator data from R2 (optional, see the R2 comment in `wrangler.jsonc`).

1. Build the snapshot (where the real data lives): `python pipeline/ui_snapshot.py worker/public/index.html --public`. `--public` drops comment text, article titles and links, keeping numbers, map points, time series and word shares. Check that the data may be published first.
2. Run locally: `cd worker && npm install && npx wrangler dev` → http://localhost:8787
3. Deploy: `npx wrangler login`, then `npx wrangler deploy`. Or connect this repo in Cloudflare Workers Builds with root directory `worker`, so every push to `main` deploys.

## License

Code: [Apache License 2.0](LICENSE). Documents and logo: [CC BY 4.0](LICENSE-docs.md). For external resources and data terms, see [NOTICE.md](NOTICE.md) (Korean).
