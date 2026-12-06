<p align="center">English · <a href="README.md">한국어</a></p>

# SIMPLE

**S**ocial **I**ssue **M**ulti-view **P**rofiles of **L**ongitudinal **E**vidence

A research tool that does not flatten a complex social issue into a single score, but compares, explores and explains it from several angles. It shows, as separate axes, how an issue grows and fades, how widely it spreads, who takes part and what divides them, and which emotions and demands circulate. The aim is to let researchers, journalists and students weigh issues against the same yardstick, check the evidence behind each value, and reproduce the analysis on their own data.

> **Research draft.** No value here is ready to be used as a finding. This repository ships neither data nor a collector; it fixes an input format, and you obtain the data yourself and connect it with an adapter.

## What you can do with this system

- **Compare issues.** Weigh which issue lasts longer, spreads wider or divides more, on the same yardstick.
- **Break down views.** Find where one issue's participation, conflict, emotion and demand disagree. Example: broad coverage but low comment participation.
- **Track change over time.** Read the peak, the fading rate, and the slope of conflict and participation.
- **Check the evidence.** Open the articles and comments behind a value in the server screen.
- **Reproduce and extend.** Run the whole flow on synthetic input, and connect your own collector with an adapter.
- **Export results.** Computed results stay as JSON; the screen as a server UI or an HTML snapshot.

## Why seven views

The questions come from social-science theory (agenda setting, opinion polarisation, online deliberation, the spiral of silence). We kept only the signals that can actually be measured in articles and comments, and did not merge them into one composite score. Different questions get their own view, read against the same baseline (usually the news, or the input as a whole) and on the same time unit. That allows views to be compared with each other, and issues to be compared view by view.

## The seven views

| # | View | What it measures | Unit | Material |
|---|---|---|---|---|
| 1 | Issue life cycle | Days to peak, days to fall to half, number of re-ignitions | articles · comments | metadata |
| 2 | Reach | Number of branches and distance between them | articles | embeddings |
| 3 | Participation | Comments per article, daily comments and slope | comments | metadata |
| 4 | Conflict | Like/dislike balance, share of dislike-dominant comments and slope | comments | metadata |
| 5 | Praise and blame | Main targets and direction | comments | LLM |
| 6 | Emotion | Top emotion and its share | comments | KOTE classifier |
| 7 | Demand | Share of demand comments and type mix | comments | lexicon |

Values are read as ratios against a baseline, not absolute sizes, and views are not merged into one score. Default tools are embeddings (bge-m3) and metadata; an LLM is used only for some views (e.g. praise and blame), and only after agreement with human labels passes (κ ≥ .61).

Formulas and design (Korean): [docs/multiview_formulas.md](docs/multiview_formulas.md) · [docs/multiview_design.md](docs/multiview_design.md)

## System architecture

```mermaid
flowchart LR
  A["News articles<br/>title · body · published at"] --> C["Input contract<br/>search.json · bodies.jsonl"]
  B["Comments · replies<br/>time · likes · dislikes"] --> C
  C --> D["Adapter<br/>your collector → contract"]
  D --> E["Validation<br/>validate_input.py"]
  E --> F["Base files · embeddings<br/>build_base · embed"]
  F --> G["Indices<br/>reach · participation · conflict · emotion · demand"]
  G --> H["Issue aggregation<br/>issue_* · trend"]
  H --> I["Screen data<br/>multiview_ui_data"]
  I --> J["Server UI / HTML snapshot"]
  I --> K["JSON results"]
```

The order is data → contract → validation → embeddings → indices → issue aggregation → screen/JSON. Each step is a standalone script, with its input, output and command in the top docstring.

## Usage flow

1. **Setup** — `pip install -r requirements.txt`
2. **Connect data** — copy [adapters/template.py](adapters/template.py) and turn your collector's output into the contract format.
3. **Validate** — `python pipeline/validate_input.py <topic folder>` (must report 0 errors)
4. **Run** — whole flow on synthetic input: `bash examples/run_synthetic.sh`. For real data, follow the docstring of each step file.
5. **View** — `SPLIT_DIR=cache/spread_synth python pipeline/multiview_ui.py` → http://localhost:8800. Without a server, see [examples/demo.html](examples/demo.html).

Embedding and LLM steps read `OPENROUTER_API_KEY`. Some steps use an OpenAI-compatible server (`SIMPLE_LLM_BASE`, key `DASHSCOPE_API_KEY`). Costly steps are cached, so re-running with the same input costs nothing.

## Data sources

| Source | What it gives | Why |
|---|---|---|
| Articles | Title · body · published at · outlet | What the press covered and how much (agenda · spread) |
| Comments | Time · likes · dislikes · replies | How readers responded (participation · conflict · emotion · demand) |

Articles alone lose the response; comments alone lose the context. Putting both on the same time axis lets you read the gap between coverage and reaction.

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

## What the next person can pick up

This list is a reproduction and extension checklist.

- **Generalisation.** Developed on four political-news topics. Whether the rules carry over to other topics, outlets or societies still needs checking.
- **Representativeness.** News is not society, and comments are not public opinion. Correcting portal, search-term and commenter bias, and combining with surveys or other outlets, is still open. Older adults and non-users are especially missing.
- **Unit separation.** Article-level indices (reach) and comment-level indices (participation, conflict, emotion, demand) sit in one screen. Separating them and recombining them is the next step.
- **Validation.** Some indices are exploratory grade, and universality and praise-and-blame are at the design stage. Raising agreement with human labels, and reporting indices that fail to produce values, remain.
- **Display.** Showing confidence intervals on every value, and using a different graph per view, is the next step.
- **Policy change.** Since 2026 some portals show political-section comments only newest-first and hide some. Comparability of data from that period needs a separate check.

## License

Code: [Apache License 2.0](LICENSE). Documents: [CC BY 4.0](LICENSE-docs.md). For external resources and data terms, see [NOTICE.md](NOTICE.md) (Korean).
