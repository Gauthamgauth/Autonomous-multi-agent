# Autonomous Competitive Intelligence Agent

**[▶ Live demo](https://competitive-intel-agents.streamlit.app/)**

Give it a goal like *"Compare Slack and Microsoft Teams pricing for a 10-person startup"*, and a team of agents will:

1. find each company's **official website**,
2. research the question on the open web **and** on the official sites,
3. read the **official pricing page** into a strict schema,
4. tag every claim **VERIFIED** (official site), **LIKELY** (third-party) or **UNCERTAIN** (no or conflicting sources),
5. calculate **which company is cheaper for your team size, and by how much**. The maths runs in plain Python, not the LLM.

Built with LangGraph, GPT-4o-mini, Tavily, FastAPI, Streamlit and LangSmith.

## Architecture

```mermaid
flowchart LR
    G[Goal] --> R[Resolver<br/>official domains]
    R --> P[Planner<br/>sub-questions]
    R --> PR[Pricing<br/>official pricing page → schema]
    P --> RS[Researcher<br/>open web + official sites<br/>cross-encoder rerank]
    RS --> V[Verifier<br/>per-claim confidence tags]
    V --> W[Writer]
    PR --> W
    W --> OUT[Report + cost table]
```

The pricing branch runs **in parallel** with planning and research. The writer waits for both.

| Agent | What it does |
|---|---|
| Resolver | Finds each company's official website (LLM guesses, code confirms) |
| Planner | Splits the goal into up to 4 searchable sub-questions |
| Researcher | Searches the open web and the official sites, cites sources by number |
| Verifier | Tags every claim VERIFIED / LIKELY / UNCERTAIN, checked by code guardrails |
| Pricing | Reads official pricing pages into a schema (only when the goal asks about price) |
| Writer | Writes the report; code removes bad tags and appends the cost table |

### Design decisions

| Problem | Decision |
|---|---|
| LLMs misattribute sources | The researcher only sees `[REF:n]` numbers. Domains are added back **in code** from the real URLs. |
| An LLM might label a blog as "official" | PRIMARY/SECONDARY labels are recomputed in code before the verifier runs (input guardrail). Any `[VERIFIED: x]` tag for a non-official `x` is downgraded afterwards (output guardrail). |
| Most claims ending up LIKELY (unconfirmed) | Every question is also searched **restricted to the official domains** (`include_domains`), official results get a rerank boost, and pricing is read from the **full official pricing page**. |
| Aliases such as notion.so vs notion.com, or subdomains | `same_org()` matches registrable domains, handles two-part suffixes (`co.uk`) and recognises the same brand on sibling TLDs. |
| LLMs are bad at arithmetic | The LLM only extracts prices into a Pydantic schema. Seat minimums, plan caps, annual vs monthly billing and savings are computed and unit-tested in `pricing.py`. |
| Runaway cost | Each run gets its **own** `RunTracker` with a hard budget (HTTP 402 when exceeded), plus Tavily credit accounting. No global state, so concurrent users can't affect each other. |
| Hung searches | Every Tavily call has a timeout and returns `[]` rather than letting the model invent a fallback. |

## Quick start

```bash
pip install -r requirements-dev.txt   # includes reranker + tests; requirements.txt is the lean deploy set
cp .env.example .env              # add OPENAI_API_KEY and TAVILY_API_KEY

streamlit run streamlit_app.py    # demo UI
uvicorn api:app --reload          # REST API -> http://127.0.0.1:8000/docs
python -m ci_agent.react_baseline "Compare Slack and Teams pricing"   # single-agent baseline
```

## Evaluation

There are three layers, each run separately:

| Layer | What | Cases | Cost |
|---|---|---|---|
| Unit tests (`pytest`) | Domains, guardrails, cost calculator, tracker, nodes with fake LLM/search, the scorer itself, adversarial guardrail attacks | **208** | free, ~2s |
| Verifier eval | The **real** verifier on ground-truth findings across 24 companies and 12 industries: contradictions, mislabeled sources, lookalike domains, prompt injection, monthly vs annual, multi-claim findings | **108** | ~$0.03 per repeat |
| End-to-end eval | Full pipeline on 15 real goals. Measures domain resolution, VERIFIED ratio, pricing coverage, invalid VERIFIED tags (must be 0), cost and latency | **15** | ~$0.01 + ~15 Tavily credits per goal |

```bash
pytest                                            # unit tests
python evals/run_verifier_eval.py --repeats 3     # LLM verifier, stability over 3 runs
python evals/run_verifier_eval.py --no-guardrails # ablation: prompt only, no code guardrails
python evals/run_e2e_eval.py --limit 3            # first 3 real goals
```

Verifier cases are generated from rule templates in `evals/build_verifier_cases.py`. Add a company or template there and re-run it. Results are saved to `evals/results/` and each run is compared with the previous one.

### Results

**Verifier eval** (108 cases, gpt-4o-mini)

| Version | Pass rate |
|---|---|
| Prompt only (no code guardrails) | 79.6% (86/108) |
| With guardrails, first run | 93.5% (101/108) |
| After fixing the 7 failures (2 new guardrails) | 99.7% – 100% (two runs × 3 repeats, 648 calls) |

The last two guardrails were designed from failures in this eval, so the final score is not fully independent. `tests/test_guardrails_hard.py` (attack cases written before those fixes) is the independent check.

**End-to-end eval** (15 pricing goals)

| Metric | Value |
|---|---|
| Goals passed | 14/15 (E11: agent chose freshdesk.com, the eval expected freshworks.com) |
| Invalid VERIFIED tags | **0** |
| Claims VERIFIED on official sites | 37% |
| Pricing plans from official pages | 76% |
| Avg cost per run | $0.0055 LLM + 13.6 Tavily credits |
| Avg latency | 37 s |

**Unit tests:** 208 passed.

## Project layout

```
├── ci_agent/
│   ├── config.py          all tunables (env-overridable)
│   ├── tracking.py        per-run budget + Tavily credit tracking
│   ├── domains.py         domain parsing, same-org matching, official-site picking
│   ├── guardrails.py      REF substitution, label correction, tag downgrades, tag stats
│   ├── llm.py             the only place LLM calls happen (cost tracked)
│   ├── search.py          Tavily search/extract with timeouts
│   ├── rerank.py          cross-encoder rerank + official-domain boost
│   ├── pricing.py         pricing schema + cost calculator + comparison table
│   ├── verifier.py        verifier prompt + guardrails (shared with the eval)
│   ├── nodes.py           the agent nodes
│   ├── graph.py           LangGraph wiring, run_pipeline / stream_pipeline
│   └── react_baseline.py  single ReAct agent, for comparison
├── evals/                 eval cases (JSONL) + runners + scorer
├── tests/                 offline pytest suite
├── api.py                 FastAPI
└── streamlit_app.py       demo UI
```

## Limitations

- **JavaScript pricing pages** (e.g. Zoom) can't be read by Tavily Extract, so those plans fall back to third-party sources and are tagged LIKELY. A headless browser (Playwright) is the next step.
- **List prices only**: taxes, regional pricing, discounts, add-ons and per-transaction fees are not modelled.
- **Products inside a large company's domain** (Microsoft Teams on microsoft.com): the pricing agent can pick up another product's pricing page (e.g. Microsoft Defender or Teams Phone), so the cost table may compare the wrong product. Price checks confirm a price is on the page, not which product it belongs to.
- **Official pages can rank below third-party pages**, and products inside a large domain (Google Meet, Confluence) get fewer VERIFIED claims.
- **Companies whose domain also hosts user content** (GitHub, Amazon) are never treated as official, so their products (e.g. GitHub Copilot) only get LIKELY claims. Trusting the whole domain would mark any user's repo or listing as VERIFIED.
- **Guardrails protect trust labels, not content**: a misleading third-party page can still add a wrong claim, but it is tagged LIKELY, never VERIFIED.
- **LLM variance**: sub-questions and the recommendation's wording vary between runs.
- Official-site resolution is deliberately strict: if no matching domain is found, that company's claims can only reach LIKELY. A wrong "official" site would be worse.