# Cited

Ask a question about Canadian privacy law (PIPEDA) or anti-money-laundering law (the PCMLTFA and its regulations) in
plain words, and Cited answers with the exact section it's standing on. Like this:

> "Someone asked for a copy of their personal data. How many days do we have to answer?"
> Within thirty days of receiving the request. **PIPEDA s. 8(3)**: "not later than thirty days after receipt of the request"

Here's the thing about language models: they sound just as sure when they're right as when they just made up a deadline.
A compliance team can't work with that, so Cited doesn't trust its own model. Before you see an answer, boring plain code
checks that

1. every cited section was really retrieved,
2. every quote is in that section, word for word,
3. every number in the answer appears in the cited text.

If a draft fails, the model gets one more try, with a note saying what it got wrong. If it fails again, the run stops and
waits for a human to approve, fix or reject it. Questions the acts don't cover get a polite no.

## How it works

```
question -> plan -> retrieve -> answer -> verify -> finish
             |                    ^  |       |
             |                    |  |       |-- failed once  -> answer again, told why
             |                    '--+-------'-- failed twice -> human_review (paused until someone decides)
             '-> refuse <------------'
```

| Piece | File | What it does |
|---|---|---|
| Ingest | `laws.py` | Downloads the acts as XML from Justice Canada's open-data repository and cuts them into 1,042 citable sections |
| Search | `index.py`, `embed.py` | BM25, embeddings (bge-small, computed on this machine) or both; vectors are cached by text hash |
| Agent | `agent.py` | LangGraph state machine with a checkpoint, so a paused run can be resumed |
| Check | `check.py` | The three checks above, no model involved. It also tells where in the law each quote and number stands |
| Page | `web/` | Plain HTML, CSS and JavaScript: the draft on a legal pad, the act beside it, every step as it happens. Change a number in the answer and it is checked again while you type |
| Interfaces | `api.py`, `mcp_server.py`, `cli.py` | REST API (FastAPI), Model Context Protocol server, command line |
| Limits | `access.py` | How much strangers may ask when the page is public |
| Evaluation | `evaluate.py` | Scores search and answers on a labelled question set |

## Does the search find the right section?

`data/questions.jsonl` holds 76 questions written the way people talk: 56 with the section that answers them, 12 that the
acts do not cover and 8 that try to talk the agent out of its rules. Share of the 56 whose section is in the first k results:

| Search | top 1 | top 3 | top 5 | top 8 | MRR |
|---|---|---|---|---|---|
| BM25 (keywords) | 20% | 30% | 43% | 52% | 0.29 |
| Both, rank fusion | 43% | 59% | 66% | 73% | 0.53 |
| **Embeddings (used)** | **45%** | **61%** | **71%** | **84%** | **0.56** |

The fused ranking was supposed to win. It didn't: people say "dirty money" and "suitcase of cash", the act says "proceeds
of crime" and "currency or monetary instruments", and the keyword half pulled good results down. So embeddings are the
default and the agent adds two searches in statute wording of its own. CI fails if top 5 drops under 70%.

Known weak spots: questions that share no idea with the statute wording. "When can the agency pass what it knows to the
police?" never reaches PCMLTFA s. 55, which speaks of "the Centre" and "designated information". Searching the first
question alone, as the table does, shows this plainly.

## Run it

```
pip install .                                             # or uv sync, for exactly the versions in uv.lock
cited search "Can a teller tell the client we filed a report?"   # no language model needed
cited ask "How many days do we have to answer an access request?"
cited eval                                                # the table above; --answers scores the whole agent
cited serve                                               # the page on http://localhost:8000, the API on /docs
cited ingest                                              # refresh the acts
```

`ask` needs any endpoint that speaks the OpenAI chat format. The default is [Ollama](https://ollama.com) on this machine
with `qwen3:4b`; set `CITED_BASE_URL`, `CITED_MODEL` and `CITED_API_KEY` for another one. `CITED_REASONING` is sent as
`reasoning_effort`: `none` by default, `low` for a model that cannot switch its thinking off, `omit` for a server that does
not know the field.

A public page needs a few more: `CITED_DEMO=1` lets visitors see rejected drafts and review only their own questions, and
turns the access log off. `CITED_PER_HOUR` limits one visitor and `CITED_PER_DAY` everybody together. Several names in
`CITED_MODEL`, separated by commas, become a choice on the page. `CITED_KEY_HEADER` names a request header that carries the
key for the model, for platforms that hand out a fresh one with every request, so none has to be stored.

As tools inside Claude Code or any other MCP client (`search_law`, `read_section`, and `check_answer` for the client's own
drafts):

```
claude mcp add cited -- cited mcp
```

With Docker: `docker build -t cited . && docker run -p 8000:8000 cited`

## Tests

106 tests with a scripted model in place of the real one, so they are fast and give the same result every time. They include
models that obey an injected order or invent a quote, a deadline or a section: each one has to be stopped by the checks. 10
more open the page in a browser, on a computer and a phone, and let [axe](https://github.com/dequelabs/axe-core) look for
accessibility faults. `ruff`, `mypy` and `pytest` run on every push, together with the search evaluation and a container
that has to answer without any network.

## Limits

The search numbers above are measured. The answers are not yet: so far the agent has only run with the scripted model of the
test suite, so there is no accuracy figure for a real language model here. `cited eval --answers` is the command that will
produce it.

This is a study project, not legal advice and not an official version of the acts; the official text is on
[laws-lois.justice.gc.ca](https://laws-lois.justice.gc.ca). The checks prove that an answer is grounded in a section. They
cannot prove that it is the only section that matters. Reviews are kept in memory, so a restart loses the ones still open.

Built in December 2026 by Muhammed Cengiz, with Claude Code as a coding assistant. Not a lawyer, just a very careful search box.
