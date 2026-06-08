# Temporal KGQA

Tools for generating and evaluating a **temporal-reasoning** Knowledge Graph
Question Answering (KGQA) dataset over [Wikidata](https://www.wikidata.org).
Adapted from the [KGQAGen](https://github.com/) pipeline, but specialised so
that only **genuine temporal reasoning** questions are produced and kept —
ordering, comparison and interval logic such as:

- earliest / latest / most recent
- first / last
- before / after
- during / between
- date comparison and temporal ordering over candidate entities
- temporal set intersection (e.g. *"the most recent film in which X and Y both appear"*)

Plain date-filter questions (e.g. *"Which work was published in 1729?"*) are
**not** temporal reasoning and are explicitly rejected at every stage.

## Files

| File | Role |
|------|------|
| `temporal_kgqa_generator.py` | **Generator** — walks Wikidata from seed QIDs, collects temporal subgraphs, prompts an LLM for temporal questions + proof, then generates a temporal SPARQL query. |
| `temporal_kgqa_evaluator.py` | **Evaluator / cleaner** — strictly validates temporal quality (question type, ordering/comparison, SPARQL temporal operator + direction, proof predicates, low-quality patterns), executes the SPARQL on Wikidata, matches the answer, and repairs/skips as needed. |
| `temporal_generator.py`, `temporal_evaluator.py` | Unmodified KGQAGen base files kept for reference. |

## Pipeline

```bash
# 1) generate temporal questions from seeds (data/raw/seed.csv, "qid" column)
python3 temporal_kgqa_generator.py
#    -> data/dataset/gen_data_temporal.json   (JSONL)

# 2) validate & clean into the final temporal dataset
python3 temporal_kgqa_evaluator.py
#    -> data/dataset/data_temporal.jsonl
```

## Configuration

The LLM runs through an OpenAI-compatible endpoint (e.g. a local vLLM server).
Configure via environment variables (a `.env` file is loaded automatically):

| Variable | Default | Purpose |
|----------|---------|---------|
| `OPENAI_BASE_URL` | `http://127.0.0.1:8000/v1` | OpenAI-compatible API base URL |
| `OPENAI_API_KEY` | `dummy` | API key (any value for local servers) |
| `OPENAI_MODEL` | `kgqagen-local` | model id for question generation |
| `MODEL_SPARQL` | `kgqagen-local` | model id for SPARQL generation |
| `DEPTH`, `BRANCH_FACTOR`, `MAX_TRIPLES`, `MAX_FRONTIER` | — | generator graph-walk limits |
| `STRICT_ANSWER_MATCH` | `1` | evaluator: exact answer-set match (vs subset) |
| `MAX_RESULTS`, `MAX_REPAIR` | `10`, `2` | evaluator result-size cap / SPARQL repair attempts |

> The evaluator is intentionally strict — it rejects many entries by design.
> The goal is quality (real temporal reasoning), not quantity.

## Requirements

Python 3.8+, and: `openai`, `requests`, `python-dotenv`, `tqdm`.

```bash
pip install openai requests python-dotenv tqdm
```
