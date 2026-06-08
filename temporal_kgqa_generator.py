"""
temporal_kgqa_generator.py

Temporal-only KGQA dataset generator (derived from KGQAGen generator.py).

This generator produces ONLY temporal-reasoning questions over Wikidata, i.e.
questions whose answer requires ORDERING, COMPARISON or INTERVAL logic over
dates, such as:
  - earliest / latest / most recent
  - first / last
  - before / after
  - during / between
  - date comparison
  - temporal ordering over candidate entities
  - temporal set intersection (e.g. "the most recent movie in which X and Y
    both appear")

Plain "date-filter" questions (e.g. "Which work was published in 1729?") are
NOT temporal reasoning and are explicitly rejected by both the prompt and the
`is_temporal_sparql` validator.

The working infrastructure from the original generator (local vLLM /
OpenAI-compatible client, Wikidata SPARQL endpoint, retry/backoff, label
preloading, output path) is kept intact. Only the prompts, graph expansion,
triple pruning and temporal validation are temporal-specific.
"""

import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
import os
import csv
import json
import time
import logging
from datetime import datetime
from pathlib import Path
import re
import requests
from openai import OpenAI
import dotenv
from typing import Set, Tuple, List, Dict, Optional
from tqdm import tqdm


dotenv.load_dotenv()

OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1")
OPENAI_KEY = os.getenv("OPENAI_API_KEY", "dummy")

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "kgqagen-local")
MODEL_SPARQL = os.getenv("MODEL_SPARQL", "kgqagen-local")

client = OpenAI(
    api_key=OPENAI_KEY,
    base_url=OPENAI_BASE_URL,
)


TIMESTAMP     = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
BASE_DIR      = Path("data")
LOG_DIR       = BASE_DIR / "logs"
OUTPUT_DIR    = BASE_DIR / f"dataset"
SEED_CSV      = Path("data/raw/seed.csv")
# Separate output file so this does not clobber the original generator output.
# Name matches the temporal evaluator's expected input (gen_data_temporal.json).
DATASET_FILE  = OUTPUT_DIR / "gen_data_temporal.json"

# Constants
DEPTH         = int(os.getenv("DEPTH", 10))
BRANCH_FACTOR = int(os.getenv("BRANCH_FACTOR", 15))
# Max triples sent to the LLM per hop (context-budget guard, requirement 7).
MAX_TRIPLES   = int(os.getenv("MAX_TRIPLES", 150))
# Max neighbours expanded when we fall back to the generic frontier
# (requirement 6: do not blindly expand the whole next_frontier).
MAX_FRONTIER  = int(os.getenv("MAX_FRONTIER", 20))
# Retries for the LLM calls before a seed is skipped (requirement 8).
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", 4))


SPARQL_ENDPOINT = "https://query.wikidata.org/sparql"
SPARQL_HEADERS  = {
    "Accept": "application/sparql-results+json",
    "User-Agent": "QuestionOnGraph/1.0 (your email)"
}

WIKIDATA_API   = "https://www.wikidata.org/w/api.php"

# ---------------------------------------------------------------------------
# Temporal property vocabulary
# ---------------------------------------------------------------------------
# These properties carry the date/time information that temporal reasoning is
# built on. They are NEVER treated as noise (requirement 4).
TEMPORAL_PROPS: Set[str] = {
    "P577",   # publication date
    "P571",   # inception
    "P585",   # point in time
    "P580",   # start time
    "P582",   # end time
    "P569",   # date of birth
    "P570",   # date of death
    "P1619",  # date of official opening
    "P576",   # dissolved, abolished or demolished date
    "P2031",  # work period (start)
    "P2032",  # work period (end)
}

# wdt: URIs used inside the temporal expansion VALUES clause.
TEMPORAL_VALUES = " ".join(f"wdt:{p}" for p in sorted(TEMPORAL_PROPS))

# Meaningful, non-temporal relational predicates that help connect entities
# and form the *relational constraint* part of a temporal question
# (requirement 7 prioritisation).
RELATIONAL_PROPS: Set[str] = {
    "P161",  # cast member
    "P57",   # director
    "P58",   # screenwriter
    "P50",   # author
    "P800",  # notable work
    "P166",  # award received
    "P136",  # genre
    "P495",  # country of origin
    "P17",   # country
    "P27",   # country of citizenship
    "P170",  # creator
}

# wdt: URIs for the relational predicates above. Bounding the predicate with a
# VALUES clause keeps the temporal expansion queries off the slow
# unbound-predicate scan path (avoids WDQS timeouts on high-degree seeds).
RELATIONAL_VALUES = " ".join(f"wdt:{p}" for p in sorted(RELATIONAL_PROPS))

# External-ID / media / noise properties that contribute nothing to temporal
# reasoning (requirements 4 & 5). Temporal properties are removed from this set
# defensively at the end.
EXTERNAL_ID_NOISE: Set[str] = {
    "P214", "P227", "P244", "P268", "P269", "P345", "P646", "P691",
    "P213", "P435", "P856", "P373", "P18", "P10", "P51", "P31",
    "P1855", "P4835", "P5829", "P4097",
}

NOISE_PROPS: Set[str] = {
    "P18", "P94", "P41", "P154", "P109", "P373",   # images
    "P79", "P10", "P1651", "P11731", "P6456",      # video
    "P51", "P989", "P443", "P7501",                # audio
    "P31",     # instance of
    "P941",    # inspired by
    "P737",    # influenced by
} | EXTERNAL_ID_NOISE

# Safety: temporal properties must never be filtered out (requirement 4).
NOISE_PROPS -= TEMPORAL_PROPS

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
TEMPORAL_QUESTION_PROMPT = """
You are given a small set of RDF triples from **Wikidata**.

Format: Each triple is a 3-item array:
  [ "<English label> (<Q-ID>)", "<predicate label> (<P-ID>)", "<English label / date / literal> (<Q-ID or literal>)" ]

Triples:
    {triples}

Your ONLY task is to decide whether this subgraph supports a genuine
**TEMPORAL-REASONING** question for a knowledge graph question answering (KGQA)
benchmark, and if so, to write exactly one such question.

================ WHAT COUNTS AS TEMPORAL REASONING ================
A temporal-reasoning question REQUIRES ordering, comparison, or interval logic
over dates. Valid temporal operations are:
  - earliest / latest / most recent
  - first / last
  - before / after
  - during / between
  - older / younger
  - longer / shorter duration
  - overlapping date intervals
  - temporal ordering over several candidate entities
  - temporal set intersection (e.g. "the most recent work shared by X and Y")

GOOD example (temporal reasoning):
  "What is the most recent movie in which Brad Pitt and Scarlett Johansson
   both appear?"
  Why this is temporal: you must (1) find Brad Pitt's films, (2) intersect with
  Scarlett Johansson's films, (3) read each shared film's release date,
  (4) sort by date, (5) pick the most recent.

================ WHAT IS NOT TEMPORAL REASONING ================
Plain DATE-FILTER lookups are NOT temporal reasoning and MUST be rejected:
  - "Which work was published in 1729?"
  - "Which composition was created on 29 August 1952?"
  - "Which novel by X was published in year Y?"
These only filter on a single fixed date; they involve no ordering, comparison
or interval. Do NOT produce questions like these.

================ HARD RULES (a valid question must satisfy ALL) ================
1. The question MUST require a temporal operation from the valid list above
   (ordering / comparison / interval). It MUST NOT be answerable by a single
   fixed-date filter.
2. The `proof` MUST contain at least one TEMPORAL predicate. Temporal predicates
   are exactly:
     P577 publication date        P571 inception          P585 point in time
     P580 start time              P582 end time           P569 date of birth
     P570 date of death           P1619 date of official opening
     P576 dissolved/abolished/demolished date
     P2031 work period start      P2032 work period end
3. The `proof` MUST ALSO contain at least one NON-temporal RELATIONAL constraint
   (e.g. cast member, author, director, country, award), so the answer is not a
   bare date lookup.
4. The `proof` should contain at least 2 connected triples (sharing an entity),
   so the reasoning is multi-step.
5. The answer MUST NOT be obtainable by a single direct attribute lookup. It
   must follow from ordering / comparing / intersecting over dates.
6. Each candidate/answer entity must be a concrete instance-level entity
   (e.g. Q7186 Marie Curie), never a generic class (Q5 human, Q11424 film) and
   never "instance of" / "subclass of".
7. Phrase the question naturally, self-contained, as if the user has no access
   to any dataset. Do NOT use phrases like "from the given data", "among these
   entities", "according to the triples", "which of the following".

================ OUTPUT ================
Output **strict JSON only** — no commentary, no markdown fences.

If NOT sufficient for a temporal question, select 3-5 promising candidate QIDs
from the current triples (entities that likely have dated, relational
neighbours worth exploring) for the next exploration step:
{{
    "sufficient": false,
    "candidate": ["Q...", "Q...", "Q..."]
}}

If sufficient, return:
{{
  "sufficient": true,
  "question": "<natural-language temporal question>",
  "answer": ["<answer-label (QID)>", "..."],
  "proof": [
    ["<label (QID)>", "<predicate label (PID)>", "<label/date/literal (QID or literal)>"],
    ...
  ]
}}

================ EXAMPLES ================
Example A (GOOD — temporal set intersection + most recent):
Triples:
[
  ["Maria (Q...)", "cast member (P161)", "Brad Pitt (Q35332)"],
  ["Maria (Q...)", "cast member (P161)", "Scarlett Johansson (Q40523)"],
  ["Maria (Q...)", "publication date (P577)", "2014-01-01T00:00:00Z"],
  ["Her (Q...)", "cast member (P161)", "Scarlett Johansson (Q40523)"],
  ["Her (Q...)", "publication date (P577)", "2013-01-01T00:00:00Z"]
]
Output:
{{
  "sufficient": true,
  "question": "What is the most recent film featuring both Brad Pitt and Scarlett Johansson?",
  "answer": ["Maria (Q...)"],
  "proof": [
    ["Maria (Q...)", "cast member (P161)", "Brad Pitt (Q35332)"],
    ["Maria (Q...)", "cast member (P161)", "Scarlett Johansson (Q40523)"],
    ["Maria (Q...)", "publication date (P577)", "2014-01-01T00:00:00Z"]
  ]
}}

Example B (GOOD — earliest among an author's works):
Triples:
[
  ["Pride and Prejudice (Q170583)", "author (P50)", "Jane Austen (Q36322)"],
  ["Pride and Prejudice (Q170583)", "publication date (P577)", "1813-01-28T00:00:00Z"],
  ["Sense and Sensibility (Q170446)", "author (P50)", "Jane Austen (Q36322)"],
  ["Sense and Sensibility (Q170446)", "publication date (P577)", "1811-01-01T00:00:00Z"]
]
Output:
{{
  "sufficient": true,
  "question": "Which was the first novel published by Jane Austen?",
  "answer": ["Sense and Sensibility (Q170446)"],
  "proof": [
    ["Sense and Sensibility (Q170446)", "author (P50)", "Jane Austen (Q36322)"],
    ["Sense and Sensibility (Q170446)", "publication date (P577)", "1811-01-01T00:00:00Z"],
    ["Pride and Prejudice (Q170583)", "author (P50)", "Jane Austen (Q36322)"]
  ]
}}

Example C (REJECT — single date filter, NOT temporal reasoning):
Triples:
[
  ["A Tale of a Tub (Q...)", "author (P50)", "Jonathan Swift (Q42831)"],
  ["A Tale of a Tub (Q...)", "publication date (P577)", "1704-01-01T00:00:00Z"]
]
This only supports a fixed-date filter ("published in 1704"), so it is NOT
temporal reasoning. Return candidates to explore further:
{{
  "sufficient": false,
  "candidate": ["Q42831"]
}}
"""

TEMPORAL_SPARQL_PROMPT = """
You are given:
- Triples (Entity and predicate strings are "Label (ID)"): {triples}
- Question: "{question}"
- Answer list: {answer}

The question is a TEMPORAL-REASONING question. Write the **simplest valid
SPARQL for Wikidata (WDQS)** that yields exactly the answers AND that performs
the required temporal operation.

================ TEMPORAL RULES (MANDATORY) ================
The query MUST contain an explicit temporal operator. Writing a date triple
alone is NOT enough. Choose the operator that matches the question:
  - "most recent" / "latest" / "last":   ORDER BY DESC(?date) LIMIT 1
  - "earliest" / "first" / "oldest":      ORDER BY ASC(?date)  LIMIT 1
  - "before X":                           FILTER(?date < "<X>"^^xsd:dateTime)
  - "after X":                            FILTER(?date > "<X>"^^xsd:dateTime)
  - "between A and B" / "during":         FILTER(?date >= "<A>"^^xsd:dateTime && ?date <= "<B>"^^xsd:dateTime)
  - "min / max date" (aggregate):         MIN(?date) / MAX(?date)
  - comparing two entities' dates:        FILTER(?date1 < ?date2)
So the final query MUST use at least one of:
ORDER BY ... LIMIT, MIN(?date)/MAX(?date), or FILTER(...) with < or >, on a
date variable typed/compared as xsd:dateTime.

================ GENERAL RULES ================
1. Extract Q-IDs (Qxxxx) and P-IDs (Pxxxx) from the triple strings and use:
     wd:Qxxxx   for entities
     wdt:Pxxxx  for direct predicates
2. Bind the relevant date(s) to a ?date variable and apply the temporal operator.
3. For "set intersection" questions, repeat the relational triple for each
   required entity (e.g. ?work wdt:P161 wd:Qa . ?work wdt:P161 wd:Qb .) then
   order/filter by ?date.
4. Keep it minimal: no OPTIONAL or extra FILTERs beyond what the temporal logic
   needs.
5. End with exactly one SERVICE wikibase:label clause for English labels.
6. Return a **single JSON object**, no extra explanation, no markdown:
{{
  "sparql": "<SPARQL query here>"
}}

================ EXAMPLES ================
Example 1 ("most recent" + set intersection):
Question: "What is the most recent film featuring both Brad Pitt and Scarlett Johansson?"
Output:
{{
  "sparql": "SELECT ?work ?workLabel ?date WHERE {{ ?work wdt:P161 wd:Q35332 . ?work wdt:P161 wd:Q40523 . ?work wdt:P577 ?date . SERVICE wikibase:label {{ bd:serviceParam wikibase:language \\"en\\" . }} }} ORDER BY DESC(?date) LIMIT 1"
}}

Example 2 ("first / earliest" among an author's works):
Question: "Which was the first novel published by Jane Austen?"
Output:
{{
  "sparql": "SELECT ?work ?workLabel ?date WHERE {{ ?work wdt:P50 wd:Q36322 . ?work wdt:P577 ?date . SERVICE wikibase:label {{ bd:serviceParam wikibase:language \\"en\\" . }} }} ORDER BY ASC(?date) LIMIT 1"
}}

Example 3 ("before" comparison):
Question: "Which works by Jonathan Swift were published before 1726?"
Output:
{{
  "sparql": "SELECT ?work ?workLabel ?date WHERE {{ ?work wdt:P50 wd:Q42831 . ?work wdt:P577 ?date . FILTER(?date < \\"1726-01-01T00:00:00Z\\"^^xsd:dateTime) SERVICE wikibase:label {{ bd:serviceParam wikibase:language \\"en\\" . }} }}"
}}
"""


# ---------------------------------------------------------------------------
# Setup / IO
# ---------------------------------------------------------------------------
def setup_dirs_and_logging():
    for d in (LOG_DIR, OUTPUT_DIR):
        d.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    DATASET_FILE.touch(exist_ok=True)
    logging.basicConfig(
        filename=LOG_DIR / f"run_temporal_{TIMESTAMP}.log",
        level=logging.INFO,
        format="%(asctime)s — %(levelname)s — %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )


def load_seeds(single: bool) -> List[str]:
    with open(SEED_CSV, newline="", encoding="utf-8") as fp:
        reader = csv.DictReader(fp)
        qids = [row["qid"].strip() for row in reader if row.get("qid")]
    return qids[:1] if single and qids else qids


_label_cache: Dict[str, str] = {}


def extract_id(token: str) -> str:
    m = re.match(r'^"(.*)"(?:\^\^<?[^>]+>?)?(?:@[a-z]+)?$', token)
    if m:
        return m.group(1)

    if token.startswith("<") and token.endswith(">"):
        uri = token[1:-1].rstrip("/")
        return uri.rsplit("/", 1)[-1]

    if re.fullmatch(r"[QP]\d+", token):
        return token
    return token


def _pid_of(label: str) -> Optional[str]:
    """Extract the trailing (Pxxx) id from a labelled predicate string."""
    m = re.search(r"\((P\d+)\)", label)
    return m.group(1) if m else None


def _qids_of(label: str) -> List[str]:
    """Extract all (Qxxx) ids from a labelled entity string."""
    return re.findall(r"\((Q\d+)\)", label)


def _qids_from_candidates(cands) -> Set[str]:
    """Normalise an LLM candidate list (bare QIDs or 'Label (QID)') to a QID set."""
    out: Set[str] = set()
    for c in cands or []:
        for m in re.findall(r"(Q\d+)", str(c)):
            out.add(m)
    return out


def wikidata_api_get(params: dict, max_retries: int = 8) -> dict:
    params = dict(params)
    params.setdefault("format", "json")
    params.setdefault("maxlag", "5")

    for attempt in range(1, max_retries + 1):
        try:
            r = requests.get(
                WIKIDATA_API,
                params=params,
                headers=SPARQL_HEADERS,
                timeout=60,
                verify=False,
            )

            if r.status_code == 429:
                retry_after = r.headers.get("Retry-After")
                sleep_s = int(retry_after) if retry_after and retry_after.isdigit() else min(120, 10 * attempt)
                logging.warning(f"[Wikidata API 429] Sleeping {sleep_s}s then retrying...")
                time.sleep(sleep_s)
                continue

            if r.status_code in (500, 502, 503, 504):
                retry_after = r.headers.get("Retry-After")
                sleep_s = int(retry_after) if retry_after and retry_after.isdigit() else min(120, 5 * attempt)
                logging.warning(f"[Wikidata API {r.status_code}] Sleeping {sleep_s}s then retrying...")
                time.sleep(sleep_s)
                continue

            r.raise_for_status()
            data = r.json()

            if data.get("error", {}).get("code") == "maxlag":
                retry_after = r.headers.get("Retry-After")
                sleep_s = int(retry_after) if retry_after and retry_after.isdigit() else 10
                logging.warning(f"[Wikidata maxlag] Sleeping {sleep_s}s then retrying...")
                time.sleep(sleep_s)
                continue

            time.sleep(0.3)
            return data

        except requests.exceptions.RequestException as e:
            sleep_s = min(120, 5 * attempt)
            logging.warning(
                f"[Wikidata API error] attempt={attempt}, error={e}. Sleeping {sleep_s}s..."
            )
            time.sleep(sleep_s)

    raise RuntimeError(f"Wikidata API failed after retries. params={params}")


def preload_labels(tokens: List[str], batch_size: int = 50):
    ids = []

    for token in tokens:
        key = extract_id(token)
        if key and re.fullmatch(r"[QP]\d+", key) and key not in _label_cache:
            ids.append(key)

    ids = sorted(set(ids))

    for i in range(0, len(ids), batch_size):
        batch_ids = ids[i:i + batch_size]

        params = {
            "action": "wbgetentities",
            "ids": "|".join(batch_ids),
            "format": "json",
            "props": "labels",
            "languages": "en",
        }

        data = wikidata_api_get(params)
        entities = data.get("entities", {})

        for key in batch_ids:
            ent = entities.get(key, {})
            lbl = ent.get("labels", {}).get("en", {}).get("value") or key
            _label_cache[key] = lbl


def get_label(token: str) -> str:
    key = extract_id(token)

    if not key:
        return token

    # Non-Wikidata IDs or literals (e.g. dates) → just echo back
    if not re.fullmatch(r"[QP]\d+", key):
        return key

    # Wikidata entity/property → look up label with cache
    if key in _label_cache:
        return f"{_label_cache[key]} ({key})"

    params = {
        "action": "wbgetentities",
        "ids": key,
        "format": "json",
        "props": "labels",
        "languages": "en",
    }

    data = wikidata_api_get(params)
    ent = data.get("entities", {}).get(key, {})

    lbl = ent.get("labels", {}).get("en", {}).get("value") or key
    _label_cache[key] = lbl

    return f"{lbl} ({key})"


def run_sparql(query: str, max_retries: int = 8) -> List[dict]:
    for attempt in range(1, max_retries + 1):
        try:
            r = requests.get(
                SPARQL_ENDPOINT,
                params={"query": query, "format": "json"},
                headers=SPARQL_HEADERS,
                timeout=60,
                verify=False,
            )

            if r.status_code == 429:
                retry_after = r.headers.get("Retry-After")
                sleep_s = int(retry_after) if retry_after and retry_after.isdigit() else min(120, 10 * attempt)
                logging.warning(f"[SPARQL 429] Sleeping {sleep_s}s then retrying...")
                time.sleep(sleep_s)
                continue

            if r.status_code in (500, 502, 503, 504):
                retry_after = r.headers.get("Retry-After")
                sleep_s = int(retry_after) if retry_after and retry_after.isdigit() else min(120, 5 * attempt)
                logging.warning(f"[SPARQL {r.status_code}] Sleeping {sleep_s}s then retrying...")
                time.sleep(sleep_s)
                continue

            r.raise_for_status()
            time.sleep(0.5)
            return r.json()["results"]["bindings"]

        except requests.exceptions.RequestException as e:
            sleep_s = min(120, 5 * attempt)
            logging.warning(f"[SPARQL error] attempt={attempt}, error={e}. Sleeping {sleep_s}s...")
            time.sleep(sleep_s)

    logging.error("[SPARQL] Failed after retries, returning empty list.")
    return []


def _safe_sparql(q: str, max_retries: int = 3) -> List[dict]:
    # run_sparql already retries all HTTP / network errors internally and
    # returns [] on exhaustion, so we never need to re-loop here. This guard
    # only protects against a 200-OK body that is missing results/bindings
    # (a deterministic, non-retryable structural error). max_retries is kept
    # for call-site compatibility.
    try:
        return run_sparql(q)
    except (KeyError, TypeError, ValueError) as e:
        logging.warning(f"SPARQL returned an unexpected body: {e}. Returning empty list.")
        return []


# ---------------------------------------------------------------------------
# Graph expansion
# ---------------------------------------------------------------------------
def expand_from_neighbors(
    neighbor_qids: Set[str],
    limit: int = BRANCH_FACTOR,
    max_retries: int = 3
) -> Tuple[List[Tuple[str, str, str]], Set[str]]:
    """Generic 1-hop neighbour expansion (kept from the original generator)."""

    triples: List[Tuple[str, str, str]] = []
    next_frontier: Set[str] = set()

    for q in neighbor_qids:
        q_out = f"""
        SELECT ?p ?o WHERE {{
          wd:{q} ?p ?o .
          FILTER(STRSTARTS(STR(?p), "http://www.wikidata.org/prop/direct/"))
        }} LIMIT {limit}
        """
        for b in _safe_sparql(q_out, max_retries):
            p_uri = b["p"]["value"]
            p = p_uri.rsplit("/", 1)[-1]        # e.g. "P31"
            o_binding = b["o"]
            o = (o_binding["value"].rsplit("/", 1)[-1]
                 if o_binding["type"] == "uri"
                 else o_binding["value"])
            # filter null and noise predicates
            if not p or not o or p in NOISE_PROPS:
                continue
            triples.append((q, p, o))
            if o.startswith("Q"):
                next_frontier.add(o)

        q_in = f"""
        SELECT ?s ?p WHERE {{
          ?s ?p wd:{q} .
          FILTER(STRSTARTS(STR(?p), "http://www.wikidata.org/prop/direct/"))
        }} LIMIT {limit}
        """
        for b in _safe_sparql(q_in, max_retries):
            p_uri = b["p"]["value"]
            p = p_uri.rsplit("/", 1)[-1]
            s_uri = b["s"]["value"]
            s = s_uri.rsplit("/", 1)[-1]
            # filter null and noise predicates
            if not p or not s or p in NOISE_PROPS:
                continue

            triples.append((s, p, q))
            if s.startswith("Q"):
                next_frontier.add(s)
    time.sleep(0.1)
    return triples, next_frontier


def expand_temporal_neighbors(
    neighbor_qids: Set[str],
    limit: int = BRANCH_FACTOR,
    max_retries: int = 3
) -> Tuple[List[Tuple[str, str, str]], Set[str]]:
    """
    Temporal-focused 1-hop expansion (requirement 3).

    Collects, around each seed/candidate entity, the kinds of triples needed to
    *form* a temporal question — i.e. dated, relationally-connected entities.

    Returns raw (subject, predicate, object) tuples in the SAME QID/PID/literal
    form as `expand_from_neighbors`, so the two can be merged and labelled
    together. Dates appear as literal objects (e.g. "2014-01-01T00:00:00Z") and
    pass through the labelling step unchanged.

    Patterns covered:
      A) inbound dated subjects   : ?subj <rel> wd:SEED ; ?subj <tprop> ?date
         (e.g. an actor's dated films, an author's dated works)
      B) outbound dated objects   : wd:SEED ?rel ?obj ; ?obj <tprop> ?date
         (e.g. a person's notable works with dates, awards with dates)
      C) collaboration / co-cast  : ?work <rel> wd:SEED ; ?work <rel> ?other ;
                                     ?work P577 ?date   (temporal set intersection)
      D) the seed's own temporal attributes : wd:SEED <tprop> ?date
         (inception / start / end / dob / dod ...)
      E) awards / positions with a start-end interval, read from STATEMENT
         QUALIFIERS : wd:SEED p:P39|p:P166 ?st ; ?st ps: ?val ;
                      ?st pq:P580|pq:P582|pq:P585 ?date
         (start/end times live on the statement, not as direct wdt: triples)

    To stay off the slow unbound-predicate scan path on WDQS, patterns A and C
    bind ?rel to the curated RELATIONAL_PROPS via a VALUES clause, so the engine
    plans the join from the bounded seed-anchored triple and stops at LIMIT.
    """
    triples: List[Tuple[str, str, str]] = []
    next_frontier: Set[str] = set()
    tlimit = limit * 4  # temporal patterns are more selective; allow more rows

    for q in neighbor_qids:
        # A) inbound dated subjects -------------------------------------------------
        # Both ?rel and ?tprop are bound via VALUES so WDQS can plan the join from
        # the bounded, seed-anchored triple (?subj ?rel wd:SEED) and stop at LIMIT,
        # instead of scanning the seed's full inbound degree across all predicates.
        q_in = f"""
        SELECT ?subj ?rel ?tprop ?date WHERE {{
          VALUES ?rel {{ {RELATIONAL_VALUES} }}
          VALUES ?tprop {{ {TEMPORAL_VALUES} }}
          ?subj ?rel wd:{q} .
          ?subj ?tprop ?date .
        }} LIMIT {tlimit}
        """
        for b in _safe_sparql(q_in, max_retries):
            subj = b["subj"]["value"].rsplit("/", 1)[-1]
            rel = b["rel"]["value"].rsplit("/", 1)[-1]
            tprop = b["tprop"]["value"].rsplit("/", 1)[-1]
            date = b["date"]["value"]
            if not subj or not rel or rel in NOISE_PROPS:
                continue
            triples.append((subj, rel, q))
            triples.append((subj, tprop, date))
            if subj.startswith("Q"):
                next_frontier.add(subj)

        # B) outbound dated objects -------------------------------------------------
        q_out = f"""
        SELECT ?rel ?obj ?tprop ?date WHERE {{
          wd:{q} ?rel ?obj .
          FILTER(STRSTARTS(STR(?rel), "http://www.wikidata.org/prop/direct/"))
          VALUES ?tprop {{ {TEMPORAL_VALUES} }}
          ?obj ?tprop ?date .
        }} LIMIT {tlimit}
        """
        for b in _safe_sparql(q_out, max_retries):
            rel = b["rel"]["value"].rsplit("/", 1)[-1]
            obj = b["obj"]["value"].rsplit("/", 1)[-1]
            tprop = b["tprop"]["value"].rsplit("/", 1)[-1]
            date = b["date"]["value"]
            if not rel or not obj or rel in NOISE_PROPS:
                continue
            triples.append((q, rel, obj))
            triples.append((obj, tprop, date))
            if obj.startswith("Q"):
                next_frontier.add(obj)

        # C) collaboration / co-participation with a date (set intersection) --------
        # ?rel is bound to RELATIONAL_PROPS and the query is anchored on the
        # publication date for selectivity, avoiding the unbound-predicate
        # self-join that would time out on high-degree seeds.
        q_collab = f"""
        SELECT ?work ?rel ?other ?date WHERE {{
          VALUES ?rel {{ {RELATIONAL_VALUES} }}
          ?work wdt:P577 ?date .
          ?work ?rel wd:{q} .
          ?work ?rel ?other .
          FILTER(?other != wd:{q})
          FILTER(isIRI(?other))
        }} LIMIT {tlimit}
        """
        for b in _safe_sparql(q_collab, max_retries):
            work = b["work"]["value"].rsplit("/", 1)[-1]
            rel = b["rel"]["value"].rsplit("/", 1)[-1]
            other = b["other"]["value"].rsplit("/", 1)[-1]
            date = b["date"]["value"]
            if not work or not rel or rel in NOISE_PROPS:
                continue
            triples.append((work, rel, q))
            triples.append((work, rel, other))
            triples.append((work, "P577", date))
            if work.startswith("Q"):
                next_frontier.add(work)
            if other.startswith("Q"):
                next_frontier.add(other)

        # D) the seed's own temporal attributes -------------------------------------
        q_self = f"""
        SELECT ?tprop ?date WHERE {{
          VALUES ?tprop {{ {TEMPORAL_VALUES} }}
          wd:{q} ?tprop ?date .
        }} LIMIT {tlimit}
        """
        for b in _safe_sparql(q_self, max_retries):
            tprop = b["tprop"]["value"].rsplit("/", 1)[-1]
            date = b["date"]["value"]
            triples.append((q, tprop, date))

        # E) award / position intervals via statement qualifiers --------------------
        # Start/end/point-in-time for "position held" (P39) and "award received"
        # (P166) are stored as qualifiers on the statement node, not as direct
        # wdt: triples, so they are unreachable by patterns A-D. We traverse the
        # statement (p: -> ps: value, pq: qualifier dates) and re-emit the
        # qualifier dates as P580/P582/P585 triples attached to the value entity,
        # keeping them connected to the relational constraint.
        q_qual = f"""
        SELECT ?prop ?val ?start ?end ?pit WHERE {{
          VALUES ?prop {{ p:P39 p:P166 }}
          wd:{q} ?prop ?st .
          ?st ?ps ?val .
          FILTER(STRSTARTS(STR(?ps), "http://www.wikidata.org/prop/statement/"))
          FILTER(isIRI(?val))
          OPTIONAL {{ ?st pq:P580 ?start }}
          OPTIONAL {{ ?st pq:P582 ?end }}
          OPTIONAL {{ ?st pq:P585 ?pit }}
          FILTER(BOUND(?start) || BOUND(?end) || BOUND(?pit))
        }} LIMIT {tlimit}
        """
        for b in _safe_sparql(q_qual, max_retries):
            prop = b["prop"]["value"].rsplit("/", 1)[-1]   # P39 / P166
            val = b["val"]["value"].rsplit("/", 1)[-1]
            if not val or prop in NOISE_PROPS:
                continue
            triples.append((q, prop, val))
            if "start" in b:
                triples.append((val, "P580", b["start"]["value"]))
            if "end" in b:
                triples.append((val, "P582", b["end"]["value"]))
            if "pit" in b:
                triples.append((val, "P585", b["pit"]["value"]))
            if val.startswith("Q"):
                next_frontier.add(val)

    # dedup (raw form)
    triples = list({t for t in triples})
    time.sleep(0.1)
    return triples, next_frontier


# ---------------------------------------------------------------------------
# Triple pruning (requirement 7)
# ---------------------------------------------------------------------------
def prune_triples(
    labeled: List[List[str]],
    seed_qid: str,
    max_triples: int = MAX_TRIPLES,
) -> List[List[str]]:
    """
    Score-rank labelled triples and keep the most useful `max_triples` so the
    LLM context does not blow up. Priority:
      + temporal-predicate triples (highest)
      + triples connected to the seed/candidate
      + meaningful relational predicates (cast, author, director, ...)
      - external-ID / noise predicates (pushed out)
    """
    if len(labeled) <= max_triples:
        return labeled

    seed_ids = set(_qids_from_candidates([seed_qid])) or {seed_qid}

    def score(triple: List[str]) -> int:
        s, p, o = triple
        pid = _pid_of(p)
        qids = set(_qids_of(s)) | set(_qids_of(o))
        sc = 0
        if pid and pid in TEMPORAL_PROPS:
            sc += 100
        if seed_ids & qids:
            sc += 40
        if pid and pid in RELATIONAL_PROPS:
            sc += 20
        # a triple whose object is another entity (not a bare literal id) is
        # generally more useful for multi-hop reasoning
        if _qids_of(o):
            sc += 5
        if pid and pid in NOISE_PROPS:
            sc -= 100
        return sc

    ranked = sorted(labeled, key=score, reverse=True)
    return ranked[:max_triples]


# ---------------------------------------------------------------------------
# Temporal SPARQL validation (requirement 10)
# ---------------------------------------------------------------------------
def _date_variables(sparql: str) -> Set[str]:
    """
    Return the (lowercased) SPARQL variable names that are bound by a temporal
    predicate, e.g. the `date` in `?work wdt:P577 ?date`. The conventional
    `?date` is always included as a fallback so the check still works when the
    binding triple is phrased differently than we expect.
    """
    pat = re.compile(
        r"(?:wdt:|ps:|p:|pq:)?(?:" + "|".join(sorted(TEMPORAL_PROPS)) + r")\s+\?(\w+)"
    )
    vs = {m.group(1).lower() for m in pat.finditer(sparql)}
    vs.add("date")
    return vs


def is_temporal_sparql(sparql: str) -> bool:
    """
    Check that a generated SPARQL query actually performs a temporal *operation*
    (ordering / aggregation / range comparison) on a date, rather than a mere
    fixed-date filter. Merely mentioning a date property (P577/P571/...) is NOT
    sufficient (requirement 10).

    To avoid the classic substring-matching pitfalls, this:
      - strips full IRIs (`<http://...>`) so their angle brackets are not
        mistaken for comparison operators, and
      - requires the operator to actually target a *date variable* (the variable
        bound by a temporal predicate), so a label sort like `ORDER BY ?xLabel`
        or a non-date numeric `FILTER(?pop > 1000)` does NOT count.

    Accepted when the query contains, against a date variable:
      - ORDER BY [ASC|DESC](?date)                 -> earliest / latest / first / last
      - MIN(?date) / MAX(?date)                     -> date aggregation
      - ?date </<=/>/>= ... (or a date-vs-date comparison) inside the query
                                                    -> before / after / between
    Note: this is necessarily heuristic; a tight single-day range window can
    still read as a range comparison. The question prompt and the proof-predicate
    guard in main() are the primary defences against date-filter questions.
    """
    if not sparql:
        return False

    # Remove full IRIs first; their <...> must not look like comparisons.
    s = re.sub(r"<[^>]*>", " ", sparql.lower())

    dvs = _date_variables(sparql)
    var_alt = "|".join(re.escape(v) for v in dvs)

    # ORDER BY targeting a date variable (optionally wrapped in ASC()/DESC()).
    if re.search(r"order\s+by\s+(?:asc\s*\(|desc\s*\()?\s*\?(?:" + var_alt + r")\b", s):
        return True

    # MIN()/MAX() aggregation over a date variable.
    if re.search(r"(?:min|max)\s*\(\s*\?(?:" + var_alt + r")\b", s):
        return True

    # Range comparison involving a date variable on either side
    # (before / after / between / date-vs-date).
    if re.search(r"\?(?:" + var_alt + r")\s*(?:<=|>=|<|>)", s):
        return True
    if re.search(r"(?:<=|>=|<|>)\s*\?(?:" + var_alt + r")\b", s):
        return True

    return False


# ---------------------------------------------------------------------------
# JSON cleaning + LLM calls (requirement 8: robust to None / markdown / bad JSON)
# ---------------------------------------------------------------------------
def clean_json_text(text: str) -> str:
    text = text.strip()

    if text.startswith("```"):
        lines = text.splitlines()
        lines = [line for line in lines if not line.strip().startswith("```")]
        text = "\n".join(lines).strip()

    start = text.find("{")
    end = text.rfind("}")

    if start != -1 and end != -1 and end > start:
        text = text[start:end + 1]

    return text


def gen_qa(triples: List[List[str]], max_retries: int = LLM_MAX_RETRIES) -> Optional[Dict]:
    """
    Ask the LLM whether the subgraph supports a temporal question and, if so,
    produce it. Returns the parsed dict, or None if every retry fails (so the
    caller can skip the seed instead of crashing).
    """
    user_content = TEMPORAL_QUESTION_PROMPT.format(
        triples=json.dumps(triples, separators=(", ", ": "))
    )
    for attempt in range(1, max_retries + 1):
        try:
            resp = client.chat.completions.create(
                model=OPENAI_MODEL,
                messages=[
                    {"role": "system",
                     "content": "You are an expert at generating TEMPORAL-reasoning "
                                "Knowledge-Graph questions over Wikidata. You only "
                                "produce questions that require ordering, comparison "
                                "or interval logic over dates."},
                    {"role": "user", "content": user_content},
                ],
            )
            msg = resp.choices[0].message.content
            if msg is None:
                logging.warning(f"[gen_qa] attempt {attempt}: content=None, retrying...")
                time.sleep(2)
                continue
            text = clean_json_text(msg.strip())
            logging.info(f"[gen_qa] attempt {attempt} cleaned response:\n{text}")
            parsed = json.loads(text)
            if not isinstance(parsed, dict):
                logging.warning(
                    f"[gen_qa] attempt {attempt}: parsed JSON is "
                    f"{type(parsed).__name__}, not an object. retrying..."
                )
                time.sleep(2)
                continue
            return parsed
        except json.JSONDecodeError as e:
            logging.warning(f"[gen_qa] attempt {attempt}: JSON parse failed: {e}. retrying...")
            time.sleep(2)
        except Exception as e:
            logging.warning(f"[gen_qa] attempt {attempt}: LLM call failed: {e}. retrying...")
            time.sleep(2)

    logging.error("[gen_qa] giving up after retries; skipping this subgraph.")
    return None


def gen_sparql(proof_triples: List[List[str]],
               question: str,
               answers: List[str],
               max_retries: int = LLM_MAX_RETRIES) -> Optional[str]:
    """
    Generate a temporal SPARQL query for the proof/question. Returns the SPARQL
    string, or None if every retry fails / no 'sparql' key is produced.
    """
    user_content = TEMPORAL_SPARQL_PROMPT.format(
        triples=json.dumps(proof_triples, separators=(", ", ": ")),
        question=question,
        answer=json.dumps(answers, separators=(", ", ": ")),
    )
    for attempt in range(1, max_retries + 1):
        try:
            resp = client.chat.completions.create(
                model=MODEL_SPARQL,
                messages=[
                    {"role": "system",
                     "content": "You are an expert SPARQL engineer for Wikidata. "
                                "You always emit temporal operators (ORDER BY/LIMIT, "
                                "MIN/MAX, or date FILTER comparisons) for temporal "
                                "questions."},
                    {"role": "user", "content": user_content},
                ],
                temperature=0.0,
            )
            msg = resp.choices[0].message.content
            if msg is None:
                logging.warning(f"[gen_sparql] attempt {attempt}: content=None, retrying...")
                time.sleep(2)
                continue
            text = clean_json_text(msg.strip())
            parsed = json.loads(text)
            sparql = parsed.get("sparql")
            if not sparql or not isinstance(sparql, str):
                logging.warning(f"[gen_sparql] attempt {attempt}: missing 'sparql'. retrying...")
                time.sleep(2)
                continue
            return sparql
        except json.JSONDecodeError as e:
            logging.warning(f"[gen_sparql] attempt {attempt}: JSON parse failed: {e}. retrying...")
            time.sleep(2)
        except Exception as e:
            logging.warning(f"[gen_sparql] attempt {attempt}: LLM call failed: {e}. retrying...")
            time.sleep(2)

    logging.error("[gen_sparql] giving up after retries; skipping this question.")
    return None


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
def main():
    setup_dirs_and_logging()
    seeds = load_seeds(single=False)

    id_counter = 1

    # truncate / create the output file
    with open(DATASET_FILE, 'w', encoding='utf-8') as df:
        pass

    for seed in tqdm(seeds, desc="Processing seeds (temporal)"):
        try:
            logging.info(f"Processing seed {seed}")
            frontier: Set[str] = {seed}
            visited: List[Tuple[str, str, str]] = []

            for depth in range(1, DEPTH + 1):
                # generic + temporal expansion, merged and de-duplicated
                nbr_triples, nbr_frontier = expand_from_neighbors(frontier)
                tmp_triples, tmp_frontier = expand_temporal_neighbors(frontier)
                raw_triples = list({*nbr_triples, *tmp_triples})
                next_frontier = nbr_frontier | tmp_frontier

                # batch-label every QID/PID for this hop
                tokens_to_label: List[str] = []
                for s, p, o in raw_triples:
                    tokens_to_label.extend([s, p, o])
                preload_labels(tokens_to_label)

                labeled_new = [
                    (get_label(s), get_label(p), get_label(o))
                    for s, p, o in raw_triples
                ]
                visited.extend(labeled_new)
                visited = list({t for t in visited})

                labeled = [[s, p, o] for s, p, o in visited if s and p and o]
                # context-budget guard
                labeled = prune_triples(labeled, seed, MAX_TRIPLES)
                logging.info(f"Seed {seed} hop {depth}: {len(labeled)} triples to LLM")

                # step 1: ask for a temporal question (or candidates)
                result = gen_qa(labeled)
                if result is None:
                    logging.error(f"[{seed}] gen_qa failed at hop {depth}; skipping seed.")
                    break

                logging.info(f"Seed {seed} hop {depth} sufficient? {result.get('sufficient')}")

                if result.get("sufficient"):
                    proof = result.get("proof") or []

                    # step 1b: code-enforce the proof invariants (do not rely on
                    # the LLM alone). The proof must have >=2 connected triples,
                    # >=1 temporal predicate AND >=1 non-temporal relational
                    # predicate, otherwise it is a single date lookup / filter.
                    proof_pids = set()
                    for triple in proof:
                        if isinstance(triple, (list, tuple)) and len(triple) >= 2:
                            pid = _pid_of(str(triple[1]))
                            if pid:
                                proof_pids.add(pid)
                    has_temporal = bool(proof_pids & TEMPORAL_PROPS)
                    has_relational = any(
                        p not in TEMPORAL_PROPS and p not in NOISE_PROPS
                        for p in proof_pids
                    )
                    if len(proof) < 2 or not has_temporal or not has_relational:
                        logging.info(
                            f"[{seed}] proof rejected (triples={len(proof)}, "
                            f"temporal={has_temporal}, relational={has_relational}); "
                            f"continuing exploration."
                        )
                        # treat as insufficient and keep exploring this seed
                        cand_qids = _qids_from_candidates(result.get("candidate"))
                        frontier = cand_qids if cand_qids else set(list(next_frontier)[:MAX_FRONTIER])
                        if not frontier:
                            break
                        time.sleep(0.1)
                        continue

                    # step 2: generate temporal SPARQL from the proof/question
                    sparql = gen_sparql(
                        proof_triples=proof,
                        question=result.get("question", ""),
                        answers=result.get("answer", []),
                    )
                    if not sparql:
                        logging.error(f"[{seed}] SPARQL generation failed; skipping seed.")
                        break

                    # step 3: enforce that the SPARQL is genuinely temporal
                    if not is_temporal_sparql(sparql):
                        logging.info(
                            f"[{seed}] SPARQL is not temporal (no ordering/aggregation/"
                            f"range comparison); skipping seed.\nSPARQL:\n{sparql}"
                        )
                        break

                    entry = {
                        "id": id_counter,
                        "seed": seed,
                        "question_type": "temporal",
                        "question": result.get("question"),
                        "answer": result.get("answer"),
                        "sparql": sparql,
                        "proof": proof,
                    }
                    with open(DATASET_FILE, 'a', encoding='utf-8') as df:
                        df.write(json.dumps(entry, ensure_ascii=False) + '\n')

                    id_counter += 1
                    break

                # not sufficient: prefer the LLM-selected candidates (requirement 6)
                cand_qids = _qids_from_candidates(result.get("candidate"))
                if cand_qids:
                    frontier = cand_qids
                else:
                    # avoid blowing up the context with the whole frontier
                    frontier = set(list(next_frontier)[:MAX_FRONTIER])

                if not frontier:
                    logging.info(f"[{seed}] empty frontier at hop {depth}; stopping seed.")
                    break

                time.sleep(0.1)

        except Exception as e:
            # one seed must never crash the whole run (requirement 8 / 11)
            logging.error(f"[{seed}] unexpected error, skipping seed: {e}")
            continue


if __name__ == "__main__":
    main()
