"""
temporal_kgqa_evaluator.py

Temporal-only KGQA evaluator / cleaner (derived from KGQAGen evaluator.py).

Unlike the generic evaluator, this does NOT just run the SPARQL and check the
answer. It aggressively filters for *genuine temporal reasoning* quality:
  - the question must use ordering / comparison / interval language
    (earliest, latest, before/after, between, youngest/oldest, ...),
  - it must NOT be a plain date-filter ("published in 1729"),
  - the SPARQL must contain a real temporal operator and its direction must
    match the question (latest -> DESC/MAX, earliest -> ASC/MIN, before/after
    -> FILTER comparison),
  - the proof must contain at least one temporal predicate AND one non-temporal
    relational predicate,
  - a set of known low-quality temporal patterns are rejected,
  - the SPARQL must execute on Wikidata and its result must match the answer
    (strict by default), with a temporal-aware repair pass (max 2 attempts).

The working infrastructure of the original evaluator is preserved: dotenv,
local vLLM / OpenAI-compatible client, requests retry/backoff, verify=False,
logging, clean_json_text, the SPARQL-repair pattern, get_last_id and main loop.

NOTE: this filter is intentionally strict — it will reject many entries. That is
expected. The goal is quality (real temporal reasoning), not quantity.

Input  : data/dataset/gen_data_temporal.json   (JSONL, from the temporal generator)
Output : data/dataset/data_temporal.jsonl
"""

import json
import re
import requests
import time
from typing import List, Optional, Set
from openai import OpenAI
import os
import dotenv
import logging
from datetime import datetime
from tqdm import tqdm
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

TIMESTAMP = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

os.makedirs("output/log", exist_ok=True)

logging.basicConfig(
    filename=f"output/log/cleaning_temporal_{TIMESTAMP}.log",
    filemode="a",
    format="%(asctime)s [%(levelname)s] %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

dotenv.load_dotenv()
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1")
OPENAI_KEY = os.getenv("OPENAI_API_KEY", "dummy")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "kgqagen-local")

client = OpenAI(
    api_key=OPENAI_KEY,
    base_url=OPENAI_BASE_URL,
)

SPARQL_ENDPOINT = "https://query.wikidata.org/sparql"
SPARQL_HEADERS = {
    "Accept": "application/sparql-results+json",
    "User-Agent": "QuestionOnGraph/1.0 (your email)",
}

# Strict matching is the default for the temporal dataset.
STRICT_ANSWER_MATCH = os.getenv("STRICT_ANSWER_MATCH", "1") == "1"
# Hard cap on result-set size (a temporal answer set larger than this is junk).
MAX_RESULTS = int(os.getenv("MAX_RESULTS", 10))
# Max SPARQL repair attempts after the initial validation.
MAX_REPAIR = int(os.getenv("MAX_REPAIR", 2))

# ---------------------------------------------------------------------------
# Vocabularies
# ---------------------------------------------------------------------------
TEMPORAL_PREDICATES: Set[str] = {
    "P577",   # publication date
    "P571",   # inception
    "P585",   # point in time
    "P580",   # start time
    "P582",   # end time
    "P569",   # date of birth
    "P570",   # date of death
    "P1619",  # date of official opening
    "P576",   # dissolved/abolished/demolished date
    "P2031",  # work period (start)
    "P2032",  # work period (end)
    "P1191",  # date of first performance
}

# Meaningful non-temporal relational predicates (documentation / reference).
# The actual check only requires *some* non-temporal predicate in the proof, so
# valid relations outside this list are not penalised.
NON_TEMPORAL_RELATIONS: Set[str] = {
    "P161", "P57", "P58", "P50", "P800", "P166", "P136", "P170", "P26",
    "P22", "P25", "P40", "P112", "P127", "P131", "P17", "P27", "P495",
    "P179", "P527", "P747", "P629", "P123", "P276", "P180", "P144",
    "P1625", "P371", "P840",
}

# Broad/abstract category predicates that make a 2-triple birth-ordering shallow.
BROAD_PROPS: Set[str] = {
    "P136",  # genre
    "P135",  # movement
    "P101",  # field of work
    "P921",  # main subject
    "P31",   # instance of
    "P279",  # subclass of
    "P106",  # occupation
}

# Abstract / class-like answer labels that should not win an "existed earliest"
# style temporal comparison.
ABSTRACT_TERMS: Set[str] = {
    "burial", "dog", "cat", "human", "animal", "mammal", "art movement",
    "genre", "painting", "sculpture", "concept", "death", "birth",
}

def _kw_regex(words):
    """Word-boundary alternation regex over `words` (longest first), case-insensitive
    via a pre-lowercased haystack. Avoids substring traps like 'later' in 'related'
    or 'after' in 'afterlife'."""
    return re.compile(
        r"\b(" + "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True)) + r")\b"
    )


# Temporal-reasoning keywords (section 1). Used both as the first-pass filter
# and as the "real comparison" guard for date-filter detection.
TEMPORAL_KEYWORDS: List[str] = [
    "earliest", "latest", "most recent", "more recent", "first", "last",
    "before", "after", "during", "between", "earlier than", "later than",
    "earlier", "later", "older", "younger", "oldest", "youngest",
    "same year", "began first", "started earliest", "founded earlier",
    "opened earlier", "published first", "published most recently",
    "born earliest",
]
_TEMPORAL_RE = _kw_regex(TEMPORAL_KEYWORDS)

# Superlatives that expect a single answer (result-size policy, section 11).
SINGLE_ANSWER_KEYWORDS: List[str] = [
    "youngest", "oldest", "earliest", "latest", "most recent", "first", "last",
    "founded earlier", "opened earlier", "born earliest", "started earliest",
    "began first", "published first", "published most recently",
]
_SINGLE_ANSWER_RE = _kw_regex(SINGLE_ANSWER_KEYWORDS)

# Wikidata datetime literal, e.g. "2014-01-01T00:00:00Z" or "-100000-01-01T...".
_DATE_RE = re.compile(r"^[+-]?\d{1,6}-\d{2}-\d{2}T")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _strip_iris(s: str) -> str:
    """Remove full <...> IRIs so their angle brackets aren't read as operators."""
    return re.sub(r"<[^>]*>", " ", s)


def proof_predicate_pids(proof) -> Set[str]:
    """Collect PIDs appearing in the predicate (middle) position of the proof."""
    pids: Set[str] = set()
    for t in proof or []:
        if isinstance(t, (list, tuple)) and len(t) >= 2:
            m = re.search(r"\((P\d+)\)", str(t[1]))
            if m:
                pids.add(m.group(1))
    return pids


def sparql_pids(sparql: str) -> Set[str]:
    """Uppercase PID tokens referenced via wd:/wdt:/p:/ps:/pq:/psv:/pqv: prefixes.
    Token-anchored so 'P577' does NOT match inside 'P5772'."""
    return {
        m.upper()
        for m in re.findall(r"(?:wdt|wd|ps|pq|psv|pqv|p):(P\d+)\b", sparql or "", flags=re.I)
    }


def _is_date_value(value: str, item: Optional[dict] = None) -> bool:
    if item:
        dt = item.get("datatype", "") or ""
        if "datetime" in dt.lower() or dt.endswith("#date"):
            return True
    if not value:
        return False
    if _DATE_RE.match(value):
        return True
    if re.fullmatch(r"[+-]?\d{3,4}", value.strip()):  # bare year
        return True
    return False


# ---------------------------------------------------------------------------
# 1. Temporal keyword filter
# ---------------------------------------------------------------------------
def is_temporal_question(question: str) -> bool:
    """First-pass filter: the question mentions at least one temporal keyword."""
    if not question:
        return False
    return bool(_TEMPORAL_RE.search(question.lower()))


# ---------------------------------------------------------------------------
# 2. Simple date-filter rejection
# ---------------------------------------------------------------------------
_SIMPLE_FILTER_PATTERNS = [
    r"published in \d{4}",
    r"created in \d{4}",
    r"released in \d{4}",
    r"born in \d{4}",
    r"founded in \d{4}",
    r"established in \d{4}",
    r"happened in \d{4}",
    r"on \d{1,2}\s+[a-z]+\s+\d{4}",   # "on 29 august 1952"
]


def is_simple_date_filter_question(question: str) -> bool:
    """
    True if the question is a plain date-filter ("published in 1729",
    "on 29 August 1952") rather than ordering/comparison/interval reasoning.
    A real comparison keyword anywhere in the question rescues it.
    """
    if not question:
        return False
    q = question.lower()
    has_comparison = bool(_TEMPORAL_RE.search(q))

    for p in _SIMPLE_FILTER_PATTERNS:
        if re.search(p, q) and not has_comparison:
            return True

    # Generic "in YYYY" / "on D Month YYYY" with no comparison -> date filter.
    if not has_comparison and (
        re.search(r"\bin \d{4}\b", q)
        or re.search(r"\bon \d{1,2}\s+[a-z]+\s+\d{4}\b", q)
    ):
        return True

    return False


# ---------------------------------------------------------------------------
# 3. Temporal SPARQL operator check
# ---------------------------------------------------------------------------
def is_temporal_sparql(sparql: str) -> bool:
    """
    True only if the query contains a genuine temporal operator. Merely
    referencing a date property (wdt:P577 / wdt:P571 / ...) is NOT enough.
    """
    if not sparql:
        return False
    s = _strip_iris(sparql.lower())

    if "order by" in s:
        return True
    if "min(" in s or "max(" in s:
        return True
    if "filter" in s and ("<" in s or ">" in s):
        return True
    if "filter" in s and ("xsd:datetime" in s or "xsd:date" in s):
        return True
    return False


# ---------------------------------------------------------------------------
# 4. Temporal direction consistency
# ---------------------------------------------------------------------------
_LATEST_RE = _kw_regex(["latest", "most recent", "more recent", "published most recently"])
_EARLIEST_RE = _kw_regex([
    "earliest", "first", "started earliest", "began first", "born earliest",
    "founded earlier", "opened earlier", "published first",
])
_RANGE_RE = _kw_regex(["before", "after", "during", "between", "earlier than", "later than"])
_YOUNGEST_RE = _kw_regex(["youngest"])
_OLDEST_RE = _kw_regex(["oldest"])
_YOUNGER_RE = _kw_regex(["younger"])
_OLDER_RE = _kw_regex(["older"])
_COMPARATIVE_RE = _kw_regex(["earlier", "later"])   # bare comparatives (no "than")
_SAME_YEAR_RE = _kw_regex(["same year"])


def check_temporal_direction(question: str, sparql: str) -> bool:
    """
    Reject when the SPARQL ordering/aggregation/comparison structure contradicts
    the question's temporal cue. Each cue adds an *independent* requirement (no
    early-return), so a multi-cue question like "youngest person born after 1990"
    must satisfy BOTH the birth-date direction AND the range FILTER.

    Keyword matching is word-boundary anchored (so "after" does not match
    "afterlife", "first" does not match "firstborn").
    """
    q = (question or "").lower()
    s = (sparql or "").lower()
    s_cmp = _strip_iris(s)
    pids = sparql_pids(sparql)

    has_desc = ("order by desc" in s) or ("max(" in s)
    has_asc = ("order by asc" in s) or ("min(" in s)
    has_order = has_asc or has_desc
    has_filter_cmp = ("filter" in s) and ("<" in s_cmp or ">" in s_cmp)
    # a comparison between two variables, e.g. FILTER(?d1 < ?d2) / equality
    has_var_cmp = bool(re.search(r"\?\w+\s*(?:<=|>=|<|>|=)\s*\?\w+", s_cmp))
    has_p569 = "P569" in pids

    # youngest / oldest: superlative selection by date of birth (strict, spec).
    if _YOUNGEST_RE.search(q) and not (has_p569 and has_desc):
        return False
    if _OLDEST_RE.search(q) and not (has_p569 and has_asc):
        return False
    # younger / older: pairwise birth-date comparison (ordering OR var comparison).
    if _YOUNGER_RE.search(q) and not (has_p569 and (has_desc or has_var_cmp)):
        return False
    if _OLDER_RE.search(q) and not (has_p569 and (has_asc or has_var_cmp)):
        return False

    # latest / most recent -> DESC or MAX.
    if _LATEST_RE.search(q) and not has_desc:
        return False
    # earliest / first / founded earlier / ... -> ASC/MIN, or a date comparison
    # (the "...earlier than X" phrasing is satisfied by the FILTER comparison).
    if _EARLIEST_RE.search(q) and not (has_asc or has_filter_cmp):
        return False
    # "same year" -> the two dates must actually be compared, not a literal year.
    if _SAME_YEAR_RE.search(q) and not (has_var_cmp or "year(" in s):
        return False
    # bare comparatives "earlier"/"later" -> ordering or a date comparison.
    if _COMPARATIVE_RE.search(q) and not (has_order or has_filter_cmp):
        return False
    # before / after / during / between -> a date FILTER comparison.
    if _RANGE_RE.search(q) and not has_filter_cmp:
        return False

    return True


# ---------------------------------------------------------------------------
# 5 & 6. Proof predicate checks
# ---------------------------------------------------------------------------
def proof_has_temporal_predicate(proof) -> bool:
    return bool(proof_predicate_pids(proof) & TEMPORAL_PREDICATES)


def proof_has_non_temporal_relation(proof) -> bool:
    """Proof must not consist solely of dates: at least one non-temporal predicate."""
    return bool(proof_predicate_pids(proof) - TEMPORAL_PREDICATES)


# ---------------------------------------------------------------------------
# 7. Low-quality temporal pattern filters (A-H)
# ---------------------------------------------------------------------------
def _proof_years(proof) -> List[int]:
    years: List[int] = []
    for t in proof or []:
        for cell in (t if isinstance(t, (list, tuple)) else [t]):
            m = re.search(r"([+-]?\d{1,6})-\d{2}-\d{2}T", str(cell))
            if m:
                try:
                    years.append(int(m.group(1)))
                except ValueError:
                    pass
    return years


def low_quality_pattern_check(entry) -> Optional[str]:
    """Return a skip-reason string if the entry hits a known low-quality pattern."""
    q = (entry.get("question", "") or "").lower()
    s = (entry.get("sparql", "") or "").lower()
    proof = entry.get("proof", []) or []
    answers = entry.get("answer", []) or []
    pids = proof_predicate_pids(proof)

    s_pids = sparql_pids(entry.get("sparql", "") or "")

    # A) "at the time" / "when ... released/published" but no event/anchor date used.
    #    Token-anchored PID check (so P5772 doesn't satisfy it) and accepts any
    #    genuine point/interval/inception/death/dissolution anchor, not only P577.
    if (
        "at the time" in q
        or "at release" in q
        or re.search(r"when\b.*\b(released|published|aired|premiered|broadcast)", q)
    ):
        anchor_pids = {"P577", "P585", "P580", "P582", "P571", "P570", "P576"}
        if not (s_pids & anchor_pids):
            return "low-quality pattern: release date not used"

    # B) cast member / presenter using person work-period directly (not role-specific).
    if "cast member" in q or "presenter" in q:
        uses_workperiod = ("P2031" in s_pids) or ("P2032" in s_pids)
        role_specific = ("pq:" in s) or ("p:p580" in s) or ("pq:p580" in s) or ("pq:p582" in s)
        if uses_workperiod and not role_specific:
            return "low-quality pattern: person work period not role-specific"

    # C) shallow: only 2 triples, broad category + date of birth, single candidate.
    if len(proof) <= 2 and ("P569" in pids) and (pids & BROAD_PROPS):
        return "low-quality pattern: broad genre/category birth ordering"

    # D) awkward narrative-location inception/founded comparison.
    if "narrative location" in q and ("found" in q or "inception" in q):
        return "low-quality pattern: awkward narrative location inception"

    # E) abstract concept that wins an ANCIENT (BCE) ordering comparison. Gated on
    #    a negative proof year + ordering keyword, so a valid temporal question
    #    whose answer is merely a common noun (e.g. "painting") is NOT dropped.
    if any(y < 0 for y in _proof_years(proof)) and re.search(
        r"\b(earliest|existed earliest|oldest|first)\b", q
    ):
        na = normalize_answer_set(answers)
        obj_labels = {
            normalize_answer_string(str(t[2]))
            for t in proof
            if isinstance(t, (list, tuple)) and len(t) >= 3
        }
        if (na & ABSTRACT_TERMS) or (obj_labels & ABSTRACT_TERMS):
            return "low-quality pattern: abstract ancient concept"

    # H) "first/earliest ... after" must pick the earliest, not just filter.
    if (re.search(r"\b(first|earliest)\b", q)) and re.search(r"\bafter\b", q):
        if not ("filter" in s and "order by asc" in s and "limit 1" in s):
            return "low-quality pattern: 'first after' without ordering+limit"

    return None


# ---------------------------------------------------------------------------
# G. SERVICE placement check
# ---------------------------------------------------------------------------
def service_misplaced(sparql: str) -> bool:
    """True if SERVICE wikibase:label appears after ORDER BY/LIMIT (outside WHERE)."""
    s = (sparql or "").lower()
    si = s.find("service wikibase:label")
    if si == -1:
        return False
    for marker in ("order by", "limit "):
        mi = s.find(marker)
        if mi != -1 and mi < si:
            return True
    return False


# ---------------------------------------------------------------------------
# 8. SPARQL execution with robust answer extraction
# ---------------------------------------------------------------------------
LABEL_PRIORITY = [
    "answerLabel", "entityLabel", "workLabel", "movieLabel", "personLabel",
    "awardLabel", "editionLabel", "translationLabel", "seasonLabel",
    "publisherLabel", "venueLabel", "earlierVenueLabel", "melodyLabel",
    "composerLabel", "presenterLabel", "subjectLabel", "locLabel",
]


def _extract_label(item: dict) -> Optional[str]:
    """Pick the best non-date label value from a single SPARQL binding."""
    # priority variables first
    for name in LABEL_PRIORITY:
        v = item.get(name)
        if not v:
            continue
        val = v.get("value")
        if val and not _is_date_value(val, v):
            return val
    # fallback: first *Label variable whose value is not a date
    for k, v in item.items():
        if k.endswith("Label"):
            val = v.get("value")
            if val and not _is_date_value(val, v):
                return val
    return None


def run_sparql(query: str, max_retries: int = 8) -> List[str]:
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
                logger.warning(f"[SPARQL 429] Sleeping {sleep_s}s then retrying...")
                time.sleep(sleep_s)
                continue

            if r.status_code in (500, 502, 503, 504):
                retry_after = r.headers.get("Retry-After")
                sleep_s = int(retry_after) if retry_after and retry_after.isdigit() else min(120, 5 * attempt)
                logger.warning(f"[SPARQL {r.status_code}] Sleeping {sleep_s}s then retrying...")
                time.sleep(sleep_s)
                continue

            r.raise_for_status()
            data = r.json()

            results: List[str] = []
            for item in data.get("results", {}).get("bindings", []):
                label = _extract_label(item)
                if label:
                    results.append(label)

            time.sleep(0.5)
            return results

        except requests.exceptions.RequestException as e:
            sleep_s = min(120, 5 * attempt)
            logger.warning(f"[SPARQL error] attempt={attempt}, error={e}. Sleeping {sleep_s}s...")
            time.sleep(sleep_s)

        except ValueError as e:
            logger.warning(f"[SPARQL JSON parse error] {e}")
            return []

    logger.error("[SPARQL] Failed after retries, returning empty list.")
    return []


# ---------------------------------------------------------------------------
# 9. Answer normalization
# ---------------------------------------------------------------------------
_QUOTE_MAP = {
    "’": "'", "‘": "'", "‛": "'", "`": "'",
    "“": '"', "”": '"', "„": '"',
    "–": "-", "—": "-",
}


def normalize_answer_string(x: str) -> str:
    if x is None:
        return ""
    s = str(x).strip()
    s = re.sub(r"\s*\(Q\d+\)\s*$", "", s)   # drop trailing "(Qxxx)"
    for a, b in _QUOTE_MAP.items():
        s = s.replace(a, b)
    s = s.lower()
    s = re.sub(r"\s+", " ", s).strip()
    return s


def normalize_answer_set(xs) -> Set[str]:
    out: Set[str] = set()
    for x in xs or []:
        n = normalize_answer_string(x)
        if n:
            out.add(n)
    return out


def has_bad_qid_label(xs) -> bool:
    """True if any answer is just a QID / has no real label (e.g. 'Q78601867 (Q78601867)')."""
    for x in xs or []:
        s = str(x).strip()
        if re.fullmatch(r"Q\d+\s*\(Q\d+\)", s):
            return True
        if re.fullmatch(r"Q\d+", s):
            return True
        m = re.fullmatch(r"(.*?)\s*\((Q\d+)\)", s)
        if m and m.group(1).strip() == m.group(2):
            return True
    return False


# ---------------------------------------------------------------------------
# 10. Answer matching
# ---------------------------------------------------------------------------
def answer_matches(answers, results) -> bool:
    na = normalize_answer_set(answers)
    nr = normalize_answer_set(results)
    if not na or not nr:
        return False
    if STRICT_ANSWER_MATCH:
        return na == nr
    return na.issubset(nr)


# ---------------------------------------------------------------------------
# 11. Result-size policy
# ---------------------------------------------------------------------------
# "first"/"last" followed by these nouns are NOT single-answer superlatives
# (e.g. "first name", "released last year", "in the last decade").
_FALSE_FRIEND_RE = re.compile(
    r"\b(first|last)\s+(name|names|lady|ladies|year|years|week|weeks|month|months|"
    r"day|days|time|times|decade|decades|century|centuries|word|words)\b"
)


def is_single_answer_superlative(question: str) -> bool:
    # Word-boundary anchored, then strip "first/last + common noun" false friends
    # before deciding, so "first name"/"last year" don't trigger the single-answer
    # result-size skip while "the first novel"/"the earliest" still do.
    q = (question or "").lower()
    if not _SINGLE_ANSWER_RE.search(q):
        return False
    q_stripped = _FALSE_FRIEND_RE.sub(" ", q)
    return bool(_SINGLE_ANSWER_RE.search(q_stripped))


def allows_ties(question: str, sparql: str) -> bool:
    """Multiple answers tolerated only for an explicit MIN/MAX tie query."""
    q = (question or "").lower()
    s = (sparql or "").lower()
    has_minmax = ("min(" in s) or ("max(" in s)
    has_eq_filter = bool(re.search(r"filter\s*\(\s*\?\w+\s*=\s*\?\w+", s)) and has_minmax
    forbids = ("the single" in q) or ("which one" in q)
    return has_minmax and has_eq_filter and not forbids


# ---------------------------------------------------------------------------
# clean_json_text (preserved)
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


# ---------------------------------------------------------------------------
# 12. Temporal SPARQL repair
# ---------------------------------------------------------------------------
TEMPORAL_SPARQL_CHECK = """
You are given a temporal KGQA question and a SPARQL query over Wikidata.
The query failed one of these checks:
- empty result
- too many results
- answer mismatch
- no temporal operator
- wrong temporal direction
- simple date filter
- syntax error

Detected problem: {reason}

Question:
{question}

Original SPARQL:
{sparql}

Revise the query so that it is executable on Wikidata and preserves the temporal
meaning of the question.

Rules:
1. Use Wikidata direct predicates: wd:QID, wdt:PID.
2. Use one SERVICE wikibase:label block INSIDE the WHERE clause (before the
   closing brace), never after ORDER BY / LIMIT.
3. For "latest" or "most recent", use ORDER BY DESC(?date) LIMIT 1 or MAX(?date).
4. For "earliest" or "first", use ORDER BY ASC(?date) LIMIT 1 or MIN(?date).
5. For "youngest", use date of birth P569 with ORDER BY DESC(?birthDate); if the
   question says "at the time of release", also include the release date P577.
6. For "oldest", use P569 with ORDER BY ASC(?birthDate).
7. For "before/after/during/between", use FILTER with a date comparison typed as
   xsd:dateTime.
8. Do not produce a simple date-filter query.
9. Do not broaden the query to many answers.
10. Return JSON only:
{{
  "correct_sparql": "..."
}}
"""


def check_sparql_temporal(sparql: str, question: str, reason: str = "", max_retries: int = 3) -> str:
    user_content = TEMPORAL_SPARQL_CHECK.format(
        reason=reason or "validation failed",
        question=question,
        sparql=sparql,
    )

    for attempt in range(1, max_retries + 1):
        resp = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an expert SPARQL engineer for Wikidata. You repair "
                        "TEMPORAL queries, keeping a real temporal operator (ORDER BY/"
                        "LIMIT, MIN/MAX or a date FILTER) consistent with the question. "
                        "Return only a final JSON object. Do not return reasoning."
                    ),
                },
                {"role": "user", "content": user_content},
            ],
            temperature=0.0,
            max_tokens=2048,
        )

        msg = resp.choices[0].message
        text = msg.content

        if text is None:
            logger.warning(
                f"[SPARQL repair] None content on attempt {attempt}. "
                f"Full response: {resp.model_dump_json(indent=2)}"
            )
            time.sleep(1.0)
            continue

        text = clean_json_text(text)
        try:
            parsed = json.loads(text)
            revised = parsed.get("correct_sparql")
            if revised and isinstance(revised, str):
                return revised
            logger.warning(f"[SPARQL repair] missing 'correct_sparql' on attempt {attempt}: {text}")
            time.sleep(1.0)
        except Exception as e:
            logger.warning(f"[SPARQL repair] JSON parse failed on attempt {attempt}: {e}\n{text}")
            time.sleep(1.0)

    raise RuntimeError("Failed to repair SPARQL after retries")


# ---------------------------------------------------------------------------
# SPARQL validation stage (temporal-aware, used inside the repair loop)
# ---------------------------------------------------------------------------
def validate_sparql_stage(question: str, sparql: str, answers):
    """
    Returns (ok: bool, final_answers: list|None, reason: str|None).
    Runs every SPARQL-side temporal check, executes the query, applies the
    result-size policy and matches the answer.
    """
    if not sparql:
        return False, None, "syntax error"
    if service_misplaced(sparql):
        return False, None, "syntax error"
    if not is_temporal_sparql(sparql):
        return False, None, "non-temporal SPARQL"
    if not check_temporal_direction(question, sparql):
        return False, None, "temporal direction mismatch"

    results = run_sparql(sparql)
    if not results:
        return False, None, "empty SPARQL result"

    nr = normalize_answer_set(results)
    if len(nr) > MAX_RESULTS:
        return False, None, "too many SPARQL results"
    if is_single_answer_superlative(question) and len(nr) > 1 and not allows_ties(question, sparql):
        return False, None, "too many SPARQL results"
    if not answer_matches(answers, results):
        return False, None, "answer mismatch"

    final = sorted({str(r).strip() for r in results})
    return True, final, None


# ---------------------------------------------------------------------------
# 13. clean() — full temporal validation flow
# ---------------------------------------------------------------------------
def clean(entry):
    eid = entry.get("id")

    # 1) question_type
    if entry.get("question_type") != "temporal":
        logger.info(f"[skip] ID {eid} — missing question_type / not temporal")
        return None

    question = entry.get("question", "") or ""
    proof = entry.get("proof", []) or []
    answers = entry.get("answer", []) or []
    sparql = entry.get("sparql", "") or ""

    # 2) bad QID label
    if has_bad_qid_label(answers):
        logger.info(f"[skip] ID {eid} — bad qid label: {answers}")
        return None

    # 3) temporal keyword
    if not is_temporal_question(question):
        logger.info(f"[skip] ID {eid} — non-temporal question")
        return None

    # 4) simple date-filter
    if is_simple_date_filter_question(question):
        logger.info(f"[skip] ID {eid} — simple date-filter question")
        return None

    # 5) proof temporal predicate
    if not proof_has_temporal_predicate(proof):
        logger.info(f"[skip] ID {eid} — no temporal proof predicate")
        return None

    # 6) proof non-temporal relation
    if not proof_has_non_temporal_relation(proof):
        logger.info(f"[skip] ID {eid} — no non-temporal relation in proof")
        return None

    # 7) low-quality patterns
    lq_reason = low_quality_pattern_check(entry)
    if lq_reason:
        logger.info(f"[skip] ID {eid} — {lq_reason}")
        return None

    # 8-12) temporal SPARQL validation + execution + matching, with repair (13)
    current = sparql
    for attempt in range(0, MAX_REPAIR + 1):
        ok, final, reason = validate_sparql_stage(question, current, answers)
        if ok:
            # A repair may have rewritten the SPARQL in a way that re-introduces a
            # SPARQL-dependent low-quality pattern (A/B/H). Re-run the static gate
            # on the repaired query before accepting it.
            if attempt > 0:
                lq2 = low_quality_pattern_check({**entry, "sparql": current})
                if lq2:
                    logger.info(f"[skip] ID {eid} — {lq2} (after repair)")
                    return None
                logger.info(f"[+] ID {eid} — accepted after {attempt} repair attempt(s)")
            return {
                "id": entry.get("id"),
                "seed": entry.get("seed"),
                "question_type": "temporal",
                "question": question,
                "answer": final,
                "sparql": current,
                "proof": proof,
            }

        logger.info(f"[x] ID {eid} — attempt {attempt}: {reason}")
        if attempt >= MAX_REPAIR:
            logger.info(f"[skip] ID {eid} — repair failed ({reason})")
            return None

        try:
            current = check_sparql_temporal(current, question, reason)
        except Exception as e:
            logger.error(f"[skip] ID {eid} — repair failed: {e}")
            return None

    return None


# ---------------------------------------------------------------------------
# get_last_id (preserved)
# ---------------------------------------------------------------------------
def get_last_id(output_path):
    if not os.path.exists(output_path):
        return 0

    with open(output_path, "r", encoding="utf-8") as fout:
        lines = fout.readlines()
        for line in reversed(lines):
            if line.strip():
                try:
                    entry = json.loads(line)
                    return entry.get("id", 0) + 1
                except json.JSONDecodeError:
                    continue
    return 0


# ---------------------------------------------------------------------------
# main loop (preserved structure)
# ---------------------------------------------------------------------------
def main(input_path, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(input_path, "r", encoding="utf-8") as fin:
        lines = fin.readlines()

    count_id = get_last_id(output_path)
    print("start from ID:", count_id)

    kept, seen = 0, 0
    with open(output_path, "a", encoding="utf-8") as fout:
        for line in tqdm(lines, desc="Processing temporal lines"):
            if not line.strip():
                continue
            seen += 1
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as e:
                logger.warning(f"[skip] malformed input line: {e}")
                continue

            try:
                cleaned = clean(entry)
            except Exception as e:
                logger.error(f"[skip] ID {entry.get('id')} — unexpected error: {e}")
                continue

            if cleaned:
                cleaned["id"] = count_id
                fout.write(json.dumps(cleaned, ensure_ascii=False) + "\n")
                count_id += 1
                kept += 1

    logger.info(f"Done. Kept {kept}/{seen} temporal entries.")
    print(f"Done. Kept {kept}/{seen} temporal entries -> {output_path}")


if __name__ == "__main__":
    input_file = "data/dataset/gen_data_temporal.json"
    output_file = "data/dataset/data_temporal.jsonl"
    main(input_file, output_file)
