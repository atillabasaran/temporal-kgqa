import json
import re
import requests
import time
from typing import List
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
    filename=f"output/log/cleaning_{TIMESTAMP}.log",
    filemode="a",
    format="%(asctime)s [%(levelname)s] %(message)s",
    level=logging.INFO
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
    "User-Agent": "QuestionOnGraph/1.0 (your email)"
}

SPARQL_CHECK = """
You are given a SPARQL query over Wikidata that returned no results.

Question:
{question}

Original SPARQL:
{sparql}

Your task is to revise this query so that it retrieves valid results from Wikidata.

Revision Guidelines:
1. Use only the necessary triple patterns. Avoid OPTIONAL or FILTER clauses unless absolutely required.
2. End the query with a single SERVICE wikibase:label clause for retrieving English labels.
3. Ensure the final query is directly executable on https://query.wikidata.org.

Output Format:
Return only a single JSON object in the exact format below—no additional text or markdown:
{{
  "correct_sparql": "<REVISED SPARQL QUERY HERE>"
}}

Example 1:
Question:
"Which person is a Belarusian citizen born in Moscow, is the father of Barbara Fei, directed the film 'Spring in a Small Town,' and is a member of the Second Generation of Chinese Filmmakers?"

Original SPARQL:
{{
"SELECT ?personLabel WHERE {{ ?person wdt:P27 wd:Q29520 ; wdt:P19 wd:Q8686 ; wdt:P22 ?father . wd:Q12118887 wdt:P22 ?person . wd:Q2995574 wdt:P57 ?person . wd:Q96957285 wdt:P527 ?person . SERVICE wikibase:label {{ bd:serviceParam wikibase:language \\\"en\\\" . }} }}"
}}

Expected Output:
{{
  "correct_sparql": "SELECT DISTINCT ?personLabel WHERE {{ ?person wdt:P27 wd:Q29520 ; wdt:P19 wd:Q8686 . wd:Q12118887 wdt:P22 ?person . wd:Q2995574 wdt:P57 ?person . wd:Q96957285 wdt:P527 ?person . SERVICE wikibase:label {{ bd:serviceParam wikibase:language \\\"en\\\" . }} }}"
}}
"""

# normalize answer by removing "(Qxxxxxx)" and lowercasing
def normalize(answers):
    return sorted(set(re.sub(r"\s*\(Q\d+\)$", "", a.strip()) for a in answers))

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

            results = []
            for item in data.get("results", {}).get("bindings", []):
                label_value = next(
                    (v["value"] for k, v in item.items() if k.endswith("Label")),
                    None
                )
                if label_value:
                    results.append(label_value)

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


def clean(entry, max_results=10, timeout=3):
    original_answers = entry.get("answer", [])
    sparql = entry["sparql"]
    flag = 0
    def safe_run_sparql(query):
        try:
            results = run_sparql(query)
            if len(results) > max_results:
                logger.warning(f"[x] ID {entry.get('id')} — Too many SPARQL results ({len(results)}), skipping.")
                return None
            return results
        except requests.exceptions.Timeout:
            logger.warning(f"[x] ID {entry.get('id')} — SPARQL timed out after {timeout}s, skipping.")
            return None
        except Exception as e:
            logger.error(f"[x] ID {entry.get('id')} — SPARQL error: {e}")
            return None

    while flag < 2:
        results = safe_run_sparql(sparql)
        if results:
            break

        flag += 1
        logger.info(
            f"[x] ID {entry.get('id')} — Attempt {flag}: empty SPARQL result. Trying to revise..."
        )

        try:
            sparql = check_sparql(sparql, entry.get("question", ""))
        except Exception as e:
            logger.error(
                f"[!] ID {entry.get('id')} — SPARQL repair failed, skipping entry: {e}"
            )
            return None
    
    if not results:
        logger.info(f"[!] ID {entry.get('id')} — No valid SPARQL after {flag} attempts. Skipping.")
        return None

    norm_answers = normalize(original_answers)
    norm_sparql = normalize(results)
    if set(norm_answers).issubset(set(norm_sparql)) and len(set(norm_answers))<10: # filter the super long answers
        merged = sorted(set(norm_answers) | set(norm_sparql))
        if set(merged) != set(norm_answers):
            logger.info(f"[+] ID {entry.get('id')} — Answer updated with SPARQL result")
        entry["answer"] = merged
        entry["sparql"] = sparql
        return entry
    else:
        logger.info(f"[!] ID {entry.get('id')} — Answer not in SPARQL. Skipping. Answer: {set(norm_answers)}, SPARQL: {set(norm_sparql)}, check: {set(norm_answers).issubset(set(norm_sparql))}")
        return None
    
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


def check_sparql(sparql: str, question: str, max_retries: int = 3):
    user_content = SPARQL_CHECK.format(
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
                        "You are an expert SPARQL engineer for Wikidata-style graphs. "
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
                f"[SPARQL repair] None content on attempt {attempt}. Full response: {resp.model_dump_json(indent=2)}"
            )
            time.sleep(1.0)
            continue

        text = clean_json_text(text)

        try:
            parsed = json.loads(text)
            return parsed["correct_sparql"]
        except Exception as e:
            logger.warning(
                f"[SPARQL repair] JSON parse failed on attempt {attempt}: {e}\n{text}"
            )
            time.sleep(1.0)

    raise RuntimeError("Failed to repair SPARQL after retries")


def get_last_id(output_path):
    if not os.path.exists(output_path):
        return 0  # Start fresh if file doesn't exist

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

def main(input_path, output_path):
    with open(input_path, "r", encoding="utf-8") as fin:
        lines = fin.readlines()
    
    count_id = get_last_id(output_path)
    print("start from ID:", count_id)
    
    with open(output_path, "a", encoding="utf-8") as fout:
        for line in tqdm(lines, desc="Processing lines"):
            if not line.strip():
                continue
            entry = json.loads(line)
            cleaned = clean(entry)
            if cleaned:
                cleaned["id"] = count_id
                fout.write(json.dumps(cleaned, ensure_ascii=False) + "\n")
                count_id += 1

if __name__ == "__main__":
    input_file = "data/dataset/gen_data.json"
    output_file = "data/dataset/data.jsonl"
    main(input_file, output_file)