import csv
import os
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from sentence_transformers import SentenceTransformer, util
import requests
from nltk.tokenize import sent_tokenize
from tqdm import tqdm

BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
API_KEY = os.getenv("NCBI_API_KEY")
NCBI_EMAIL = os.getenv("NCBI_EMAIL")
NCBI_TOOL = "CERFactChecking"
MAX_REQUEST_ATTEMPTS = 3
MIN_REQUEST_INTERVAL = 0.11 if API_KEY else 0.34
_request_lock = threading.Lock()
_last_request_time = 0.0


def _get(url: str, params: dict, timeout: int) -> requests.Response:
    global _last_request_time

    for attempt in range(MAX_REQUEST_ATTEMPTS):
        delay = 2**attempt
        with _request_lock:
            elapsed = time.monotonic() - _last_request_time
            if elapsed < MIN_REQUEST_INTERVAL:
                time.sleep(MIN_REQUEST_INTERVAL - elapsed)
            _last_request_time = time.monotonic()

        try:
            response = requests.get(
                url,
                params=params,
                timeout=timeout,
                headers={"User-Agent": f"{NCBI_TOOL}/1.0"}
            )
        except requests.RequestException:
            if attempt == MAX_REQUEST_ATTEMPTS - 1:
                raise
        else:
            if response.status_code not in {400, 429, 500, 502, 503, 504}:
                response.raise_for_status()
                return response
            if attempt == MAX_REQUEST_ATTEMPTS - 1:
                response.raise_for_status()

            retry_after = response.headers.get("Retry-After")
            try:
                delay = max(delay, float(retry_after or 0))
            except ValueError:
                pass

        if attempt < MAX_REQUEST_ATTEMPTS - 1:
            time.sleep(delay)

    raise RuntimeError("PubMed request failed after all retry attempts")


def search_pubmed(claim: str, retmax: int = 10) -> list[str]:
    params = {
        "db": "pubmed",
        "term": claim,
        "retmax": retmax,
        "sort": "relevance",
        "retmode": "json",
        "tool": NCBI_TOOL,
    }
    if API_KEY:
        params["api_key"] = API_KEY
    if NCBI_EMAIL:
        params["email"] = NCBI_EMAIL

    url = f"{BASE_URL}/esearch.fcgi"
    last_error = None
    for attempt in range(MAX_REQUEST_ATTEMPTS):
        resp = _get(url, params=params, timeout=15)
        try:
            payload = resp.json()
        except ValueError as error:
            last_error = error
        else:
            result = payload.get("esearchresult") if isinstance(payload, dict) else None
            idlist = result.get("idlist") if isinstance(result, dict) else None
            if isinstance(idlist, list) and all(
                isinstance(pmid, str) for pmid in idlist
            ):
                return idlist
            last_error = ValueError(
                f"Unexpected PubMed search response: {resp.text[:500]}"
            )

        if attempt < MAX_REQUEST_ATTEMPTS - 1:
            time.sleep(2**attempt)

    raise RuntimeError(
        f"PubMed search returned an invalid response after "
        f"{MAX_REQUEST_ATTEMPTS} attempts for claim {claim!r}"
    ) from last_error


def fetch_abstracts(pmids: list[str]) -> list[dict]:
    if not pmids:
        return []
    params = {
        "db": "pubmed",
        "id": ",".join(pmids),
        "retmode": "xml",
        "tool": NCBI_TOOL,
    }
    if API_KEY:
        params["api_key"] = API_KEY
    if NCBI_EMAIL:
        params["email"] = NCBI_EMAIL

    resp = _get(f"{BASE_URL}/efetch.fcgi", params=params, timeout=20)

    root = ET.fromstring(resp.text)
    docs = []
    for article in root.findall(".//PubmedArticle"):
        pmid = article.findtext(".//MedlineCitation/PMID") or ""
        title = "".join(article.find(".//ArticleTitle").itertext()) if article.find(".//ArticleTitle") is not None else ""
        abstract_parts = [
            "".join(el.itertext()).strip()
            for el in article.findall(".//Abstract/AbstractText")
        ]
        abstract = " ".join([p for p in abstract_parts if p])
        docs.append({"pmid": pmid, "title": title.strip(), "abstract": abstract})
    return docs


def fetch_pubmed_documents(claims: list[str], folder_name: str, retmax: int = 20,
                           retrieval_failed_response: str = "Retrieval Failed. Not Enough Information found") -> list[dict]:
    results_path = (Path(__file__).resolve().parents[1] / folder_name / "data" / "Results" / f"{folder_name}_k20_sentences.csv")
    sentence_model = SentenceTransformer("copenlu/spiced")
    claim_results = []
    claim_rows = []

    for claim in tqdm(claims, desc="Fetching PubMed documents", unit="claim", total=len(claims)):
        pmids = search_pubmed(claim, retmax)
        abstracts = fetch_abstracts(pmids)
        claim_embedding = sentence_model.encode(claim, convert_to_tensor=True)
        scored_sentences = []
        for document in abstracts:
            sentences = [
                sentence.strip()
                for sentence in sent_tokenize(document["abstract"], language="english")
                if sentence.strip()
            ]
            if not sentences:
                continue

            sentence_embeddings = sentence_model.encode(
                sentences, convert_to_tensor=True
            )
            scores = util.cos_sim(claim_embedding, sentence_embeddings)[0]
            top_k = min(3, len(sentences))
            top_indices = scores.argsort(descending=True)[:top_k].cpu().tolist()
            scored_sentences.extend(
                (scores[index].item(), f"{sentences[index]} [{document['pmid']}]")
                for index in top_indices
            )

        scored_sentences.sort(key=lambda result: result[0], reverse=True)
        selected_sentences = [sentence for _, sentence in scored_sentences]
        claim_results.extend({"claim": claim, **document} for document in abstracts)
        response = " ".join(selected_sentences) or retrieval_failed_response
        claim_rows.append([claim, response])

    results_path.parent.mkdir(parents=True, exist_ok=True)
    with results_path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["Frase", "Sentences Concatenate"])
        writer.writerows(claim_rows)

    return claim_results

if __name__ == "__main__":
    # TEST DI PROVA PERCHÉ FIGURATI SE LO FACCIO SU 500 CLAIM IL TEST
    abstracts = fetch_pubmed_documents(
        [
            "COVID-19 vaccines are effective against the Delta variant.",
            "The Delta variant is more transmissible than previous variants.",
        ],
        folder_name="DemoApp",
        retmax=20,
    )
    print(abstracts)
