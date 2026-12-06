import csv
import heapq
import json
import math
import os
from pathlib import Path
import tempfile
import time
import uuid
import dill as pickle
import numpy as np
from huggingface_hub.utils import tqdm
from rank_bm25 import BM25Okapi
from PolibaCER.Replica.FactCheck.BM25 import preprocess_and_tokenize


def build_sharded_bm25_indexes(
    corpus_path: Path,
    n_parts: int,
    output_dir: Path | None = None,
    min_df: int = 10,
    k1: float = 1.5,
    b: float = 0.75,
    epsilon: float = 0.25,
) -> list[Path]:
    """Build disk-backed BM25 shards scored with corpus-wide statistics.

    The corpus is read twice: once to compute global document frequencies, and
    once to write filtered tokenized documents to temporary shard files. The
    final artifacts are stored one shard per file, with global IDF and average
    document length shared by all shards.
    """
    corpus_path = Path(corpus_path)
    if n_parts < 1:
        raise ValueError("n_parts must be at least 1")
    if min_df < 1:
        raise ValueError("min_df must be at least 1")
    if k1 <= 0 or not 0 <= b <= 1 or epsilon < 0:
        raise ValueError("BM25 parameters must satisfy k1 > 0, 0 <= b <= 1, epsilon >= 0")

    output_dir = Path(output_dir) if output_dir is not None else (
        corpus_path.parent / f"{corpus_path.stem}_bm25_indexes"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    source_stat = corpus_path.stat()
    start_time = time.time()
    document_frequency = {}
    total_documents = 0

    with corpus_path.open("r", encoding="utf-8", errors="replace", newline="") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames or not {"PMID", "AbstractText"}.issubset(reader.fieldnames):
            raise ValueError("Corpus CSV must contain PMID and AbstractText columns")
        for row in tqdm(reader, desc="BM25 global statistics", unit="doc"):
            total_documents += 1
            tokens = preprocess_and_tokenize(row.get("AbstractText", ""))
            for token in set(tokens):
                document_frequency[token] = document_frequency.get(token, 0) + 1

    if total_documents == 0:
        raise ValueError(f"Corpus contains no documents: {corpus_path}")
    if n_parts > total_documents:
        raise ValueError("n_parts cannot exceed the number of corpus documents")

    valid_terms = {
        term for term, frequency in document_frequency.items()
        if frequency >= min_df
    }
    if not valid_terms:
        raise ValueError(f"No terms meet min_df={min_df} in corpus: {corpus_path}")
    raw_idf = {
        term: math.log(total_documents - document_frequency[term] + 0.5)
        - math.log(document_frequency[term] + 0.5)
        for term in valid_terms
    }
    average_idf = sum(raw_idf.values()) / len(raw_idf) if raw_idf else 0.0
    global_idf = {
        term: epsilon * average_idf if value < 0 else value
        for term, value in raw_idf.items()
    }
    global_token_count = 0
    stage_context = tempfile.TemporaryDirectory(prefix=".bm25-build-", dir=output_dir)
    stage_dir = Path(stage_context.name)
    temporary_shards = []

    try:
        with corpus_path.open("r", encoding="utf-8", errors="replace", newline="") as source:
            reader = csv.DictReader(source)
            current_shard = 0
            shard_documents = []
            for document_position, row in enumerate(
                tqdm(reader, total=total_documents, desc="Preparing BM25 shards", unit="doc")
            ):
                shard_number = min(
                    (document_position * n_parts) // total_documents,
                    n_parts - 1,
                )
                if shard_number != current_shard:
                    shard_path = stage_dir / f"shard_{current_shard:05d}.pkl"
                    with shard_path.open("wb") as target:
                        pickle.dump(shard_documents, target)
                    temporary_shards.append(shard_path)
                    shard_documents = []
                    current_shard = shard_number

                tokens = [
                    token for token in preprocess_and_tokenize(row.get("AbstractText", ""))
                    if token in valid_terms
                ]
                global_token_count += len(tokens)
                shard_documents.append((str(row["PMID"]), tokens))

            shard_path = stage_dir / f"shard_{current_shard:05d}.pkl"
            with shard_path.open("wb") as target:
                pickle.dump(shard_documents, target)
            temporary_shards.append(shard_path)

        updated_stat = corpus_path.stat()
        if (updated_stat.st_size, updated_stat.st_mtime_ns) != (
            source_stat.st_size,
            source_stat.st_mtime_ns,
        ):
            raise RuntimeError(f"Corpus changed while it was being indexed: {corpus_path}")

        global_stats = {
            "corpus_size": total_documents,
            "avgdl": global_token_count / total_documents,
            "document_frequency": document_frequency,
            "valid_terms": valid_terms,
            "idf": global_idf,
            "average_idf": average_idf,
            "min_df": min_df,
            "k1": k1,
            "b": b,
            "epsilon": epsilon,
        }
        stats_path = stage_dir / "global_stats.pkl"
        with stats_path.open("wb") as target:
            pickle.dump(global_stats, target)

        artifact_paths = []
        for shard_number, shard_path in enumerate(temporary_shards):
            with shard_path.open("rb") as source:
                shard_documents = pickle.load(source)
            doc_ids = [doc_id for doc_id, _ in shard_documents]
            tokenized_corpus = [tokens for _, tokens in shard_documents]
            if any(tokenized_corpus):
                bm25 = BM25Okapi(tokenized_corpus, k1=k1, b=b, epsilon=epsilon)
            else:
                bm25 = BM25Okapi.__new__(BM25Okapi)
                bm25.k1 = k1
                bm25.b = b
                bm25.epsilon = epsilon
                bm25.corpus_size = len(tokenized_corpus)
                bm25.doc_freqs = [{} for _ in tokenized_corpus]
                bm25.doc_len = [0 for _ in tokenized_corpus]
            bm25.idf = {}
            bm25.avgdl = global_stats["avgdl"]
            artifact = {
                "index_name": f"{corpus_path.stem}-bm25",
                "model": "bm25",
                "shard_index": shard_number,
                "n_shards": len(temporary_shards),
                "doc_ids": doc_ids,
                "bm25": bm25,
                "global_stats_path": "global_stats.pkl",
                "corpus_size": total_documents,
                "avgdl": global_stats["avgdl"],
                "min_df": min_df,
            }
            artifact_path = stage_dir / f"index_{shard_number:05d}.pkl"
            with artifact_path.open("wb") as target:
                pickle.dump(artifact, target)
            artifact_paths.append(artifact_path)
            shard_path.unlink()
            del shard_documents, tokenized_corpus, bm25

        final_dir = output_dir / (
            f"{corpus_path.stem}_n{n_parts}_df{min_df}_{uuid.uuid4().hex[:8]}"
        )
        os.replace(stage_dir, final_dir)
        stage_context.cleanup()
        artifact_paths = [final_dir / path.name for path in artifact_paths]
        print(
            f"Created {len(artifact_paths)} BM25 shards for {total_documents} documents "
            f"in {time.time() - start_time:.1f}s"
        )
        return artifact_paths
    finally:
        stage_context.cleanup()


def search_sharded_bm25(
    index_paths: list[Path],
    query_list: list[dict],
    top_k: int = 20,
) -> dict[str, dict[str, float]]:
    """Return global top-k results by merging shard results with shared BM25 scores."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    if not index_paths:
        raise ValueError("index_paths must contain at least one shard")

    index_paths = [Path(path) for path in index_paths]
    with (index_paths[0].parent / "global_stats.pkl").open("rb") as source:
        global_stats = pickle.load(source)

    candidates_by_query = {str(query["id"]): [] for query in query_list}
    tokenized_queries = {
        str(query["id"]): preprocess_and_tokenize(query.get("text", "") or "")
        for query in query_list
    }
    for index_path in tqdm(index_paths, desc="Searching BM25 shards", unit="shard"):
        with index_path.open("rb") as source:
            artifact = pickle.load(source)
        bm25 = artifact["bm25"]
        bm25.idf = global_stats["idf"]
        bm25.average_idf = global_stats["average_idf"]
        bm25.avgdl = global_stats["avgdl"]

        for query in query_list:
            query_id = str(query["id"])
            if query_id not in candidates_by_query:
                continue
            query_tokens = tokenized_queries[query_id]
            scores = np.nan_to_num(bm25.get_scores(query_tokens), nan=0.0)
            count = min(top_k, len(scores))
            if count == 0:
                continue
            positions = np.argpartition(scores, -count)[-count:]
            candidates_by_query[query_id].extend(
                (float(scores[position]), str(artifact["doc_ids"][position]))
                for position in positions
            )

    results = {}
    for query in query_list:
        query_id = str(query["id"])
        best = heapq.nlargest(
            top_k,
            candidates_by_query.get(query_id, []),
            key=lambda item: (item[0], item[1]),
        )
        results[query_id] = [
            (doc_id, score) for score, doc_id in best
        ]

    return {
        query_id: {doc_id: score for doc_id, score in ranked}
        for query_id, ranked in results.items()
    }


def load_bm25_results(
    dataset_name: str = "BioASQ",
    results_path: Path | None = None,
) -> dict[str, dict[str, float]]:
    """Load BM25 results for a dataset in search_sharded_bm25's return format."""
    if results_path is None:
        results_path = (
            Path(__file__).resolve().parents[1]
            / dataset_name
            / "data"
            / "Results"
            / f"{dataset_name}_BM25_results.json"
        )
    else:
        results_path = Path(results_path)

    with results_path.open("r", encoding="utf-8") as source:
        raw_results = json.load(source)

    if not isinstance(raw_results, dict):
        raise ValueError(f"Expected a JSON object in {results_path}")

    results: dict[str, dict[str, float]] = {}
    for query_id, document_scores in raw_results.items():
        if not isinstance(document_scores, dict):
            raise ValueError(f"Expected an object of document scores for query {query_id!r}")

        normalized_scores = {}
        for document_id, score in document_scores.items():
            if isinstance(score, bool) or not isinstance(score, (int, float)):
                raise ValueError(
                    f"Expected a numeric score for query {query_id!r}, document {document_id!r}"
                )
            if not math.isfinite(score):
                raise ValueError(
                    f"Non-finite score for query {query_id!r}, document {document_id!r}"
                )
            normalized_scores[str(document_id)] = float(score)

        results[str(query_id)] = normalized_scores

    return results
