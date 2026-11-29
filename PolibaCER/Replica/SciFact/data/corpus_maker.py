import csv
import json
from pathlib import Path

from huggingface_hub.utils import tqdm


def convert_jsonl_to_csv() -> Path:
    input_path = Path("scifact_corpus.jsonl")
    output_path = Path("scifact_corpus.csv")

    with input_path.open("r", encoding="utf-8") as source, output_path.open(
        "w", encoding="utf-8", newline=""
    ) as destination:
        writer = csv.DictWriter(destination, fieldnames=["doc_id", "title", "abstract"])
        writer.writeheader()

        for line_number, line in tqdm(enumerate(source, start=1), desc="Conversione JSONL a CSV", unit="line"):
            try:
                document = json.loads(line)
                abstract = document["abstract"]
                if isinstance(abstract, list):
                    abstract = " ".join(abstract)
                elif not isinstance(abstract, str):
                    raise ValueError("'abstract' deve essere una stringa o una lista di stringhe")

                writer.writerow({
                    "doc_id": document["doc_id"],
                    "title": document["title"],
                    "abstract": abstract,
                })
            except (json.JSONDecodeError, KeyError, ValueError) as error:
                raise ValueError(f"Errore alla riga {line_number} di {input_path}: {error}") from error

    return output_path

convert_jsonl_to_csv()