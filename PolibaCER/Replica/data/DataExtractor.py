import csv
import random
from pathlib import Path

from huggingface_hub.utils import tqdm

DATA_DIR = Path(__file__).resolve().parent
INPUT_PATH = DATA_DIR / "pubmed_landscape_abstracts.csv"
OUTPUT_PATH = DATA_DIR / "pubmed_1-5M_abstracts.csv"

SAMPLE_SIZE = 1_500_000
SEED = None  # Imposta un intero, ad esempio 42, per ripetere lo stesso campionamento


def extract_random_articles(
    input_path: Path,
    output_path: Path,
    sample_size: int = SAMPLE_SIZE,
    seed: int | None = SEED,
) -> None:
    if sample_size <= 0:
        raise ValueError("sample_size deve essere maggiore di zero.")

    if input_path.resolve() == output_path.resolve():
        raise ValueError("Il file di output deve essere diverso dal file di input.")

    # Primo passaggio: conta gli articoli senza conservarli in memoria.
    with input_path.open("r", encoding="utf-8", errors="replace", newline="") as source:
        reader = csv.reader(source)
        header = next(reader, None)
        if header is None:
            raise ValueError(f"Il CSV è vuoto: {input_path}")
        article_count = sum(1 for row in tqdm(reader, desc="Conteggio articoli", unit=" articoli") if row)

        print(f"Il CSV contiene {article_count} articoli. Richiesti {sample_size} articoli casuali.")

    if article_count < sample_size:
        raise ValueError(
            f"Il CSV contiene {article_count} articoli, "
            f"meno dei {sample_size} richiesti."
        )

    rng = random.Random(seed)
    selected_indices = sorted(rng.sample(range(article_count), sample_size))

    # Secondo passaggio: scrive solo gli articoli selezionati.
    with input_path.open("r", encoding="utf-8", errors="replace", newline="") as source:
        reader = csv.reader(source)
        header = next(reader)

        with output_path.open("w", encoding="utf-8", newline="") as destination:
            writer = csv.writer(destination)
            writer.writerow(header)

            selected_position = 0
            article_index = 0

            for row in tqdm(reader, desc="Estrazione articoli", unit=" articoli", total=SAMPLE_SIZE):
                if not row:
                    continue

                if selected_position < sample_size and article_index == selected_indices[selected_position]:
                    writer.writerow(row)
                    selected_position += 1

                article_index += 1

    if selected_position != sample_size:
        raise RuntimeError(
            "Il CSV sembra essere cambiato durante l'estrazione: "
            f"scritte {selected_position} righe su {sample_size}."
        )

    print(f"Estratti {selected_position} articoli in: {output_path}")


if __name__ == "__main__":
    extract_random_articles(INPUT_PATH, OUTPUT_PATH)