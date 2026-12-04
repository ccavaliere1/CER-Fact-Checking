import csv
import argparse
import random
from pathlib import Path

from huggingface_hub.utils import tqdm

DATA_DIR = Path(__file__).resolve().parent
INPUT_PATH = DATA_DIR / "pubmed_landscape_abstracts.csv"
OUTPUT_PATH = DATA_DIR / "pubmed_1-5M_abstracts.csv"

SAMPLE_SIZE = 1_500_000
SEED = None  # Imposta un intero, ad esempio 42, per ripetere lo stesso campionamento


def repair_pubmed_csv_in_place(path: Path) -> dict[str, int]:
    """Rimuove dal CSV i record con PMID non numerico o AbstractText vuoto."""
    path = Path(path)

    def file_state() -> tuple[int, int, int, int]:
        stat = path.stat()
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns

    def csv_records(source):
        raw_lines: list[bytes] = []
        first_line = True

        def decoded_lines():
            nonlocal first_line
            while line := source.readline():
                raw_lines.append(line)
                encoding = "utf-8-sig" if first_line else "utf-8"
                first_line = False
                yield line.decode(encoding)

        reader = csv.reader(decoded_lines(), strict=True)
        while True:
            try:
                row = next(reader)
            except StopIteration:
                return
            except csv.Error as exc:
                raise ValueError(
                    f"CSV malformato vicino alla riga fisica {reader.line_num}: {exc}"
                ) from exc

            raw_record = b"".join(raw_lines)
            raw_lines.clear()
            yield row, raw_record

    initial_state = file_state()
    with path.open("rb") as source:
        rows = iter(csv_records(source))
        try:
            header, _ = next(rows)
        except StopIteration:
            raise ValueError(f"Il CSV è vuoto: {path}") from None

        for column in ("PMID", "AbstractText"):
            if header.count(column) != 1:
                raise ValueError(f"Colonna '{column}' assente o duplicata nell'header.")

        pmid_index = header.index("PMID")
        abstract_index = header.index("AbstractText")

        def is_valid(row: list[str]) -> bool:
            return (
                len(row) == len(header)
                and row[pmid_index].strip().isascii()
                and row[pmid_index].strip().isdecimal()
                and bool(row[abstract_index].strip())
                and "\x00" not in row[abstract_index]
            )

        checked = 0
        invalid = 0
        for row, _ in tqdm(rows, desc="Verifica CSV PubMed", unit="record"):
            checked += 1
            if not is_valid(row):
                invalid += 1

    if file_state() != initial_state:
        raise RuntimeError("Il file è cambiato durante la verifica; riparazione annullata.")

    if invalid == 0:
        print(f"Verifica completata: {checked} record validi, nessuna riga da rimuovere.")
        return {"records_checked": checked, "rows_removed": 0}

    # La prima passata ha verificato il CSV; ora compatta i record validi in-place.
    written = 0
    with path.open("r+b") as file:
        rows = iter(csv_records(file))
        _, raw_header = next(rows)
        write_position = len(raw_header)

        for row, raw_record in tqdm(rows, desc="Riparazione CSV PubMed", unit="record"):
            read_position = file.tell()
            if is_valid(row):
                file.seek(write_position)
                file.write(raw_record)
                write_position += len(raw_record)
                written += 1
            file.seek(read_position)

        file.truncate(write_position)
        file.flush()

    print(f"Riparazione completata: rimossi {invalid} record; mantenuti {written}.")
    return {
        "records_checked": checked,
        "rows_removed": invalid,
        "records_kept": written,
    }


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
    repair_pubmed_csv_in_place(INPUT_PATH)