import csv
import os
import tempfile
from pathlib import Path

# DA INSERIRE NELLA CARTELLA CONTENENTE I FILE CSV DA PULIRE, RIMUOVENDO LE RIGHE CON "NEI" NELLA COLONNA "TRUE LABEL"

def clean_csv(csv_path: Path) -> tuple[int, int]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames:
            return 0, 0

        label_column = next(
            (
                column
                for column in reader.fieldnames
                if column.strip().lower() == "true label"
            ),
            None,
        )
        if label_column is None:
            raise ValueError(f"'True Label' column not found in {csv_path}")

        fieldnames = reader.fieldnames
        kept_rows = []
        removed_count = 0

        for row in reader:
            if (row.get(label_column) or "").strip().upper() == "NEI":
                removed_count += 1
            else:
                kept_rows.append(row)

    temp_file = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        dir=csv_path.parent,
        delete=False,
    )
    temp_path = Path(temp_file.name)

    try:
        with temp_file:
            writer = csv.DictWriter(
                temp_file,
                fieldnames=fieldnames,
                extrasaction="ignore",
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(kept_rows)
        os.replace(temp_path, csv_path)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise

    return removed_count, len(kept_rows)


def main() -> None:
    folder = Path(__file__).resolve().parent
    csv_files = sorted(folder.glob("*.csv"))

    if not csv_files:
        print(f"No CSV files found in {folder}")
        return

    for csv_path in csv_files:
        removed_count, kept_count = clean_csv(csv_path)
        print(
            f"{csv_path.name}: removed {removed_count} NEI rows, "
            f"kept {kept_count} rows"
        )


if __name__ == "__main__":
    main()