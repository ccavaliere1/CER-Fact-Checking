from pathlib import Path

import pandas as pd


DATA_DIR = Path(__file__).resolve().parent
RESULTS_DIR = DATA_DIR.parent / "Results"
INPUT_FILES = (DATA_DIR / "79.csv", DATA_DIR / "176.csv", DATA_DIR / "197.csv", DATA_DIR / "279.csv")
OUTPUT_FILE = RESULTS_DIR / "HealthFC_justified_results_730.csv"


def main():
    dataframes = [pd.read_csv(path) for path in INPUT_FILES]
    if not dataframes[0].columns.equals(dataframes[1].columns):
        raise ValueError("I file CSV hanno intestazioni diverse e non possono essere uniti.")

    merged = pd.concat(dataframes, ignore_index=True)
    if len(merged) != 730:
        raise ValueError(f"Attese 730 righe complessive, trovate {len(merged)}.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    merged.to_csv(OUTPUT_FILE, index=False)
    print(f"Uniti {len(merged)} record in: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
