from pathlib import Path

import pandas as pd

from PolibaCER.Replica.BioASQ.DataCreator.DatasetMaker import get_bioasq_data


RESULTS_PATH = Path(__file__).resolve().parent


def load_failed_justifications():
    """Load and combine all failed_justification CSV files in this directory."""
    csv_paths = sorted(RESULTS_PATH.glob("failed_justification*.csv"))
    if not csv_paths:
        raise FileNotFoundError(
            f"No failed_justification CSV files found in {RESULTS_PATH}"
        )

    dataframes = [pd.read_csv(path) for path in csv_paths]
    failed_data = pd.concat(dataframes, ignore_index=True)
    if "Claim" not in failed_data.columns:
        raise ValueError(
            "The failed_justification CSV files must contain a 'Claim' column."
        )
    return failed_data


def get_failed_bioasq_data():
    """Return DatasetMaker data restricted to claims in failed_justification CSVs."""
    failed_data = load_failed_justifications()
    failed_claims = failed_data["Claim"].dropna().unique()

    bioasq_data = get_bioasq_data()
    bioasq_dataframe = pd.DataFrame(bioasq_data)
    filtered_dataframe = bioasq_dataframe.loc[
        bioasq_dataframe["claims"].isin(failed_claims)
    ].reset_index(drop=True)

    return filtered_dataframe.to_dict(orient="list")
