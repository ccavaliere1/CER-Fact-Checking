from pathlib import Path
import pandas as pd

file_path = Path(
    r"C:\RedFoX_Studio\Politecnico\Laurea Magistrale\Information Retrieval"
    r"\CER-Fact-Checking\PolibaCER\Replica\SciFact\data\TrainDS\scifact_claims_validation_woNEI.csv"
)



df = pd.read_csv(file_path, dtype={"evidence_doc_id": "string"})
df["evidence_label"] = (
    df["evidence_label"].fillna("").astype(str).str.strip().replace("", "NEI")
)
df["evidence_doc_id"] = df["evidence_doc_id"].str.replace(r"\.0$", "", regex=True)

output_path = file_path.with_name(f"{file_path.stem}_NEI{file_path.suffix}")
df.to_csv(output_path, index=False)

print(f"File salvato in: {output_path}")