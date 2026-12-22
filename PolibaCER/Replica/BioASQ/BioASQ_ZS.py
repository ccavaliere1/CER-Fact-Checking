import re
from pathlib import Path
import pandas as pd
import torch
from huggingface_hub.utils import tqdm
from sklearn.metrics import precision_score, recall_score, f1_score
from transformers import pipeline, AutoTokenizer
from PolibaCER.Replica.FactCheck.Justifiyer import justify_dataframe
from PolibaCER.Replica.FactCheck.Sparse_Retriever import start_BM25_retrieval
from PolibaCER.Replica.BioASQ.DataCreator.DatasetMaker import get_bioasq_data
from PolibaCER.Replica.BioASQ.data.Results.failed_extractor import get_failed_bioasq_data
from PolibaCER.Replica.FactCheck.BM25 import load_bm25_index
from PolibaCER.Replica.FactCheck.ZS_DeBerta import generate_classification
from PolibaCER.Replica.FactCheck.PM_API import fetch_pubmed_documents

DATA_PATH = Path(__file__).resolve().parents[0] / "data" / "Results"
bioASQ_path = DATA_PATH / "BioASQ_k20_sentences.csv"
final_result_name = "BioASQ_ZS_final_results"
justificated_outpath = DATA_PATH / "BioASQ_justified_results.csv"

# ------------------------------ PARAMTERI
# LLM_MODEL = "bartowski/Qwen2.5-7B-Instruct-GGUF:Q6_K"
# LLM_MODEL = "google/diffusiongemma-26b-a4b-it"
# LLM_MODEL = "gemma-4-31b-it"
LLM_MODEL = "gemini-3.5-flash-lite"
# LLM_MODEL = "ERROR-TEST"
START_INDEX = 0
NUM_ROWS = 499 #745
NEW_JUSTIFICATION = False  # Set to True to generate new justifications, False to use existing ones
LOCAL_RETRIVAL = True  # Set to True to use local BM25 retrieval, False to fetch from PubMed API
# ------------------------------

# -------------------------------------------- LOAD DATA ------------------------------------------- #
bioasq_data = get_bioasq_data()
# bioasq_data = get_failed_bioasq_data()
claims = bioasq_data["claims"]
true_labels = bioasq_data["labels"]

# -------------------------------------------- BM25 INDEX ------------------------------------------- #
if not bioASQ_path.exists():
    print(f"Nessun file '{bioASQ_path}' trovato su disco.\nCreo il file...")
    if LOCAL_RETRIVAL:
        inverted_index = load_bm25_index()
        start_BM25_retrieval(inverted_index, claims, output_filename="BioASQ")
    else:
        fetch_pubmed_documents(claims, folder_name="BioASQ", retmax=20, retrieval_failed_response="")

# --------------------------------------------- JUSTIFY DATAFRAME ------------------------------------------- #
dataframe = pd.read_csv(bioASQ_path)
dataframe = dataframe.dropna(axis=0, how="any").reset_index(drop=True)
print("Dataframe loaded successfully. Starting justification process...")
if dataframe.empty:
    raise ValueError("Dataframe is empty. Retrival failed. No claims to justify.")


if NEW_JUSTIFICATION or not justificated_outpath.exists():
    dfj = justify_dataframe(dataframe, start_index=START_INDEX, num_rows=NUM_ROWS, llm_model=LLM_MODEL)
else:
    print(f"Loading existing justified dataframe from {justificated_outpath}...")
    dfj = pd.read_csv(justificated_outpath)

# pulire il dataframe da righe con valori inutilizzabili
# Separare e salvare le righe con etichetta predetta mancante o non valida
predicted_labels = dfj["Predicted label"].astype("string").str.strip().str.lower()
failed_mask = predicted_labels.isna() | predicted_labels.isin(["", "nan", "none", "<na>"])

failed_justification = dfj.loc[failed_mask].copy()
failed_justification.to_csv(DATA_PATH / "failed_justification.csv", index=False)

dfj = dfj.loc[~failed_mask].copy()
dfj = dfj.drop_duplicates(subset=["Claim"], keep="first").reset_index(drop=True)
# Save the justified dataframe to a CSV file
dfj.to_csv(justificated_outpath, index=False)
print(f"Justified dataframe saved to {justificated_outpath}")

# --------------------------------------------- FINAL DATAFRAME ------------------------------------------- #
justified_rows = dfj.loc[
    dfj["Justification"].notna()
    & dfj["Justification"].astype(str).str.strip().ne("")
].copy()

true_labels_dataframe = pd.DataFrame({
    "Frase": claims,
    "True Label": true_labels,
})

source_dataframe = dataframe.merge(true_labels_dataframe, on="Frase", how="left", validate="one_to_one")
final_dataframe = source_dataframe.merge(justified_rows, left_on="Frase", right_on="Claim", how="inner", validate="one_to_one")

if final_dataframe["True Label"].isna().any():
    missing = final_dataframe["True Label"].isna().sum()
    print(f"Removing {missing} rows with missing 'True Label'.")
    final_dataframe = final_dataframe.dropna(subset=["True Label"]).copy()

final_dataframe["True Label"] = (
    final_dataframe["True Label"].astype("string").str.strip().str.lower()
)

final_dataframe = final_dataframe.rename(columns={
    "Predicted label": "Predicted Label",
    "Sentences Concatenate": "Sentence_concatenate",
})[[
    "Claim",
    "True Label",
    "Predicted Label",
    "Sentence_concatenate",
    "Justification",
]]

final_dataframe.to_csv(DATA_PATH / f"{final_result_name}_no_classfied.csv", index=False)

# -------------------------------------------- ZERO-SHOT CLASIFICATION ------------------------------------------- #
device = 0 if torch.cuda.is_available() else -1
model_name = "MoritzLaurer/deberta-v3-large-zeroshot-v1.1-all-33"
tokenizer = AutoTokenizer.from_pretrained(model_name)
zeroshot_classifier = pipeline("zero-shot-classification", model=model_name, tokenizer=tokenizer, device=device)

results = []
with open(f"{DATA_PATH / final_result_name}.txt", 'w', encoding='utf-8') as file:
    for idx, (_, row) in tqdm(enumerate(final_dataframe.iterrows()), desc="Classifying claims", unit="claim", total=len(final_dataframe)):
        validity = generate_classification(row, classes=["yes", "no"], zeroshot_classifier=zeroshot_classifier)
        output_string = f"row {idx}: {validity}"
        results.append(output_string)
        file.write(output_string + "\n")

# SALVA I RISULTATI IN UN FILE CSV
def parse_line(line):
    sequence_match = re.search(r"'sequence': '(.*?)'", line)
    label_match = re.search(r"'labels': \['(.*?)', '(.*?)'\]", line)

    sequence = sequence_match.group(1) if sequence_match else ''
    label = label_match.group(1) if label_match else ''

    return sequence, label #, true_label

data = []
with open(f"{DATA_PATH / final_result_name}.txt", 'r', encoding='utf-8') as infile:
    for line in infile:
        sequence, label = parse_line(line)
        true_label = final_dataframe.loc[final_dataframe['Claim'] == sequence, 'True Label'].values[0] if not final_dataframe.loc[final_dataframe['Claim'] == sequence].empty else 'NEI'
        data.append([sequence, label, true_label])
print(f"Risultati zero-shot salvati in {str(DATA_PATH)}/{final_result_name}.csv")

# Crea un DataFrame
df = pd.DataFrame(data, columns=['sequence', 'label', 'True Label'])
df.to_csv(DATA_PATH / f"{final_result_name}.csv", index=False)

# -------------------------------------------- METRICS ------------------------------------------- #
df["label"] = df["label"].astype("string").str.strip().str.lower()
df["True Label"] = df["True Label"].astype("string").str.strip().str.lower()

eval_df = df[
    df["True Label"].isin(["yes", "no"])
    & df["label"].isin(["yes", "no"])
]
if eval_df.empty:
    raise ValueError("No valid yes/no label pairs available to compute metrics.")

precision_per_class = precision_score(eval_df['True Label'], eval_df['label'], labels=["yes", "no"], average=None)
precision = precision_score(eval_df["True Label"], eval_df["label"], average="macro")
recall = recall_score(eval_df["True Label"], eval_df["label"], average="macro")
f1 = f1_score(eval_df["True Label"], eval_df["label"], average="macro")
f1_per_class = f1_score(eval_df['True Label'], eval_df['label'], labels=["yes", "no"], average=None)

print("--------------------------------------------- CLASSIFICATION METRICS -------------------------------------------")
print(f"Precision per class: {precision_per_class}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1 Score: {f1:.4f}")
print(f"F1 per class: {f1_per_class}")
print("--------------------------------------------------------------------------------------------------------------")