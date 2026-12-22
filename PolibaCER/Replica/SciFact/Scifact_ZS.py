import re
from pathlib import Path
import pandas as pd
import torch
from huggingface_hub.utils import tqdm
from sklearn.metrics import precision_score, recall_score, f1_score
from transformers import pipeline, AutoTokenizer
from PolibaCER.Replica.FactCheck.Justifiyer import justify_dataframe
from PolibaCER.Replica.SciFact.Dense_Retriver import search_top_k_sentences, load_dense_retrive_results
from PolibaCER.Replica.SciFact.DataCreator.DatasetMaker import get_scifact_data
from PolibaCER.Replica.FactCheck.ZS_DeBerta import generate_classification
from PolibaCER.Replica.FactCheck.PM_API import fetch_pubmed_documents

DATA_PATH = Path(__file__).resolve().parents[0] / "data" / "Results"
scifact_path = DATA_PATH / "Scifact_k20_sentences.csv"
final_result_name = "Scifact_ZS_final_results"
justificated_outpath = DATA_PATH / "Scifact_justified_results.csv"

# ------------------------------ PARAMTERI
# LLM_MODEL = "bartowski/Qwen2.5-7B-Instruct-GGUF:Q6_K"
# LLM_MODEL = "google/diffusiongemma-26b-a4b-it"
# LLM_MODEL = "gemma-4-31b-it"
LLM_MODEL = "gemini-3.5-flash-lite"
# LLM_MODEL = "ERROR-TEST"
START_INDEX = 0
NUM_ROWS = 499 #807
NEW_JUSTIFICATION = False  # Set to True to generate new justifications, False to use existing ones
LOCAL_RETRIVAL = True  # Set to True to use local BM25 retrieval, False to fetch from PubMed API
EXCLUDE_NEI = False
# ------------------------------

# -------------------------------------------- LOAD DATA ------------------------------------------- #
train_data, val_data, test_data = get_scifact_data()
claims = train_data["claims"]
true_labels = train_data["labels"]

label_mapping = {
    "SUPPORT": "True",
    "CONTRADICT": "False",
    "NEI": "NEI",
}

true_labels = []
for label in train_data["labels"]:
    normalized_label = str(label).strip().upper()
    if normalized_label not in label_mapping:
        raise ValueError(f"Etichetta SciFact non riconosciuta: {label!r}")
    true_labels.append(label_mapping[normalized_label])

# -------------------------------------------- LOAD DENSE RETRIVER RESULTS ------------------------------------------- #
dr_results = load_dense_retrive_results("SciFact")

# -------------------------------------------- START RETRIVAL ------------------------------------------- #
if not scifact_path.exists():
    print(f"Nessun file '{scifact_path}' trovato su disco.\nCreo il file...")
    if LOCAL_RETRIVAL:
        search_top_k_sentences(dr_results, output_filename="Scifact", k=3)
    else:
        abstracts = fetch_pubmed_documents(claims, folder_name="Scifact", retmax=20)

# --------------------------------------------- JUSTIFY DATAFRAME ------------------------------------------- #
dataframe = pd.read_csv(scifact_path)
print("Dataframe loaded successfully. Starting justification process...")

if NEW_JUSTIFICATION or not justificated_outpath.exists():
    dfj = justify_dataframe(dataframe, start_index=START_INDEX, num_rows=NUM_ROWS, llm_model=LLM_MODEL)
else:
    print(f"Loading existing justified dataframe from {justificated_outpath}...")
    dfj = pd.read_csv(justificated_outpath)

true_labels_dataframe = pd.DataFrame({
    "Frase": claims,
    "True Label": true_labels,
}).drop_duplicates(subset="Frase", keep="first")

if EXCLUDE_NEI:
    nei_claims = true_labels_dataframe.loc[
        true_labels_dataframe["True Label"] == "NEI", "Frase"
    ]
    dfj = dfj.loc[~dfj["Claim"].isin(nei_claims)]
    dfj = dfj[
        dfj["Predicted label"].astype("string").str.strip().str.lower() != "nei"
    ]
    print("Excluding claims with True Label or Predicted label 'NEI' from dfj.")

# pulire il dataframe da righe con valori inutilizzabili
predicted_labels = dfj["Predicted label"].astype("string").str.strip().str.lower()
failed_mask = predicted_labels.isna() | predicted_labels.isin(["", "nan", "none", "<na>"])

failed_justification = dfj.loc[failed_mask].copy()
failed_justification.to_csv(DATA_PATH / "failed_justification.csv", index=False)

dfj = dfj.loc[~failed_mask].copy()
dfj = dfj.drop_duplicates(subset=["Claim"], keep="first").reset_index(drop=True)

if not EXCLUDE_NEI:
    # Save the justified dataframe to a CSV file
    dfj.to_csv(justificated_outpath, index=False)
    print(f"Justified dataframe saved to {justificated_outpath}")

# --------------------------------------------- FINAL DATAFRAME ------------------------------------------- #
justified_rows = dfj.loc[
    dfj["Justification"].notna()
    & dfj["Justification"].astype(str).str.strip().ne("")
].copy()

source_dataframe = dataframe.merge(true_labels_dataframe, on="Frase", how="left", validate="many_to_one")
final_dataframe = source_dataframe.merge(justified_rows, left_on="Frase", right_on="Claim", how="inner", validate="many_to_one")

if final_dataframe["True Label"].isna().any():
    missing = final_dataframe["True Label"].isna().sum()
    print(f"Removing {missing} rows with missing 'True Label'.")
    final_dataframe = final_dataframe.dropna(subset=["True Label"]).copy()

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

# -------------------------------------------- JUSTIFICATION METRICS ------------------------------------------- #
if not EXCLUDE_NEI:
    precision_for_class = precision_score(final_dataframe['True Label'], final_dataframe['Predicted Label'], labels=["True", "False", "NEI"], average=None)
    precision = precision_score(final_dataframe["True Label"], final_dataframe["Predicted Label"], average="macro")
    recall = recall_score(final_dataframe["True Label"], final_dataframe["Predicted Label"], average="macro")
    f1 = f1_score(final_dataframe["True Label"], final_dataframe["Predicted Label"], average="macro")
    f1_for_class = f1_score(final_dataframe['True Label'], final_dataframe['Predicted Label'], labels=["True", "False", "NEI"], average=None)

    print("--------------------------------------------- JUSTIFICATION METRICS -------------------------------------------")
    print(f"Precision per class: {precision_for_class}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"F1 per class: {f1_for_class}")
    print("--------------------------------------------------------------------------------------------------------------")


# -------------------------------------------- ZERO-SHOT CLASIFICATION ------------------------------------------- #
device = 0 if torch.cuda.is_available() else -1
model_name = "MoritzLaurer/deberta-v3-large-zeroshot-v1.1-all-33"
tokenizer = AutoTokenizer.from_pretrained(model_name)
zeroshot_classifier = pipeline("zero-shot-classification", model=model_name, tokenizer=tokenizer, device=device)

results = []
classes = ["True", "False", "NEI"] if not EXCLUDE_NEI else ["True", "False"]
with open(f"{DATA_PATH / final_result_name}.txt", 'w', encoding='utf-8') as file:
    for idx, (_, row) in tqdm(enumerate(final_dataframe.iterrows()), desc="Classifying claims", unit="claim", total=len(final_dataframe)):
        validity = generate_classification(row, classes=classes, zeroshot_classifier=zeroshot_classifier)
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
    df["True Label"].isin(["true", "false", "nei"])
    & df["label"].isin(["true", "false", "nei"])
]
if eval_df.empty:
    raise ValueError("No valid true/NEI/false label pairs available to compute metrics.")

labels = ["true", "false", "nei"] if not EXCLUDE_NEI else ["true", "false"]
precision_per_class = precision_score(eval_df["True Label"], eval_df["label"], labels=labels, average=None, zero_division=0)
precision = precision_score(eval_df["True Label"], eval_df["label"], average="macro", zero_division=0)
recall = recall_score(eval_df["True Label"], eval_df["label"], average="macro")
f1 = f1_score(eval_df["True Label"], eval_df["label"], average="macro")
f1_per_class = f1_score(eval_df['True Label'], eval_df['label'], labels=labels, average=None)

print("--------------------------------------------- CLASSIFICATION METRICS -------------------------------------------")
print(f"Precision per class: {precision_per_class}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1 Score: {f1:.4f}")
print(f"F1 per class: {f1_per_class}")
print("--------------------------------------------------------------------------------------------------------------")