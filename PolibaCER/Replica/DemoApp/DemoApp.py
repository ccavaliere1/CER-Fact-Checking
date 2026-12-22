import re
import shutil
from pathlib import Path
import pandas as pd
import torch
from huggingface_hub.utils import tqdm
from transformers import pipeline, AutoTokenizer
from PolibaCER.Replica.FactCheck.Justifiyer import justify_dataframe
from PolibaCER.Replica.DemoApp.DemoClassificator import generate_classification
from PolibaCER.Replica.FactCheck.Sparse_Retriever import start_BM25_retrieval
from PolibaCER.Replica.FactCheck.BM25 import load_bm25_index
from PolibaCER.Replica.FactCheck.PM_API import fetch_pubmed_documents


DATA_PATH = Path(__file__).resolve().parents[0] / "data" / "Results"
demoapp_path = DATA_PATH / "DemoApp_k20_sentences.csv"
final_result_name = "DemoApp_ZS_final_results"
justificated_outpath = DATA_PATH / "DemoApp_justified_result.csv"
# LM_MODEL = "bartowski/Qwen2.5-7B-Instruct-GGUF:Q6_K"
# LLM_MODEL = "google/diffusiongemma-26b-a4b-it"
# LLM_MODEL = "gemma-4-31b-it"
LLM_MODEL = "gemini-3.5-flash-lite"
LOCAL_RETRIVAL = False

def input_claim_text(test_claim=None):
    if test_claim is not None:
        claim = test_claim
    else:
        claim = input("Inserisci un claim in inglese: ")
        print(f"Claim inserito. Attenti giustificazione")

    return claim

# -------------------------------------------- CLEAN PREVIOUS RESULTS FOR THE RUN ------------------------------------------- #

DATA_PATH.mkdir(parents=True, exist_ok=True)
for result_path in DATA_PATH.iterdir():
    if result_path.is_dir() and not result_path.is_symlink():
        shutil.rmtree(result_path)
    else:
        result_path.unlink()
print(f"Contents of {DATA_PATH} cleaned.")

#  ---------------------------------------------- TAKE INPUT --------------------------------------------- #
claim = [input_claim_text()]

# -------------------------------------------- LOAD AND START BM25 INDEX ------------------------------------------- #
if LOCAL_RETRIVAL:
    inverted_index = load_bm25_index()
    start_BM25_retrieval(inverted_index, claim, output_filename="DemoApp")
else:
    abstracts = fetch_pubmed_documents(claim, retmax=20, folder_name="DemoApp")

# --------------------------------------------- JUSTIFY DATAFRAME ------------------------------------------- #
dataframe = pd.read_csv(demoapp_path)
dataframe = dataframe.dropna(axis=0, how="any").reset_index(drop=True)
print("Dataframe loaded successfully. Starting justification process...")
if dataframe.empty:
    raise ValueError("Dataframe is empty. Retrival failed. No claims to justify.")

dfj = justify_dataframe(dataframe, start_index=0, num_rows=len(claim), llm_model=LLM_MODEL)
dfj = dfj.merge(
    dataframe[["Frase", "Sentences Concatenate"]],
    left_on="Claim",
    right_on="Frase",
    how="left",
    validate="one_to_one",
).drop(columns="Frase")

# Remove rows with at least one missing or blank value.
dfj = dfj.replace(r"^\s*$", pd.NA, regex=True)
rows_with_empty_values = dfj.isna().any(axis=1)
removed_rows = rows_with_empty_values.sum()
dfj = dfj.loc[~rows_with_empty_values].copy()
if removed_rows > 0:
    print(f"Removed {removed_rows} rows with empty columns from dfj.")
    print("SOMETHING WENT WRONG DURING JUSTIFICATION")

# Save the justified dataframe to a CSV file
dfj.to_csv(justificated_outpath, index=False)
print(f"Justified dataframe saved to {justificated_outpath}")

# --------------------------------------------- FINAL DATAFRAME ------------------------------------------- #


final_dataframe = dfj.rename(columns={
    "Predicted label": "Predicted Label",
    "Sentences Concatenate": "Sentence_concatenate",
})[[
    "Claim",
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
        validity = generate_classification(row, classes=["True", "False", "NEI"], zeroshot_classifier=zeroshot_classifier)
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
        data.append([sequence, label])
print(f"Risultati zero-shot salvati in {str(DATA_PATH)}/{final_result_name}.csv")

# Crea un DataFrame
df = pd.DataFrame(data, columns=['sequence', 'label'])
df.to_csv(DATA_PATH / f"{final_result_name}.csv", index=False)

# -------------------------------------------- PRINT RESULTS ------------------------------------------- #
print("-------------------------------------------- FINAL RESULTS -------------------------------------------")
print(f"Claim: {final_dataframe['Claim'].iloc[0]}")
print(f"Justificator Predicted Label: {final_dataframe['Predicted Label'].iloc[0]}")
print(f"Sentence: {final_dataframe['Sentence_concatenate'].iloc[0][:400]}")
print(f"Justification: {final_dataframe['Justification'].iloc[0]}")
print("---------------------------------------------------------------------------------------------------")
print(f"CLASSIFICATION RESULTS: {df['label'].iloc[0]}")
