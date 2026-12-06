import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from nltk import sent_tokenize
from tqdm import tqdm
from PolibaCER.Replica.FactCheck.BM25 import build_bm25_index, seach_bm25, save_bm25_results_json
from PolibaCER.Replica.BioASQ.DataCreator.DatasetMaker import get_bioasq_data
from PolibaCER.Replica.HealthFC.DataCreator.DatasetMaker import get_healthfc_data
from PolibaCER.Replica.FactCheck.Sparse_Retriever import start_BM25_retrieval
from PolibaCER.Replica.FactCheck.BM25 import seach_bm25
from sentence_transformers import SentenceTransformer, util
from PolibaCER.Replica.data.BM25_Sharded import build_sharded_bm25_indexes, search_sharded_bm25, load_bm25_results


def load_top20_abstracts(corpus_path: Path, *retrieval_results: dict) -> dict[str, str]:
    """Load only abstracts referenced by the supplied top-k retrieval results."""
    selected_doc_ids = {
        str(doc_id)
        for results in retrieval_results
        for document_results in results.values()
        for doc_id in document_results
    }
    abstract_dict = {}
    with Path(corpus_path).open(
        mode="r", encoding="utf-8", errors="replace", newline=""
    ) as abstracts_file:
        reader = csv.DictReader(abstracts_file)
        for row in tqdm(reader, desc="Loading top-20 abstracts", unit="abstract"):
            doc_id = str(row["PMID"])
            if doc_id in selected_doc_ids:
                abstract_dict[doc_id] = row.get("AbstractText", "")
                selected_doc_ids.remove(doc_id)
                if not selected_doc_ids:
                    break

    if selected_doc_ids:
        print(f"Skipping {len(selected_doc_ids)} result IDs not found in {corpus_path}")
    return abstract_dict







start_idx = 0  # start
end_idx = 1048  # end
PUBMED_DB = "pubmed_landscape_abstracts.csv"
# PUBMED_DB = "PubMed_p205.csv"
# PUBMED_DB = "pubmed_1-5M_abstracts.csv"

sentence_model = SentenceTransformer('copenlu/spiced')

bioasq_data = get_bioasq_data()
bioasq_claims = bioasq_data["claims"]

healthfc_data = get_healthfc_data()
healthfc_claims = healthfc_data["claims"]

corpus = Path(__file__).resolve().parent / PUBMED_DB
# index_paths = build_sharded_bm25_indexes(corpus, n_parts=20, min_df=10)




DF_DATA_PATH = Path(__file__).resolve().parents[0] / "k20_landscape_results"

bioasq_query_list = []
for idx, claim in enumerate(bioasq_claims[start_idx:end_idx]):
    claim = claim.lower()
    bioasq_query_list.append({"id": str(idx + start_idx), "text": claim})

healthfc_query_list = []
for idx, claim in enumerate(healthfc_claims[start_idx:end_idx]):
    claim = claim.lower()
    healthfc_query_list.append({"id": str(idx + start_idx), "text": claim})

# bioasq_results = search_sharded_bm25(index_paths, bioasq_query_list, top_k=20)
# save_bm25_results_json(bioasq_results, "BioASQ")
# healthfc_results = search_sharded_bm25(index_paths, healthfc_query_list, top_k=20)
# save_bm25_results_json(healthfc_results, "HealthFC")



bioasq_results = load_bm25_results("BioASQ")
healthfc_results = load_bm25_results("HealthFC")


# ------------------------------------------------- SELECT TOP SENTENCES -------------------------------------------------
abstract_dict = load_top20_abstracts(
    Path(__file__).resolve().parent / PUBMED_DB,
    bioasq_results,
    healthfc_results,
)

# Rimappa tutti gli ID dei documenti dai risultati.
bioasq_remapped_all_ids = []
for claim_id, document_results in tqdm(bioasq_results.items(), desc="BIOASQ - Remapping document IDs", unit="claim"):
    remapped_ids = []
    for doc_id, score in document_results.items():
        if doc_id in abstract_dict:
            remapped_ids.append(doc_id)
        else:
            print(f"Skipping invalid doc_id: {doc_id}")
    bioasq_remapped_all_ids.append(remapped_ids)

healthfc_remapped_all_ids = []
for claim_id, document_results in tqdm(healthfc_results.items(), desc="HealthFC - Remapping document IDs", unit="claim"):
    remapped_ids = []
    for doc_id, score in document_results.items():
        if doc_id in abstract_dict:
            remapped_ids.append(doc_id)
        else:
            print(f"Skipping invalid doc_id: {doc_id}")
    healthfc_remapped_all_ids.append(remapped_ids)






# Crea una lista di frasi per ciascun documento associato a ciascun claim.
bioasq_claim_sentences = []
for ids in tqdm(bioasq_remapped_all_ids, desc="BIOASQ - Tokenizing abstracts", unit="abstract"):
    all_sentences = []
    for doc_id in ids:
        abstract = abstract_dict[doc_id]
        sentences = sent_tokenize(abstract)
        all_sentences.append((doc_id, sentences))
    bioasq_claim_sentences.append(all_sentences)

healthfc_claim_sentences = []
for ids in tqdm(healthfc_remapped_all_ids, desc="HealthFC - Tokenizing abstracts", unit="abstract"):
    all_sentences = []
    for doc_id in ids:
        abstract = abstract_dict[doc_id]
        sentences = sent_tokenize(abstract)
        all_sentences.append((doc_id, sentences))
    healthfc_claim_sentences.append(all_sentences)






# Trova le prime 3 frasi più simili alla query da ciascun documento, per condensarlo nelle parti più importanti.
bioasq_top_sentences = []
for idx in tqdm(range(start_idx, min(end_idx, len(bioasq_claims))), desc="BIOASQ - Processing claims", unit="claim"):
    claim = bioasq_claims[idx]

    if idx - start_idx >= len(bioasq_claim_sentences):
        print(f"Warning: claim index {idx} out of range")
        continue

    sents_per_doc = bioasq_claim_sentences[idx - start_idx]

    doc_top_sentences = []
    for doc_id, sents in sents_per_doc:
        sents_embeddings = sentence_model.encode(sents, convert_to_tensor=True)
        claim_embedding = sentence_model.encode(claim, convert_to_tensor=True)
        cos_scores = util.cos_sim(claim_embedding, sents_embeddings)[0]

        new_k = 3
        if len(sents) < 3:
            new_k = len(sents)

        top_results = torch.topk(cos_scores, k=new_k)

        np_results = top_results[1].detach().cpu().numpy()
        np_results = np_results[np_results < len(sents)]  # Filtra gli indici fuori range
        doc_top_sentences.append((doc_id, np_results))
    bioasq_top_sentences.append(doc_top_sentences)


healthfc_top_sentences = []
for idx in tqdm(range(start_idx, min(end_idx, len(healthfc_claims))), desc="HealthFC - Processing claims", unit="claim"):
    claim = healthfc_claims[idx]

    if idx - start_idx >= len(healthfc_claim_sentences):
        print(f"Warning: claim index {idx} out of range")
        continue

    sents_per_doc = healthfc_claim_sentences[idx - start_idx]

    doc_top_sentences = []
    for doc_id, sents in sents_per_doc:
        sents_embeddings = sentence_model.encode(sents, convert_to_tensor=True)
        claim_embedding = sentence_model.encode(claim, convert_to_tensor=True)
        cos_scores = util.cos_sim(claim_embedding, sents_embeddings)[0]

        new_k = 3
        if len(sents) < 3:
            new_k = len(sents)

        top_results = torch.topk(cos_scores, k=new_k)

        np_results = top_results[1].detach().cpu().numpy()
        np_results = np_results[np_results < len(sents)]  # Filtra gli indici fuori range
        doc_top_sentences.append((doc_id, np_results))
    healthfc_top_sentences.append(doc_top_sentences)








# Crea una lista di frasi selezionate per ciascun claim, basata sulle frasi più simili.
bioasq_selected_sentences = []
for doc_sents, doc_top_sents in tqdm(zip(bioasq_claim_sentences, bioasq_top_sentences), desc="BioASQ - Selecting top sentences", unit="claim"):
    doc_selected_sents = []
    for (doc_id, sents), (top_doc_id, top) in zip(doc_sents, doc_top_sents):
        selected_sents = np.array(sents)[top]
        doc_selected_sents.append((doc_id, selected_sents))
    bioasq_selected_sentences.append(doc_selected_sents)


healthfc_selected_sentences = []
for doc_sents, doc_top_sents in tqdm(zip(healthfc_claim_sentences, healthfc_top_sentences), desc="HealthFC - Selecting top sentences", unit="claim"):
    doc_selected_sents = []
    for (doc_id, sents), (top_doc_id, top) in zip(doc_sents, doc_top_sents):
        selected_sents = np.array(sents)[top]
        doc_selected_sents.append((doc_id, selected_sents))
    healthfc_selected_sentences.append(doc_selected_sents)





# Crea una lista congiunta di claims concatenati e prove, in forma di "claim [SEP] evidence1 evidence2 evidence3"
bioasq_joint_list = []
for idx in tqdm(range(start_idx, min(end_idx, len(bioasq_claims))), desc="BioASQ - Creating joint list", unit="claim"):
    claim = bioasq_claims[idx]
    for doc_id, sents in bioasq_selected_sentences[idx - start_idx]:
        joint = claim + " [SEP] "
        for s in sents:
            joint += s + f" [{doc_id}] "
        bioasq_joint_list.append(joint)


healthfc_joint_list = []
for idx in tqdm(range(start_idx, min(end_idx, len(healthfc_claims))), desc="HealthFC - Creating joint list", unit="claim"):
    claim = healthfc_claims[idx]
    for doc_id, sents in healthfc_selected_sentences[idx - start_idx]:
        joint = claim + " [SEP] "
        for s in sents:
            joint += s + f" [{doc_id}] "
        healthfc_joint_list.append(joint)






# ---------------------------------------------------- SAVE TO FILE TO TXT ---------------------------------------------
# Salva la lista congiunta in un file di testo
bioasq_output_filepath = DF_DATA_PATH / f"BioASQ_k20_sentences.txt"
with open(bioasq_output_filepath, "w", encoding="utf-8") as f:
    for line in bioasq_joint_list:
        f.write(line)
        f.write("\n")

print(f"File CSV generato: {bioasq_output_filepath}")

healthfc_output_filepath = DF_DATA_PATH / f"HealthFC_k20_sentences.txt"
with open(healthfc_output_filepath, "w", encoding="utf-8") as f:
    for line in healthfc_joint_list:
        f.write(line)
        f.write("\n")

print(f"File CSV generato: {healthfc_output_filepath}")






# --------------------------------------------------- SAVE TO FILE TO CSV ---------------------------------------------
# Salva la lista congiunta in un file CSV
# Leggere il file di testo output_filepath che é il risultato salvato nel file txt
with open(bioasq_output_filepath, 'r', encoding='utf-8') as file:
    lines = file.readlines()

# Dizionario per raggruppare le frasi e le relative sentence
frase_dict = defaultdict(list)

# Parsing delle linee
for line in lines:
    if '[SEP]' in line:
        # Separare la frase e la sentence
        frase, sentence = line.split('[SEP]')
        sentence = sentence.strip()

        # Aggiungere la sentence al dizionario
        frase_dict[frase.strip()].append(sentence)

# Scrittura nel file CSV
csv_file_path = DF_DATA_PATH / f"BioASQ_k20_sentences.csv"
with open(csv_file_path, 'w', newline='', encoding='utf-8') as csvfile:
    csvwriter = csv.writer(csvfile)
    # Scrivere l'intestazione
    csvwriter.writerow(['Frase', 'Sentences Concatenate'])

    # Scrivere i dati raggruppati
    for frase, sentences in tqdm(frase_dict.items(), desc="Writing to CSV", unit="frase"):
        sentences_concat = ' '.join(sentences)
        csvwriter.writerow([frase, sentences_concat])

print(f"File CSV generato: {csv_file_path}")



# Salva la lista congiunta in un file CSV
# Leggere il file di testo output_filepath che é il risultato salvato nel file txt
with open(healthfc_output_filepath, 'r', encoding='utf-8') as file:
    lines = file.readlines()

# Dizionario per raggruppare le frasi e le relative sentence
frase_dict = defaultdict(list)

# Parsing delle linee
for line in lines:
    if '[SEP]' in line:
        # Separare la frase e la sentence
        frase, sentence = line.split('[SEP]')
        sentence = sentence.strip()

        # Aggiungere la sentence al dizionario
        frase_dict[frase.strip()].append(sentence)

# Scrittura nel file CSV
csv_file_path = DF_DATA_PATH / f"HealthFC_k20_sentences.csv"
with open(csv_file_path, 'w', newline='', encoding='utf-8') as csvfile:
    csvwriter = csv.writer(csvfile)
    # Scrivere l'intestazione
    csvwriter.writerow(['Frase', 'Sentences Concatenate'])

    # Scrivere i dati raggruppati
    for frase, sentences in tqdm(frase_dict.items(), desc="Writing to CSV", unit="frase"):
        sentences_concat = ' '.join(sentences)
        csvwriter.writerow([frase, sentences_concat])

print(f"File CSV generato: {csv_file_path}")