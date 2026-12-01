import csv
from collections import defaultdict
from pathlib import Path
import pandas as pd
import numpy as np
from huggingface_hub.utils import tqdm
from sentence_transformers import SentenceTransformer, util
from nltk.tokenize import sent_tokenize
import torch
from torch.utils.data import DataLoader
import logging

DATA_PATH = Path(__file__).resolve().parents[0] / "data"
sentence_model = SentenceTransformer('copenlu/spiced')
start_idx = 0  # start
end_idx = 1048  # end

def load_dense_retrive_results(output_filename):
    DF_DATA_PATH = Path(__file__).resolve().parents[1] / output_filename / "data" / "Results"

    # File paths
    corpus_path = DATA_PATH / "scifact_corpus.csv"
    questions_path = DATA_PATH / "TrainDs" / "scifact_claims_train.csv"
    output_path = DF_DATA_PATH / f"{output_filename}_retrieval_results_dense.csv"


    if not output_path.is_file() or 'doc_id' not in pd.read_csv(output_path, nrows=0).columns:
        print("File di output non trovato. Avvio del retrieval denso...")
        # Caricamento dei dati
        print("Caricamento dei file CSV...")
        corpus = pd.read_csv(corpus_path)
        queries = pd.read_csv(questions_path)

        # Assicurati che le colonne esistano
        assert 'doc_id' in corpus.columns, "Il corpus deve avere una colonna 'doc_id'."
        assert 'abstract' in corpus.columns, "Il corpus deve avere una colonna 'abstract'."
        assert 'claim' in queries.columns, "Il file delle query deve avere una colonna 'claim'."

        # Prepara i documenti e le query
        corpus_documents = corpus[['doc_id', 'abstract']].dropna(subset=['doc_id', 'abstract'])
        document_ids = corpus_documents['doc_id'].tolist()
        documents = corpus_documents['abstract'].tolist()
        claims = queries['claim'].dropna().tolist()

        # Controllo dei documenti
        if not documents:
            raise ValueError("La lista dei documenti è vuota.")
        if not claims:
            raise ValueError("La lista delle query è vuota.")

        # Verifica della GPU
        if not torch.cuda.is_available():
            raise EnvironmentError("GPU non disponibile. Assicurati di avere una GPU configurata correttamente.")
        device = 'cuda'

        # Caricamento del modello SBERT
        print("Caricamento del modello SBERT...")
        model = SentenceTransformer('multi-qa-MiniLM-L6-cos-v1', device=device)

        # Funzione per codificare i documenti in batch
        def encode_in_batches(model, documents, batch_size=32):
            print("Codifica dei documenti in batch...")
            dataloader = DataLoader(documents, batch_size=batch_size)
            embeddings = []
            for batch in tqdm(dataloader, desc="Encoding documents", unit="batch", total=len(dataloader)):
                batch_embeddings = model.encode(batch, convert_to_tensor=True, device=device)
                embeddings.append(batch_embeddings)
            return torch.cat(embeddings)

        # Codifica dei documenti
        document_embeddings = encode_in_batches(model, documents)

        # Lista per i risultati finali
        results = []

        # Iterazione sulle query
        for idx, query in tqdm(enumerate(claims), desc="Processing queries", unit="query", total=len(claims)):
            # Codifica della query
            query_embedding = model.encode(query, convert_to_tensor=True, device=device)

            # Calcolo dei punteggi di similarità
            dense_scores = util.cos_sim(query_embedding, document_embeddings).squeeze().tolist()

            # Ordina i documenti in base ai punteggi
            ranked_indices = np.argsort(dense_scores)[::-1]
            ranked_docs = [
                (document_ids[i], documents[i], dense_scores[i])
                for i in ranked_indices
            ]

            # Salva i top 5 risultati per la query
            for rank, (doc_id, doc, score) in enumerate(ranked_docs[:5], start=1):
                results.append({
                    'query': query,
                    'doc_id': doc_id,
                    'document': doc,
                    'score': score,
                    'rank': rank
                })

        # Salva i risultati in un file CSV
        results_df = pd.DataFrame(results)
        results_df.to_csv(output_path, index=False)

        print(f"Processo completato. Risultati salvati in: {output_path}")

    else:
        print("File di output trovato. Caricamento dei risultati...")

    results_df = pd.read_csv(output_path)
    return results_df

def search_top_k_sentences(results_df, output_filename, k=3):
    DF_DATA_PATH = Path(__file__).resolve().parents[1] / output_filename / "data" / "Results"

    claims = results_df['query'].unique().tolist()

    claim_sentences = []
    for claim in tqdm(claims, desc="Tokenizing abstracts", unit="claim"):
        claim_docs = results_df[results_df['query'] == claim][['doc_id', 'document']].itertuples(
            index=False, name=None
        )
        all_sentences = []
        for doc_id, doc in claim_docs:
            sentences = sent_tokenize(doc)
            all_sentences.append((doc_id, sentences))
        claim_sentences.append(all_sentences)

    # Trova le prime 3 frasi più simili alla query da ciascun documento, per condensarlo nelle parti più importanti.
    top_sentences = []
    for idx in tqdm(range(start_idx, min(end_idx, len(claims))), desc="Processing claims", unit="claim"):
        claim = claims[idx]

        if idx - start_idx >= len(claim_sentences):
            print(f"Warning: claim index {idx} out of range")
            continue

        sents_per_doc = claim_sentences[idx - start_idx]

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
        top_sentences.append(doc_top_sentences)

        # Crea una lista di frasi selezionate per ciascun claim, basata sulle frasi più simili.
    selected_sentences = []
    for doc_sents, doc_top_sents in tqdm(zip(claim_sentences, top_sentences), desc="Selecting top sentences",
                                         unit="claim"):
        doc_selected_sents = []
        for (doc_id, sents), (top_doc_id, top) in zip(doc_sents, doc_top_sents):
            selected_sents = np.array(sents)[top]
            doc_selected_sents.append((doc_id, selected_sents))
        selected_sentences.append(doc_selected_sents)

    # Crea una lista congiunta di claims concatenati e prove, in forma di "claim [SEP] evidence1 evidence2 evidence3"
    joint_list = []
    for idx in tqdm(range(start_idx, min(end_idx, len(claims))), desc="Creating joint list", unit="claim"):
        claim = claims[idx]
        for doc_id, sents in selected_sentences[idx - start_idx]:
            joint = claim + " [SEP] "
            for s in sents:
                joint += s + f" [{doc_id}] "
            joint_list.append(joint)

    # ---------------------------------------------------- SAVE TO FILE TO TXT ---------------------------------------------
    # Salva la lista congiunta in un file di testo
    output_filepath = DF_DATA_PATH / f"{output_filename}_k20_sentences.txt"
    with open(output_filepath, "w", encoding="utf-8") as f:
        for line in joint_list:
            f.write(line)
            f.write("\n")

    print(f"File CSV generato: {output_filepath}")

    # --------------------------------------------------- SAVE TO FILE TO CSV ---------------------------------------------
    # Salva la lista congiunta in un file CSV
    # Leggere il file di testo output_filepath che é il risultato salvato nel file txt
    with open(output_filepath, 'r', encoding='utf-8') as file:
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
    csv_file_path = DF_DATA_PATH / f"{output_filename}_k20_sentences.csv"
    with open(csv_file_path, 'w', newline='', encoding='utf-8') as csvfile:
        csvwriter = csv.writer(csvfile)
        # Scrivere l'intestazione
        csvwriter.writerow(['Frase', 'Sentences Concatenate'])

        # Scrivere i dati raggruppati
        for frase, sentences in tqdm(frase_dict.items(), desc="Writing to CSV", unit="frase"):
            sentences_concat = ' '.join(sentences)
            csvwriter.writerow([frase, sentences_concat])

    print(f"File CSV generato: {csv_file_path}")
