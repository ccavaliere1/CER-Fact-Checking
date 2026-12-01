from pathlib import Path
import pandas as pd


def get_scifact_data():
    DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "TrainDS"

    scifact_train = pd.read_csv(f"{DATA_PATH}/scifact_claims_train.csv")
    scifact_val = pd.read_csv(f"{DATA_PATH}/scifact_claims_validation.csv")
    scifact_test = pd.read_csv(f"{DATA_PATH}/scifact_claims_test.csv")


    # TRAIN DATA
    # TRAIN DATA
    scifact_train = scifact_train.drop_duplicates(subset="id", keep="first")

    train_ids = scifact_train.id.tolist()
    train_claims = scifact_train.claim.tolist()
    train_evidence_id = scifact_train.evidence_doc_id.fillna(0).tolist()
    train_labels = scifact_train.evidence_label.fillna("NEI").tolist()
    train_evidence_sentences = scifact_train.evidence_sentences.tolist()
    train_citation_sentences = scifact_train.cited_doc_ids.tolist()




    train_data = {"ids": train_ids, "claims": train_claims, "evidence_id": train_evidence_id,
                  "evidence_sentences": train_evidence_sentences, "citation_sentences": train_citation_sentences, "labels": train_labels}

    # VALIDATION DATA
    scifact_val = scifact_val.drop_duplicates(subset="id", keep="first")

    val_ids = scifact_val.id.tolist()
    val_claims = scifact_val.claim.tolist()
    val_evidence_id = scifact_val.evidence_doc_id.fillna(0).tolist()
    val_labels = scifact_val.evidence_label.fillna("NEI").tolist()
    val_evidence_sentences = scifact_val.evidence_sentences.tolist()
    val_citation_sentences = scifact_val.cited_doc_ids.tolist()

    val_data = {"ids": val_ids, "claims": val_claims, "evidence_id": val_evidence_id,
                "evidence_sentences": val_evidence_sentences, "citation_sentences": val_citation_sentences, "labels": val_labels}

    # TEST DATA
    scifact_test = scifact_test.drop_duplicates(subset="id", keep="first")

    test_ids = scifact_test.id.tolist()
    test_claims = scifact_test.claim.tolist()
    test_data = {"ids": test_ids, "claims": test_claims}

    print(f"Train data: {len(train_data['claims'])} claims, Validation data: {len(val_data['claims'])} claims, Test data: {len(test_data['claims'])} claims")

    return train_data, val_data, test_data


