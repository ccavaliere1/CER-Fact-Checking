MAX_CONTEXT_TOKENS = 256


def _escape_for_format(text: str) -> str:
    # Evita che eventuali '{' o '}' nel testo rompano .format(label) nella pipeline
    return str(text).replace("{", "{{").replace("}", "}}")


def generate_classification(row, classes=None, zeroshot_classifier=None):
    if classes is None:
        classes = ["True", "False", "NEI"]

    claim = row["Claim"]
    sentences = row["Sentence_concatenate"]
    justifications = row["Justification"]
    true_label = row["True Label"]
    predicted_label = row["Predicted Label"]

    justification1 = (
        f'"prediction: {predicted_label}" for: justification used for the "{justifications}" with sentencies {sentences}'
    )
    tokenizer = zeroshot_classifier.tokenizer
    context_tokens = tokenizer(
        justification1,
        add_special_tokens=False,
        truncation=True,
        max_length=MAX_CONTEXT_TOKENS,
    )["input_ids"]
    bounded_context = tokenizer.decode(context_tokens, skip_special_tokens=True)
    safe_justification = _escape_for_format(bounded_context)
    hypothesis_template = f"The claim is '{{}}' for: {safe_justification}"

    output = zeroshot_classifier(
        claim,
        classes,
        hypothesis_template=hypothesis_template,
        multi_label=False,
        truncation=True,
        max_length=512,
    )

    final_output = f"{output}. Predicted label was {predicted_label}. True label was {true_label}"

    return final_output