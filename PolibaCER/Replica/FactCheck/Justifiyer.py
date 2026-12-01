import re
import time
import threading
from collections import deque

import pandas as pd
from tqdm import tqdm
from PolibaCER.Replica.FactCheck.Reasoning import get_completion

_GEMINI_REQUEST_LIMIT = 13
_GEMINI_REQUEST_WINDOW_SECONDS = 60
_gemini_request_times = deque()
_gemini_rate_limit_lock = threading.Lock()


def _get_completion_with_rate_limit(prompt_template, model, max_tokens):
    if model != "gemini-3.5-flash-lite":
        return get_completion(prompt_template, model=model, max_tokens=max_tokens)

    with _gemini_rate_limit_lock:
        while True:
            now = time.monotonic()
            while (
                _gemini_request_times
                and now - _gemini_request_times[0] >= _GEMINI_REQUEST_WINDOW_SECONDS
            ):
                _gemini_request_times.popleft()

            if len(_gemini_request_times) < _GEMINI_REQUEST_LIMIT:
                _gemini_request_times.append(now)
                break

            time.sleep(
                _gemini_request_times[0]
                + _GEMINI_REQUEST_WINDOW_SECONDS
                - now
            )

        return get_completion(prompt_template, model=model, max_tokens=max_tokens)


# -------------------------------------------- LLM RETRIVER_MODEL SETUP ------------------------------------------- #
def add_to_dataframe(df, query, Risposta):
    # Trova la label nella risposta usando una regex
    label_match = re.search(r"Label: (\w+)", Risposta)
    if label_match:
        label = label_match.group(1)  # Estrai la label

        justification = re.sub(r'^Justification:\s*', '', Risposta[label_match.end():].strip())

        claim = query.strip()  # Il claim è semplicemente la query data
        new_row = pd.DataFrame([[claim, label, justification]], columns=["Claim", "Predicted label", "Justification"])
        df = pd.concat([df, new_row], ignore_index=True)
        return df

# -------------------------------------------- JUSTIFICATION ------------------------------------------- #

def justify_dataframe(dataframe, start_index=1, num_rows=2, llm_model="bartowski/Qwen2.5-7B-Instruct-GGUF:Q6_K"):

    for index in tqdm(range(start_index, start_index + num_rows), desc="Justifying claims", unit="claim"):
        query = dataframe.loc[index, 'Frase']
        results = dataframe.loc[index, 'Sentences Concatenate']

        # Costruisci il prompt template con query e results prelevati
        prompt_template = f'''[INST]  <<SYS>>

        You are a helpful, respectful and honest Doctor. Always answer as helpfully as possible using the context text provided. Try to give an explanation based on {results} to the question {query}. elaborate the context to generate a new information.

        Use only the knowledge in results to answer.

        Answer describing in a scientific way. Be formal during the answer. Use the third person.

        Answer without mentioning the context. Use it but don't refer to it in the text

        to answer, use max 200 word

        with the answer, gives a line like: "Label:". Always put Label as first. After Label, give the justification
        Label can be True, False, NEI, where True: claim is true. False: claim is false. NEI: not enough information.
        <<SYS>>

        """CONTEXT:/n/n {results}/n

        Question: {query} [/INST]

        '''





        responses = _get_completion_with_rate_limit(
            prompt_template, model=llm_model, max_tokens=400
        )
        Risposta = ''.join([str(r) for r in responses])

        try:
            dfj
        except NameError:
            dfj = pd.DataFrame(columns=["Claim", "Predicted label", "Justification"])
        # Esempio di utilizzo
        dfj = add_to_dataframe(dfj, query, Risposta)

    return dfj