import os
import time
import types
import warnings

from google import genai
from google.genai import errors, types
from openai import OpenAI


def get_completion(prompt_template, model, max_tokens=50):
    answer = ""

    if model == "bartowski/Qwen2.5-7B-Instruct-GGUF:Q6_K":
        client = OpenAI(
            base_url="http://127.0.0.1:9931/v1",
            api_key="local"
        )

        completion = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt_template}],
            temperature=0.1,
            top_p=0.7,
            max_tokens=max_tokens,
            stream=True
        )

        for chunk in completion:
            if chunk.choices[0].delta.content:
                answer += chunk.choices[0].delta.content

    elif model == "ERROR-TEST":
        print("Risposta predefinita trasmessa")

        return (
            "Label: NaN\n"
            "Justification: Impossibile ottenere una risposta dal modello."
        )

    elif model == "google/diffusiongemma-26b-a4b-it":
        client = OpenAI(
            base_url="https://integrate.api.nvidia.com/v1",
            api_key=os.environ.get("NVIDIA_API_KEY")
        )

        completion = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt_template}],
            temperature=0.1,
            top_p=0.7,
            max_tokens=max_tokens,
            stream=True
        )

        for chunk in completion:
            if chunk.choices[0].delta.content:
                answer += chunk.choices[0].delta.content
    else:

        client = genai.Client(
            api_key=os.environ.get("GEMINI_API_KEY"),
        )

        contents = [
            types.Content(
                role="user",
                parts=[
                    types.Part.from_text(text=prompt_template),
                ],
            ),
        ]

        generate_content_config = types.GenerateContentConfig(
            system_instruction=(
                "Be strict about using only the information provided in the Context from the scientific papers."),
            thinking_config=types.ThinkingConfig(
                thinking_level="HIGH",
            )
        )

        def standard_response():
            print("Risposta predefinita trasmessa")

            return (
                "Label: NaN\n"
                "Justification: Impossibile ottenere una risposta dal modello."
            )

        answer = ""
        max_attempts = 10
        base_backoff = 15
        max_backoff = 60
        start_time = time.perf_counter()
        for attempt in range(max_attempts):
            try:
                for chunk in client.models.generate_content_stream(model=model, contents=contents,
                                                                   config=generate_content_config):

                    elapsed = time.perf_counter() - start_time
                    print(f"\rTempo trascorso: {elapsed:.1f} secondi", end="", flush=True)

                    if text := chunk.text:
                        answer += text

                break  # Exit the loop if successful


            except errors.ServerError as error:

                if error.code != 500:
                    warnings.warn(
                        f"Errore Google non recuperabile: {error}",
                        RuntimeWarning,
                    )
                    return standard_response()

                if attempt == max_attempts - 1:
                    answer = standard_response()

                    warnings.warn(
                        "Tentativi esauriti.",
                        RuntimeWarning,
                    )
                    break

                backoff_time = min(base_backoff * (2 ** attempt), max_backoff)

                warnings.warn(
                    f"Errore Google 500. Nuovo tentativo "
                    f"({attempt + 2}/{max_attempts})...",
                    RuntimeWarning,
                )
                time.sleep(backoff_time)

            except Exception as error:
                warnings.warn(
                    f"Errore durante la richiesta a Google: {error}. "
                    "Restituita una risposta standard.",
                    RuntimeWarning,
                )
                return standard_response()

        time.perf_counter()

    return answer