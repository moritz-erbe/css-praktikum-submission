from ollama import chat


def run_ollama_prompt(
    messages: list[dict[str, str]],
    model: str = "llama3.2",
) -> str:
    """
    Sendet einen fertigen Chat-Prompt an Ollama und gibt die Textantwort zurück.

    Args:
        messages: Chat-Messages im Ollama/OpenAI-Format.
        model: Name des lokal verfügbaren Ollama-Modells.

    Returns:
        Bereinigter Antworttext des Modells.
    """
    response = chat(
        model=model,
        messages=messages,
    )

    return response["message"]["content"].strip()
