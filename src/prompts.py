import numpy as np
import pandas as pd

SYSTEM_PROMPT = (
    "Please perform a classification task. "
    "Given the survey answers from a participant in a post-election survey in Germany, "
    "return the vote choice of the participant. "
    "Return exactly one label from "
    "['CDU', 'SPD', 'AFD', 'Grüne', 'Linke', 'FDP', 'andere Partei', 'Nichtwähler']. "
    "Do not return any explanation or additional text."
)


def format_survey_row(row: pd.Series) -> str:
    """
    Wandelt eine Survey-Zeile in den Textblock um, der in den Prompt kommt.

    Args:
        row: Eine einzelne Person aus X_train oder X_test als pandas Series.

    Returns:
        String mit einer Zeile pro Variable, z.B. "Bundesland: Bayern".
    """
    lines = []

    for column, value in row.items():
        lines.append(f"{column}: {value}")

    return "\n".join(lines)


def build_zero_shot_prompt(row: pd.Series) -> list[dict[str, str]]:
    """
    Baut einen Chat-Prompt ohne Beispiele.

    Args:
        row: Testperson, für die die Wahlentscheidung vorhergesagt werden soll.

    Returns:
        Liste von Chat-Messages im Ollama/OpenAI-Format. Enthält System-Prompt
        und eine User-Message mit den Survey-Antworten der Testperson.
    """
    return [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": format_survey_row(row),
        },
    ]

def build_few_shot_prompt(
    row: pd.Series,
    X_examples: pd.DataFrame,
    y_examples: pd.Series,
    n_shots: int,
    seed: int = 24,
) -> list[dict[str, str]]:
    """
    Baut einen Random-Few-Shot-Prompt.

    Args:
        row: Testperson, für die eine Vorhersage erzeugt werden soll.
        X_examples: Trainingspersonen, aus denen Beispiele gezogen werden.
        y_examples: Labels zu X_examples. Muss dieselbe Reihenfolge haben.
        n_shots: Anzahl zufällig auszuwählender Beispiele.
        seed: Zufallsseed für reproduzierbare Beispielauswahl.

    Returns:
        Liste von Chat-Messages: System-Prompt, dann n_shots Paare aus
        User-Example und Assistant-Label, am Ende die Testperson als User-Message.
    """
    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        }
    ]

    if n_shots > len(X_examples):
        raise ValueError("n_shots cannot be larger than the number of examples.")

    # Random sample aus den Beispielen ohne Zurücklegen.
    rng = np.random.default_rng(seed)
    shot_indices = rng.choice(
        len(X_examples),
        size=n_shots,
        replace=False,
    )

    for idx in shot_indices:
        example_row = X_examples.iloc[idx]
        example_label = y_examples.iloc[idx]

        messages.append(
            {
                "role": "user",
                "content": format_survey_row(example_row),
            }
        )

        messages.append(
            {
                "role": "assistant",
                "content": str(example_label),
            }
        )

    messages.append(
        {
            "role": "user",
            "content": format_survey_row(row),
        }
    )

    return messages


def build_indexed_few_shot_prompt(
    row: pd.Series,
    X_examples: pd.DataFrame,
    y_examples: pd.Series,
    selected_indices: list[int] | np.ndarray,
) -> list[dict[str, str]]:
    """
    Baut einen Few-Shot-Prompt aus explizit ausgewählten Trainingsindizes.

    Diese Funktion kennt keine Retrieval-Strategie. Sie formatiert nur die
    Beispiele, die vorher z.B. über Most-Similar, Least-Similar oder Diverse
    Retrieval ausgewählt wurden.

    Args:
        row: Testperson, für die eine Vorhersage erzeugt werden soll.
        X_examples: Trainingspersonen, aus denen die ausgewählten Beispiele stammen.
        y_examples: Labels zu X_examples. Muss dieselbe Reihenfolge haben.
        selected_indices: Positionsindizes in X_examples/y_examples, die als
            Few-Shot-Beispiele in den Prompt kommen.

    Returns:
        Liste von Chat-Messages im Ollama/OpenAI-Format.
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    for idx in selected_indices:
        idx = int(idx)
        messages.append({"role": "user", "content": format_survey_row(X_examples.iloc[idx])})
        messages.append({"role": "assistant", "content": str(y_examples.iloc[idx])})

    messages.append({"role": "user", "content": format_survey_row(row)})
    return messages
