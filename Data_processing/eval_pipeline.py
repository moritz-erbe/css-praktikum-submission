from datetime import datetime
import json
from pathlib import Path
import sys

import numpy as np
import ollama
import pandas as pd
from sklearn import metrics
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.prompts import build_few_shot_prompt, build_indexed_few_shot_prompt, build_zero_shot_prompt


MODEL_NAME = "llama3.1:8B"
RESULTS_DIR = PROJECT_ROOT / "results"

LABELS = [
    "CDU",
    "SPD",
    "AFD",
    "Grüne",
    "Linke",
    "FDP",
    "andere Partei",
    "Nichtwähler",
]

FEW_SHOT_STRATEGIES = [
    "random",
    "most_similar",
    "stratified_most_similar",
    "diverse",
    "least_similar",
]

DEFAULT_SHOTS = [0, 5, 10, 20, 40]

ORDINAL_MAPPINGS = {
    "Politisches Interesse:": {
        "überhaupt nicht": 1,
        "weniger stark": 2,
        "mittelmässig": 3,
        "stark": 4,
        "sehr stark": 5,
    },
    "Demokratiezufriedenheit:": {
        "sehr unzufrieden": 1,
        "unzufrieden": 2,
        "teils/teils": 3,
        "zufrieden": 4,
        "sehr zufrieden": 5,
    },
    "Wahlbeteiligungsabsicht:": {
        "bestimmt nicht zur Wahl gehen": 1,
        "wahrscheinlich nicht zur Wahl gehen": 2,
        "vielleicht zur Wahl gehen": 3,
        "wahrscheinlich zur Wahl gehen": 4,
        "bestimmt zur Wahl gehen": 5,
    },
    "Links-Rechts-Einstufung:": {
        "sehr extrem links": 1,
        "extrem links": 2,
        "sehr links": 3,
        "links": 4,
        "eher links": 5,
        "mittig": 6,
        "eher rechts": 7,
        "rechts": 8,
        "sehr rechts": 9,
        "extrem rechts": 10,
        "sehr extrem rechts": 11,
    },
    "Parteiidentifikation Stärke:": {
        "trifft nicht zu": 0,
        "sehr schwach": 1,
        "ziemlich schwach": 2,
        "mässig": 3,
        "ziemlich stark": 4,
        "sehr stark": 5,
    },
    "Zuwanderung:": {
        "sehr positiv": 1,
        "positiv": 2,
        "eher positiv": 3,
        "leicht positiv": 4,
        "minimal positiv": 5,
        "neutral": 6,
        "minimal negativ": 7,
        "leicht negativ": 8,
        "eher negativ": 9,
        "negativ": 10,
        "sehr negativ": 11,
    },
    "Einkommensunterschiede:": {
        "stimme überhaupt nicht zu": 1,
        "stimme eher nicht zu": 2,
        "teils/teils": 3,
        "stimme eher zu": 4,
        "stimme voll und ganz zu": 5,
    },
    "Religiosität:": {
        "überhaupt nicht religiös": 1,
        "nicht sehr religiös": 2,
        "etwas religiös": 3,
        "ziemlich religiös": 4,
        "sehr religiös": 5,
    },
    "Haushaltseinkommen:": {
        "unter 500 Euro": 1,
        "500 bis unter 750 Euro": 2,
        "750 bis unter 1.000 Euro": 3,
        "1.000 bis unter 1.250 Euro": 4,
        "1.250 bis unter 1.500 Euro": 5,
        "1.500 bis unter 2.000 Euro": 6,
        "2.000 bis unter 2.500 Euro": 7,
        "2.500 bis unter 3.000 Euro": 8,
        "3.000 bis unter 4.000 Euro": 9,
        "4.000 bis unter 5.000 Euro": 10,
        "5.000 bis unter 7.500 Euro": 11,
        "7.500 bis unter 10.000 Euro": 12,
        "10.000 Euro und mehr": 13,
    },
    "Bildung:": {
        "Schule beendet ohne Abschluss": 1,
        "Hauptschulabschluss": 2,
        "Realschulabschluss": 3,
        "Fachhochschulreife": 4,
        "Abitur": 5,
    },
}

CATEGORICAL_COLS = [
    "Bundesland:",
    "Parteiidentifikation:",
    "Geschlecht:",
    "Erwerbstätigkeit:",
    "Ost-West:",
]

MISSING_VALUES = {
    "keine Angabe",
    "Interview abgebrochen",
    "weiss nicht",
    "weiß nicht",
    "Mehrfachnennungen",
    "Fehler in Daten",
    "-99 keine Angabe",
    "1935 oder früher",
    "bin noch Schüler/in",
    "anderen Schulabschluss, und zwar",
}


def load_fixed_split(
    train_path: str | Path = PROJECT_ROOT / "Data_processing" / "train.csv",
    test_path: str | Path = PROJECT_ROOT / "Data_processing" / "test.csv",
    target_column: str = "Wahlentscheidung:",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Lädt den festen Train/Test-Split aus CSV-Dateien.

    Args:
        train_path: Pfad zur Trainingsdatei mit Features und Zielspalte.
        test_path: Pfad zur Testdatei mit Features und Zielspalte.
        target_column: Name der Zielspalte mit der Wahlentscheidung.

    Returns:
        Tupel `(X_train, X_test, y_train, y_test)`. `X_*` enthalten nur
        Feature-Spalten, `y_*` enthält jeweils die Zielvariable.
    """
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    train_df = train_df.drop(columns=[c for c in train_df.columns if c.startswith("Unnamed:")])
    test_df = test_df.drop(columns=[c for c in test_df.columns if c.startswith("Unnamed:")])

    X_train = train_df.drop(columns=[target_column])
    y_train = train_df[target_column]
    X_test = test_df.drop(columns=[target_column])
    y_test = test_df[target_column]

    return X_train, X_test, y_train, y_test


def select_test_subset(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    max_test_rows: int | None = None,
    selection: str = "head",
    seed: int = 42,
    proxy_column: str = "Parteiidentifikation:",
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Wählt eine Teilmenge der Testpersonen für schnelle Debug-Läufe.

    Args:
        X_test: Testfeatures ohne Zielspalte.
        y_test: Testlabels passend zu `X_test`.
        max_test_rows: Maximale Anzahl Testpersonen. Bei `None` bleibt der
            komplette Testsatz erhalten.
        selection: Auswahlmodus:
            `head` nimmt die ersten Zeilen,
            `random` zieht zufällig ohne Zurücklegen,
            `party_id_mismatch` bevorzugt Fälle, bei denen die
            Parteiidentifikation nicht der Wahlentscheidung entspricht.
        seed: Zufallsseed für `random` und `party_id_mismatch`.
        proxy_column: Feature-Spalte, die bei `party_id_mismatch` als
            offensichtlicher Proxy geprüft wird.

    Returns:
        Tupel `(X_test_subset, y_test_subset)` in identischer Zeilenreihenfolge.
    """
    if max_test_rows is None:
        return X_test, y_test
    if max_test_rows < 0:
        raise ValueError("max_test_rows must be non-negative or None.")
    if max_test_rows > len(X_test):
        raise ValueError("max_test_rows cannot be larger than the test set.")

    if selection == "head":
        selected_index = X_test.index[:max_test_rows]
    elif selection == "random":
        selected_index = X_test.sample(n=max_test_rows, random_state=seed).index
    elif selection == "party_id_mismatch":
        if proxy_column not in X_test.columns:
            raise ValueError(f"Column not found for party_id_mismatch: {proxy_column}")

        mismatch_mask = X_test[proxy_column].astype(str) != y_test.astype(str)
        mismatch_index = X_test.index[mismatch_mask]

        rng = np.random.default_rng(seed)
        n_mismatch = min(max_test_rows, len(mismatch_index))
        selected = (
            rng.choice(mismatch_index.to_numpy(), size=n_mismatch, replace=False).tolist()
            if n_mismatch > 0
            else []
        )

        remaining_slots = max_test_rows - len(selected)
        if remaining_slots > 0:
            remaining_index = X_test.index.difference(pd.Index(selected), sort=False)
            selected.extend(
                rng.choice(
                    remaining_index.to_numpy(),
                    size=remaining_slots,
                    replace=False,
                ).tolist()
            )
        selected_index = pd.Index(selected)
    else:
        raise ValueError(
            "selection must be one of: 'head', 'random', 'party_id_mismatch'."
        )

    return X_test.loc[selected_index], y_test.loc[selected_index]


def normalize_prediction(raw_output: str, labels: list[str] | None = None) -> str:
    """
    Normalisiert eine rohe Modellantwort auf ein gültiges Klassenlabel.

    Args:
        raw_output: Text, den Ollama zurückgegeben hat.
        labels: Erlaubte Klassenlabels. Falls `None`, wird `LABELS` verwendet.

    Returns:
        Das erkannte kanonische Label, z.B. `"AFD"` statt `"AfD"`. Wenn kein
        Label erkannt wird, wird die bereinigte Rohantwort zurückgegeben.
    """
    labels = labels or LABELS
    cleaned = raw_output.strip().strip(" .,:;\"'")
    label_by_casefold = {label.casefold(): label for label in labels}
    alias_by_casefold = {
        "afd": "AFD",
        "af d": "AFD",
        "die linke": "Linke",
        "gruene": "Grüne",
        "grüne": "Grüne",
        "nichtwaehler": "Nichtwähler",
        "nichtwähler": "Nichtwähler",
    }

    key = cleaned.casefold()
    if key in label_by_casefold:
        return label_by_casefold[key]
    if key in alias_by_casefold:
        return alias_by_casefold[key]

    for candidate in labels:
        if candidate.casefold() in key:
            return candidate
    for alias, canonical in alias_by_casefold.items():
        if alias in key:
            return canonical

    return cleaned


def _select_stratified_most_similar(
    similarities: np.ndarray,
    y_examples: pd.Series,
    n_shots: int,
) -> list[int]:
    """
    Wählt ähnliche Beispiele mit annähernd gleicher Klassenverteilung.

    Jede Klasse erhält zunächst `n_shots // n_classes` Plätze. Die übrigen
    Plätze gehen an die Klassen, deren nächstbestes Beispiel am ähnlichsten zur
    Testperson ist. Innerhalb jeder Klasse werden immer die ähnlichsten
    Trainingspersonen gewählt.

    Args:
        similarities: Ähnlichkeit der aktuellen Testperson zu allen Trainingspersonen.
        y_examples: Trainingslabels in derselben Reihenfolge wie `similarities`.
        n_shots: Gewünschte Anzahl an Beispielen.

    Returns:
        Positionsindizes der ausgewählten Trainingspersonen.
    """
    if n_shots <= 0:
        return []

    class_rankings: dict[str, list[int]] = {}
    for label in y_examples.drop_duplicates().tolist():
        class_indices = np.where(y_examples.to_numpy() == label)[0]
        if len(class_indices) == 0:
            continue
        ranked_indices = class_indices[np.argsort(similarities[class_indices])[::-1]]
        class_rankings[str(label)] = [int(idx) for idx in ranked_indices]

    if not class_rankings:
        return []

    n_classes = len(class_rankings)
    base_per_class = n_shots // n_classes
    remainder = n_shots % n_classes

    selected: list[int] = []
    quota_by_class = {
        label: min(base_per_class, len(indices))
        for label, indices in class_rankings.items()
    }

    for label, quota in quota_by_class.items():
        selected.extend(class_rankings[label][:quota])

    remaining_slots = n_shots - len(selected)
    next_candidates: list[tuple[str, int, float]] = []
    for label, indices in class_rankings.items():
        next_position = quota_by_class[label]
        if next_position < len(indices):
            idx = indices[next_position]
            next_candidates.append((label, idx, float(similarities[idx])))

    next_candidates.sort(key=lambda item: item[2], reverse=True)
    for label, idx, _ in next_candidates[: min(remainder, remaining_slots)]:
        selected.append(idx)
        quota_by_class[label] += 1

    remaining_slots = n_shots - len(selected)
    if remaining_slots > 0:
        selected_set = set(selected)
        fallback = [
            int(idx)
            for idx in np.argsort(similarities)[::-1]
            if int(idx) not in selected_set
        ]
        selected.extend(fallback[:remaining_slots])

    return selected[:n_shots]


def _select_diverse_cluster_medoids(
    train_vectors: np.ndarray,
    n_shots: int,
    seed: int,
) -> list[int]:
    """
    Wählt repräsentative Trainingspersonen aus Clustern.

    Die Trainingspersonen werden in `n_shots` Cluster eingeteilt. Für jedes
    Cluster wird die reale Trainingsperson gewählt, die dem komponentenweisen
    Median des Clusters am nächsten liegt. So landet eine tatsächliche Person
    im Prompt, nicht ein künstlicher Durchschnittsvektor.

    Args:
        train_vectors: Numerisch kodierte Trainingspersonen.
        n_shots: Gewünschte Anzahl an Beispielen.
        seed: Zufallsseed für die initialen Clusterzentren.

    Returns:
        Positionsindizes der ausgewählten Cluster-Repräsentanten.
    """
    if n_shots <= 0:
        return []

    if n_shots > len(train_vectors):
        raise ValueError("n_shots cannot be larger than the number of training examples.")

    rng = np.random.default_rng(seed)
    center_indices = rng.choice(len(train_vectors), size=n_shots, replace=False)
    centers = train_vectors[center_indices].astype(float, copy=True)

    labels = np.zeros(len(train_vectors), dtype=int)
    for _ in range(100):
        squared_distances = np.sum(
            (train_vectors[:, None, :] - centers[None, :, :]) ** 2,
            axis=2,
        )
        labels = np.argmin(squared_distances, axis=1)

        new_centers = centers.copy()
        min_distances = np.min(squared_distances, axis=1)
        for cluster_idx in range(n_shots):
            member_mask = labels == cluster_idx
            if np.any(member_mask):
                new_centers[cluster_idx] = np.median(train_vectors[member_mask], axis=0)
            else:
                new_centers[cluster_idx] = train_vectors[int(np.argmax(min_distances))]

        if np.allclose(centers, new_centers):
            centers = new_centers
            break
        centers = new_centers

    final_squared_distances = np.sum(
        (train_vectors[:, None, :] - centers[None, :, :]) ** 2,
        axis=2,
    )
    labels = np.argmin(final_squared_distances, axis=1)

    selected: list[int] = []
    selected_set: set[int] = set()
    for cluster_idx, center in enumerate(centers):
        cluster_member_indices = np.where(labels == cluster_idx)[0]
        candidate_indices = (
            cluster_member_indices
            if len(cluster_member_indices) > 0
            else np.arange(len(train_vectors))
        )
        distances = np.linalg.norm(train_vectors[candidate_indices] - center, axis=1)
        for local_idx in np.argsort(distances):
            idx = int(candidate_indices[local_idx])
            if idx not in selected_set:
                selected.append(idx)
                selected_set.add(idx)
                break

    if len(selected) < n_shots:
        squared_distances = np.sum(
            (train_vectors[:, None, :] - centers[None, :, :]) ** 2,
            axis=2,
        )
        all_center_distances = np.min(squared_distances, axis=1)
        for idx in np.argsort(all_center_distances):
            idx = int(idx)
            if idx not in selected_set:
                selected.append(idx)
                selected_set.add(idx)
                if len(selected) == n_shots:
                    break

    return selected[:n_shots]


def encode_numeric_split(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Kodiert Train- und Testfeatures numerisch für Retrieval.

    Die Kodierungsregeln werden nur aus `X_train` abgeleitet: Mittelwerte für
    fehlende Werte, Min/Max für Skalierung und Dummy-Spalten für Kategorien.
    Dieselben Regeln werden anschließend auf `X_test` angewendet.

    Args:
        X_train: Trainingsfeatures ohne Zielspalte.
        X_test: Testfeatures ohne Zielspalte.

    Returns:
        Tupel `(train_vectors, test_vectors)`. Beide Matrizen haben dieselbe
        Spaltenstruktur; Zeilen entsprechen Personen.
    """
    ordinal_num_cols = [
        col for col in [*ORDINAL_MAPPINGS.keys(), "Geburtsjahr:"] if col in X_train.columns
    ]

    train_numeric_cols = []
    test_numeric_cols = []
    for col in ordinal_num_cols:
        if col in ORDINAL_MAPPINGS:
            mapping = ORDINAL_MAPPINGS[col]
            train_col = X_train[col].apply(
                lambda value: mapping.get(str(value), np.nan)
                if str(value) not in MISSING_VALUES
                else np.nan
            )
            test_col = X_test[col].apply(
                lambda value: mapping.get(str(value), np.nan)
                if str(value) not in MISSING_VALUES
                else np.nan
            )
        else:
            train_col = pd.to_numeric(
                X_train[col].where(~X_train[col].astype(str).isin(MISSING_VALUES)),
                errors="coerce",
            )
            test_col = pd.to_numeric(
                X_test[col].where(~X_test[col].astype(str).isin(MISSING_VALUES)),
                errors="coerce",
            )

        train_numeric_cols.append(train_col.to_numpy(dtype=float))
        test_numeric_cols.append(test_col.to_numpy(dtype=float))

    if train_numeric_cols:
        train_numeric = np.column_stack(train_numeric_cols)
        test_numeric = np.column_stack(test_numeric_cols)

        col_means = np.nanmean(train_numeric, axis=0)
        col_means = np.where(np.isnan(col_means), 0.0, col_means)

        train_nan = np.isnan(train_numeric)
        test_nan = np.isnan(test_numeric)
        train_numeric[train_nan] = np.take(col_means, np.where(train_nan)[1])
        test_numeric[test_nan] = np.take(col_means, np.where(test_nan)[1])

        train_min = np.min(train_numeric, axis=0)
        train_max = np.max(train_numeric, axis=0)
        scale = np.where(train_max == train_min, 1.0, train_max - train_min)
        train_numeric = (train_numeric - train_min) / scale
        test_numeric = (test_numeric - train_min) / scale
    else:
        train_numeric = np.empty((len(X_train), 0))
        test_numeric = np.empty((len(X_test), 0))

    train_cat_parts = []
    test_cat_parts = []
    for col in [col for col in CATEGORICAL_COLS if col in X_train.columns]:
        train_values = X_train[col].apply(
            lambda value: "MISSING" if str(value) in MISSING_VALUES else str(value)
        )
        test_values = X_test[col].apply(
            lambda value: "MISSING" if str(value) in MISSING_VALUES else str(value)
        )

        train_dummies = pd.get_dummies(train_values, prefix=col)
        test_dummies = pd.get_dummies(test_values, prefix=col).reindex(
            columns=train_dummies.columns,
            fill_value=0,
        )
        train_cat_parts.append(train_dummies.to_numpy(dtype=float))
        test_cat_parts.append(test_dummies.to_numpy(dtype=float))

    if train_cat_parts:
        train_cat = np.hstack(train_cat_parts)
        test_cat = np.hstack(test_cat_parts)
    else:
        train_cat = np.empty((len(X_train), 0))
        test_cat = np.empty((len(X_test), 0))

    return np.hstack([train_numeric, train_cat]), np.hstack([test_numeric, test_cat])


def prepare_retrieval_cache(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> dict[str, np.ndarray]:
    """
    Berechnet alle numerischen Matrizen, die Retrieval-Strategien brauchen.

    Args:
        X_train: Trainingsfeatures ohne Zielspalte.
        X_test: Testfeatures ohne Zielspalte.

    Returns:
        Dictionary mit:
        `train_vectors`: kodierte Trainingspersonen.
        `test_vectors`: kodierte Testpersonen.
        `test_train_similarity`: Matrix Testperson x Trainingsperson.
    """
    train_vectors, test_vectors = encode_numeric_split(X_train, X_test)
    return {
        "train_vectors": train_vectors,
        "test_vectors": test_vectors,
        "test_train_similarity": cosine_similarity(test_vectors, train_vectors),
    }


def build_prompt_for_strategy(
    row: pd.Series,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_shots: int,
    seed: int,
    strategy: str,
    similarities: np.ndarray | None = None,
    train_vectors: np.ndarray | None = None,
    diverse_indices: list[int] | None = None,
) -> list[dict[str, str]]:
    """
    Baut den finalen Chat-Prompt für eine Retrieval-Strategie.

    Die Funktion entscheidet, welche Trainingsindizes verwendet werden. Das
    eigentliche Formatieren der Messages passiert in `src.prompts`.

    Args:
        row: Testperson, für die vorhergesagt werden soll.
        X_train: Trainingsfeatures, aus denen Few-Shot-Beispiele stammen.
        y_train: Trainingslabels passend zu `X_train`.
        n_shots: Anzahl Beispiele im Prompt. Bei 0 entsteht ein Zero-Shot-Prompt.
        seed: Seed für die Random-Strategie.
        strategy: Eine Strategie aus `zero_shot`, `random`, `most_similar`,
            `stratified_most_similar`, `diverse`, `least_similar`.
        similarities: Optional vorberechnete Ähnlichkeiten dieser Testperson zu
            allen Trainingspersonen.
        train_vectors: Optional vorberechnete numerische Trainingsmatrix,
            benötigt für `diverse`.
        diverse_indices: Optional bereits berechnete Cluster-Medoid-Indizes für
            `diverse`. Weil diese Strategie nicht von der Testperson abhängt,
            können dieselben Indizes für alle Testpersonen wiederverwendet werden.

    Returns:
        Liste von Chat-Messages im Ollama/OpenAI-Format.
    """
    if n_shots == 0 or strategy == "zero_shot":
        return build_zero_shot_prompt(row)

    if n_shots > len(X_train):
        raise ValueError("n_shots cannot be larger than the number of training examples.")

    if strategy == "random":
        return build_few_shot_prompt(
            row=row,
            X_examples=X_train,
            y_examples=y_train,
            n_shots=n_shots,
            seed=seed,
        )

    if similarities is None and strategy != "diverse":
        train_vectors, test_vectors = encode_numeric_split(X_train, pd.DataFrame([row]))
        similarities = cosine_similarity(test_vectors, train_vectors)[0]

    if strategy == "most_similar":
        selected_indices = np.argsort(similarities)[::-1][:n_shots]
    elif strategy == "stratified_most_similar":
        selected_indices = _select_stratified_most_similar(similarities, y_train, n_shots)
    elif strategy == "least_similar":
        selected_indices = np.argsort(similarities)[:n_shots]
    elif strategy == "diverse":
        if diverse_indices is not None:
            selected_indices = diverse_indices
        else:
            if train_vectors is None:
                train_vectors, _ = encode_numeric_split(X_train, pd.DataFrame([row]))
            selected_indices = _select_diverse_cluster_medoids(train_vectors, n_shots, seed)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    return build_indexed_few_shot_prompt(row, X_train, y_train, selected_indices)


def distribution_scores(
    y_true: list[str] | pd.Series,
    y_pred: list[str] | pd.Series,
    labels: list[str] | None = None,
) -> dict[str, float]:
    """
    Vergleicht wahre und vorhergesagte Klassenverteilungen.

    Args:
        y_true: Wahre Labels.
        y_pred: Vorhergesagte Labels.
        labels: Reihenfolge/Grundmenge der Klassen.

    Returns:
        Dictionary mit `distribution_tvd` und `distribution_mse`.
    """
    labels = labels or LABELS
    true_dist = pd.Series(y_true).value_counts(normalize=True).reindex(labels, fill_value=0)
    pred_dist = pd.Series(y_pred).value_counts(normalize=True).reindex(labels, fill_value=0)
    diff = pred_dist - true_dist

    return {
        "distribution_tvd": float(0.5 * diff.abs().sum()),
        "distribution_mse": float(np.mean(np.square(diff.to_numpy()))),
    }


def classification_scores(
    y_true: list[str] | pd.Series,
    y_pred: list[str] | pd.Series,
    labels: list[str] | None = None,
) -> dict[str, float]:
    """
    Berechnet die zentralen Evaluationsmetriken.

    Args:
        y_true: Wahre Labels.
        y_pred: Vorhergesagte Labels.
        labels: Klassen, die bei Macro-F1 und Verteilungsmetriken berücksichtigt werden.

    Returns:
        Dictionary mit `accuracy`, `macro_f1`, `distribution_tvd`,
        `distribution_mse`.
    """
    labels = labels or LABELS
    scores = {
        "accuracy": metrics.accuracy_score(y_true, y_pred),
        "macro_f1": metrics.f1_score(
            y_true, y_pred, labels=labels, average="macro", zero_division=0
        ),
    }
    scores.update(distribution_scores(y_true, y_pred, labels=labels))
    return scores


def single_run(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    split_idx: int,
    n_shots: int,
    seed: int,
    strategy: str,
    return_predictions: bool = False,
    retrieval_cache: dict[str, np.ndarray] | None = None,
) -> dict[str, float | int | str] | tuple[dict[str, float | int | str], pd.DataFrame]:
    """
    Führt einen einzelnen Modelllauf für eine Strategie und Shot-Zahl aus.

    Args:
        X_train: Trainingsfeatures.
        y_train: Trainingslabels.
        X_test: Testfeatures.
        y_test: Testlabels.
        split_idx: ID des Splits für Logging/Ergebnisdateien.
        n_shots: Anzahl Few-Shot-Beispiele.
        seed: Seed für Zufallsauswahl und Ollama-Optionen.
        strategy: Prompting-/Retrieval-Strategie.
        return_predictions: Wenn `True`, wird zusätzlich die Prediction-Tabelle
            zurückgegeben.
        retrieval_cache: Optional vorberechneter Cache aus `prepare_retrieval_cache`.

    Returns:
        Standardmäßig ein Metrik-Dictionary. Wenn `return_predictions=True`, ein
        Tupel `(scores, predictions_df)`.
    """
    print(
        f"Running {MODEL_NAME} | "
        f"strategy={strategy} | "
        f"split={split_idx} | "
        f"n_shots={n_shots} | "
        f"seed={seed}"
    )

    y_pred = []
    prediction_rows = []
    if retrieval_cache is None:
        retrieval_cache = prepare_retrieval_cache(X_train, X_test)
    similarity_matrix = retrieval_cache["test_train_similarity"]
    train_vectors = retrieval_cache["train_vectors"]
    diverse_indices = None
    if strategy == "diverse":
        diverse_indices = _select_diverse_cluster_medoids(train_vectors, n_shots, seed)

    for test_position, (test_index, row) in enumerate(X_test.iterrows()):
        messages = build_prompt_for_strategy(
            row=row,
            X_train=X_train,
            y_train=y_train,
            n_shots=n_shots,
            seed=seed + test_position,
            strategy=strategy,
            similarities=similarity_matrix[test_position],
            train_vectors=train_vectors,
            diverse_indices=diverse_indices,
        )

        response = ollama.chat(
            model=MODEL_NAME,
            messages=messages,
            options={
                "temperature": 0,
                "seed": seed,
            },
        )

        raw_output = response["message"]["content"]
        prediction = normalize_prediction(raw_output)

        y_pred.append(prediction)
        prediction_rows.append(
            {
                "split_idx": split_idx,
                "strategy": strategy,
                "n_shots": n_shots,
                "seed": seed,
                "test_position": test_position,
                "test_index": test_index,
                "true_label": y_test.iloc[test_position],
                "prediction": prediction,
                "raw_output": raw_output,
            }
        )

    scores = classification_scores(y_test, y_pred)
    scores.update(
        {
            "model": MODEL_NAME,
            "split_idx": split_idx,
            "strategy": strategy,
            "n_shots": n_shots,
            "seed": seed,
            "n_test": len(y_test),
        }
    )

    print(scores)

    predictions = pd.DataFrame(prediction_rows)
    if return_predictions:
        return scores, predictions
    return scores


def write_result_tables(
    output_dir: Path,
    summary_rows: list[dict[str, float | int | str]],
    prediction_frames: list[pd.DataFrame],
    distribution_rows: list[dict[str, float | int | str]],
) -> dict[str, Path]:
    """
    Schreibt aktuelle Zwischenergebnisse auf die Platte.

    Args:
        output_dir: Ergebnisordner des aktuellen Experiment-Grids.
        summary_rows: Bisherige Run-Metriken.
        prediction_frames: Bisherige Vorhersage-DataFrames.
        distribution_rows: Bisherige Verteilungszeilen.

    Returns:
        Dictionary mit Pfaden zu den drei geschriebenen CSV-Dateien.
    """
    summary_path = output_dir / "summary.csv"
    predictions_path = output_dir / "predictions.csv"
    distributions_path = output_dir / "distributions.csv"

    pd.DataFrame(summary_rows).to_csv(summary_path, index=False, encoding="utf-8-sig")
    if prediction_frames:
        pd.concat(prediction_frames, ignore_index=True).to_csv(
            predictions_path,
            index=False,
            encoding="utf-8-sig",
        )
    else:
        pd.DataFrame().to_csv(predictions_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(distribution_rows).to_csv(
        distributions_path,
        index=False,
        encoding="utf-8-sig",
    )

    return {
        "summary": summary_path,
        "predictions": predictions_path,
        "distributions": distributions_path,
    }


def run_experiment_grid(
    model_name: str = MODEL_NAME,
    strategies: list[str] | None = None,
    shot_counts: list[int] | None = None,
    seeds: list[int] | None = None,
    output_dir: str | Path = RESULTS_DIR,
    max_test_rows: int | None = None,
    test_row_selection: str = "head",
    test_sample_seed: int = 42,
    drop_feature_columns: list[str] | None = None,
    split_idx: int = 0,
) -> dict[str, Path]:
    """
    Führt das vollständige Strategien-x-Shots-Experiment aus und speichert Ergebnisse.

    Args:
        model_name: Ollama-Modellname.
        strategies: Zu testende Strategien. Falls `None`, werden alle geplanten
            Strategien genutzt.
        shot_counts: Zu testende Shot-Zahlen. Für `zero_shot` wird nur 0 verwendet.
        seeds: Seeds für wiederholte Läufe.
        output_dir: Basisordner für Ergebnisunterordner.
        max_test_rows: Optionales Limit für schnelle Testläufe.
        test_row_selection: Auswahlmodus für `max_test_rows`: `head`,
            `random` oder `party_id_mismatch`.
        test_sample_seed: Seed für zufällige Test-Subset-Auswahl.
        drop_feature_columns: Feature-Spalten, die vor Prompting und Retrieval
            aus Train/Test entfernt werden, z.B. `["Parteiidentifikation:"]`.
        split_idx: Split-ID für Ergebnisdateien.

    Returns:
        Dictionary mit Pfaden zu `output_dir`, `summary`, `predictions`,
        `distributions` und `config`.
    """
    global MODEL_NAME
    MODEL_NAME = model_name

    strategies = strategies or ["zero_shot", *FEW_SHOT_STRATEGIES]
    shot_counts = shot_counts or DEFAULT_SHOTS
    seeds = seeds or [42]

    X_train, X_test, y_train, y_test = load_fixed_split()
    X_test, y_test = select_test_subset(
        X_test=X_test,
        y_test=y_test,
        max_test_rows=max_test_rows,
        selection=test_row_selection,
        seed=test_sample_seed,
    )

    if drop_feature_columns:
        missing_columns = [
            col
            for col in drop_feature_columns
            if col not in X_train.columns or col not in X_test.columns
        ]
        if missing_columns:
            raise ValueError(f"Cannot drop missing feature columns: {missing_columns}")
        X_train = X_train.drop(columns=drop_feature_columns)
        X_test = X_test.drop(columns=drop_feature_columns)

    retrieval_cache = prepare_retrieval_cache(X_train, X_test)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(output_dir) / f"{timestamp}_{model_name.replace(':', '-')}"
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "model_name": model_name,
                "strategies": strategies,
                "shot_counts": shot_counts,
                "seeds": seeds,
                "max_test_rows": max_test_rows,
                "test_row_selection": test_row_selection,
                "test_sample_seed": test_sample_seed,
                "drop_feature_columns": drop_feature_columns or [],
                "labels": LABELS,
                "created_at": timestamp,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    run_plan: list[tuple[str, int, int]] = []
    for seed in seeds:
        for strategy in strategies:
            valid_shots = [0] if strategy == "zero_shot" else [n for n in shot_counts if n > 0]
            for n_shots in valid_shots:
                run_plan.append((strategy, n_shots, seed))

    summary_rows = []
    prediction_frames = []
    distribution_rows = []

    for run_idx, (strategy, n_shots, seed) in enumerate(run_plan, start=1):
        print(f"\n[{run_idx}/{len(run_plan)}] strategy={strategy}, n_shots={n_shots}, seed={seed}")
        scores, predictions = single_run(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            split_idx=split_idx,
            n_shots=n_shots,
            seed=seed,
            strategy=strategy,
            return_predictions=True,
            retrieval_cache=retrieval_cache,
        )
        scores["run_idx"] = run_idx
        summary_rows.append(scores)
        prediction_frames.append(predictions.assign(run_idx=run_idx))

        true_dist = y_test.value_counts(normalize=True).reindex(LABELS, fill_value=0)
        pred_dist = predictions["prediction"].value_counts(normalize=True).reindex(LABELS, fill_value=0)
        for label in LABELS:
            distribution_rows.append(
                {
                    "run_idx": run_idx,
                    "strategy": strategy,
                    "n_shots": n_shots,
                    "seed": seed,
                    "label": label,
                    "true_share": float(true_dist[label]),
                    "predicted_share": float(pred_dist[label]),
                    "difference": float(pred_dist[label] - true_dist[label]),
                }
            )
        paths = write_result_tables(
            output_dir=output_dir,
            summary_rows=summary_rows,
            prediction_frames=prediction_frames,
            distribution_rows=distribution_rows,
        )
        print(
            "Intermediate results written after "
            f"strategy={strategy}, n_shots={n_shots}: {paths['summary']}"
        )

    summary_path = output_dir / "summary.csv"
    predictions_path = output_dir / "predictions.csv"
    distributions_path = output_dir / "distributions.csv"

    print(f"\nResults written to {output_dir}")
    return {
        "output_dir": output_dir,
        "summary": summary_path,
        "predictions": predictions_path,
        "distributions": distributions_path,
        "config": config_path,
    }


if __name__ == "__main__":
    run_experiment_grid(
        shot_counts=[0, 5, 10, 20],
        drop_feature_columns=["Parteiidentifikation:"],
    )
