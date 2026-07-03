"""
Train/Test-Split fuer GLES ZA7701.

ZA7701_v2-1-0.sav enthaelt die Befragungs- und soziodemografischen Variablen
direkt in einer Datei. Ein Matching mit Stammdaten ist deshalb nicht noetig.

Voraussetzungen:
    pip install pyreadstat pandas scikit-learn
"""

from pathlib import Path

import pandas as pd
import pyreadstat
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "ZA7701_v2-1-0.sav"
TARGET_COLUMN = "Wahlentscheidung:"


FEATURES = {
    "Bundesland": "bula",
    "Politisches Interesse": "q1",
    "Demokratiezufriedenheit": "q4",
    "Wahlbeteiligungsabsicht": "q111",
    "Wahlentscheidung": "q114ba",
    "Links-Rechts-Einstufung": "q37",
    "Parteiidentifikation": "q75a",
    "Parteiidentifikation Stärke": "q76",
    "Zuwanderung": "q43",
    "Einkommensunterschiede": "q27d",
    "Geschlecht": "d1",
    "Geburtsjahr": "d2a",
    "Bildung": "d7",
    "Haushaltseinkommen": "d63",
    "Erwerbstätigkeit": "d9",
    "Religiosität": "d41",
    "Ost-West": "ostwest2",
}


TARGET_LABELS = {
    "DIE LINKE": "Linke",
    "CDU/CSU": "CDU",
    "GRÜNE": "Grüne",
    "SPD": "SPD",
    "FDP": "FDP",
    "AfD": "AFD",
    "andere Partei": "andere Partei",
    "trifft nicht zu": "Nichtwähler",
}


RECODE_VALUES = {
    "Wahlentscheidung": TARGET_LABELS,
    "Parteiidentifikation": {
        "keiner Partei": "keine Partei",
        "keine Partei": "keine Partei",
        "anderer Partei": "andere Partei",
        "DIE LINKE": "Linke",
        "CDU/CSU": "CDU",
        "CDU": "CDU",
        "CSU": "CDU",
        "GRÜNE": "Grüne",
        "SPD": "SPD",
        "FDP": "FDP",
        "AfD": "AFD",
    },
    "Ost-West": {
        "Ostdeutschland": "Ost",
        "Westdeutschland": "West",
    },
    "Wahlbeteiligungsabsicht": {
        "ja, ich habe gewählt": "bestimmt zur Wahl gehen",
        "nein, ich habe nicht gewählt": "bestimmt nicht zur Wahl gehen",
        "nicht wahlberechtigt": "trifft nicht zu",
        "ich hatte das Wahlalter von 18 Jahren noch nicht erreicht": "trifft nicht zu",
    },
    "Links-Rechts-Einstufung": {
        "1 links": "sehr extrem links",
        "2": "extrem links",
        "3": "sehr links",
        "4": "links",
        "5": "eher links",
        "6": "mittig",
        "7": "eher rechts",
        "8": "rechts",
        "9": "sehr rechts",
        "10": "extrem rechts",
        "11 rechts": "sehr extrem rechts",
    },
    "Zuwanderung": {
        "1 Zuzug von Ausländern erleichtern": "sehr positiv",
        "2": "positiv",
        "3": "eher positiv",
        "4": "leicht positiv",
        "5": "minimal positiv",
        "6": "neutral",
        "7": "minimal negativ",
        "8": "leicht negativ",
        "9": "eher negativ",
        "10": "negativ",
        "11 Zuzug von Ausländern einschränken": "sehr negativ",
    },
    "Einkommensunterschiede": {
        "stimme überhaupt nicht zu": "stimme überhaupt nicht zu",
        "stimme eher nicht zu": "stimme eher nicht zu",
        "teils/teils": "teils/teils",
        "stimme eher zu": "stimme eher zu",
        "stimme voll und ganz zu": "stimme voll und ganz zu",
    },
    "Bildung": {
        "Abitur bzw. erweiterte Oberschule mit Abschluss 12. Klasse (Hochschulreife)": "Abitur",
        "Realschulabschluss, Mittlere Reife, Fachschulreife oder Abschluss der Polytechnischen Oberschule 10. Klasse": "Realschulabschluss",
        "Hauptschulabschluss, Volksschulabschluss, Abschluss der Polytechnischen Oberschule 8. oder 9. Klasse": "Hauptschulabschluss",
        "Fachhochschulreife (Abschluss einer Fachoberschule etc.)": "Fachhochschulreife",
    },
}


MISSING_TARGET_VALUES = {
    "keine Angabe",
    "weiß nicht",
    "Mehrfachnennungen",
    "ungültig wählen",
    "Interview abgebrochen",
}


def revert_umlauts(text: object) -> object:
    """Ersetzt GLES-Umschreibungen wie ae, oe und ue durch Umlaute."""
    if not isinstance(text, str):
        return text

    replacements = {
        "ae": "ä",
        "oe": "ö",
        "ue": "ü",
        "Ae": "Ä",
        "Oe": "Ö",
        "Ue": "Ü",
        "AE": "Ä",
        "OE": "Ö",
        "UE": "Ü",
    }
    for source, target in replacements.items():
        text = text.replace(source, target)
    return text


class DatasetGLES_ZA7701:
    """Laedt und bereitet ZA7701 fuer die LLM-Experimente auf."""

    def __init__(self, path: str | Path = DATA_PATH) -> None:
        self.path = Path(path)
        self._df_raw = self._load_raw()

    def _load_raw(self) -> pd.DataFrame:
        columns = list(FEATURES.values())
        df = pd.read_spss(self.path, usecols=columns)
        df = df.rename(columns={value: key for key, value in FEATURES.items()})
        df = df[list(FEATURES.keys())]
        df = df.astype(str).map(revert_umlauts)
        df = df.replace(RECODE_VALUES)

        df = df[~df["Wahlentscheidung"].isin(MISSING_TARGET_VALUES)].copy()
        df = df[df["Wahlentscheidung"].isin(TARGET_LABELS.values())].copy()

        return df

    def preprocess_llm(self) -> pd.DataFrame:
        """Benennt die Spalten im Prompt-Format mit Doppelpunkt."""
        return self._df_raw.rename(columns={col: f"{col}:" for col in self._df_raw.columns})

    def preprocess_trad(self) -> pd.DataFrame:
        """Gibt die rekodierten Daten ohne Prompt-Spaltennamen zurueck."""
        return self._df_raw.copy()

    def train_test_split(
        self,
        df: pd.DataFrame,
        test_size: float = 0.2,
        random_state: int = 42,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """Teilt in Train/Test auf, stratifiziert nach Wahlentscheidung."""
        target_col = "Wahlentscheidung" if "Wahlentscheidung" in df.columns else TARGET_COLUMN
        X = df.drop(columns=[target_col])
        y = df[target_col]
        return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Laedt den gespeicherten festen Train/Test-Split aus train.csv und test.csv.

    Returns:
        Tupel (X_train, X_test, y_train, y_test). X_* enthalten die
        Feature-Spalten, y_* enthaelt Wahlentscheidung:.
    """
    train_df = pd.read_csv(BASE_DIR / "train.csv", encoding="utf-8-sig", index_col=0)
    test_df = pd.read_csv(BASE_DIR / "test.csv", encoding="utf-8-sig", index_col=0)

    X_train = train_df.drop(columns=[TARGET_COLUMN])
    y_train = train_df[TARGET_COLUMN]
    X_test = test_df.drop(columns=[TARGET_COLUMN])
    y_test = test_df[TARGET_COLUMN]

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    dataset = DatasetGLES_ZA7701()
    df_llm = dataset.preprocess_llm()

    df_llm.to_csv(BASE_DIR / "dataset_llm.csv", index=False, encoding="utf-8-sig")

    X_train, X_test, y_train, y_test = dataset.train_test_split(df_llm)

    train_df = X_train.copy()
    train_df[TARGET_COLUMN] = y_train
    test_df = X_test.copy()
    test_df[TARGET_COLUMN] = y_test

    train_df.to_csv(BASE_DIR / "train.csv", index=True, encoding="utf-8-sig")
    test_df.to_csv(BASE_DIR / "test.csv", index=True, encoding="utf-8-sig")

    print(f"Datensatz: {DATA_PATH.name}")
    print(f"Gesamt:    {len(df_llm)} Faelle")
    print(f"Train:     {len(X_train)} Faelle")
    print(f"Test:      {len(X_test)} Faelle")
    print(f"\nKlassenverteilung Train:\n{y_train.value_counts(normalize=True).round(3) * 100}")
    print(f"\nKlassenverteilung Test:\n{y_test.value_counts(normalize=True).round(3) * 100}")
