"""Loader for the Davidson et al. (2017) hate speech / offensive language
dataset: 24,783 real, human-annotated tweets, 3 classes.

Source: https://github.com/t-davidson/hate-speech-and-offensive-language
Citation: Davidson, T., Warmsley, D., Macy, M., & Weber, I. (2017).
Automated Hate Speech Detection and the Problem of Offensive Language.
ICWSM.
"""

import csv
import re
from dataclasses import dataclass

CLASS_NAMES = {0: "hate_speech", 1: "offensive_language", 2: "neither"}


@dataclass
class Example:
    text: str
    label: int


def load_dataset(path: str) -> list[Example]:
    examples = []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            examples.append(Example(text=row["tweet"], label=int(row["class"])))
    return examples


def clean_text(text: str) -> str:
    """Light cleaning: strip RT markers, @mentions, URLs, and excess
    whitespace, while leaving the actual language intact (important — we
    don't want to strip anything that carries the signal the classifier
    or the bias audit needs to see)."""
    text = re.sub(r"^RT\s+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def train_val_split(examples: list[Example], val_fraction: float = 0.2, seed: int = 42):
    import random
    rng = random.Random(seed)
    shuffled = examples.copy()
    rng.shuffle(shuffled)
    n_val = int(len(shuffled) * val_fraction)
    return shuffled[n_val:], shuffled[:n_val]
