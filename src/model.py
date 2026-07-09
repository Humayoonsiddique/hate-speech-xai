"""TF-IDF + Logistic Regression classifier for hate speech / offensive
language / neither. Fully local — no model download needed — and, being a
linear model over interpretable TF-IDF features, its coefficients are
directly inspectable (see src/explain.py), which matters for a bias-audit
tool: you can't audit what you can't inspect.
"""

from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score

from src.data import Example, clean_text


@dataclass
class TrainedModel:
    vectorizer: TfidfVectorizer
    classifier: LogisticRegression
    class_names: dict


def train(train_examples: list[Example], class_names: dict,
          max_features: int = 10000, class_weight: str = "balanced") -> TrainedModel:
    texts = [clean_text(e.text) for e in train_examples]
    labels = [e.label for e in train_examples]

    vectorizer = TfidfVectorizer(
        max_features=max_features, ngram_range=(1, 2),
        stop_words="english", min_df=2,
    )
    X = vectorizer.fit_transform(texts)

    # class_weight="balanced" matters a lot here: "neither" (1,430 examples)
    # is heavily outnumbered by "offensive_language" (19,190) in this real
    # dataset, so an unweighted model would just learn to rarely predict it.
    classifier = LogisticRegression(
        max_iter=1000, class_weight=class_weight, C=1.0,
    )
    classifier.fit(X, labels)

    return TrainedModel(vectorizer=vectorizer, classifier=classifier, class_names=class_names)


def predict(model: TrainedModel, texts: list[str]):
    cleaned = [clean_text(t) for t in texts]
    X = model.vectorizer.transform(cleaned)
    preds = model.classifier.predict(X)
    probs = model.classifier.predict_proba(X)
    return preds, probs


def evaluate(model: TrainedModel, examples: list[Example]) -> dict:
    texts = [e.text for e in examples]
    labels = [e.label for e in examples]
    preds, _ = predict(model, texts)

    report = classification_report(
        labels, preds,
        target_names=[model.class_names[i] for i in sorted(model.class_names)],
        output_dict=True, zero_division=0,
    )
    macro_f1 = f1_score(labels, preds, average="macro")
    return {"report": report, "macro_f1": macro_f1}
