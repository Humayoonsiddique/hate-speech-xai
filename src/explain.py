"""Explainability layer: two complementary views.

1. Global: which words most drive each class, directly from the linear
   model's coefficients — exact, not approximated.
2. Local: LIME explanations for individual predictions — perturbs the
   input and observes how the prediction changes, model-agnostic.
"""

from lime.lime_text import LimeTextExplainer

from src.data import clean_text
from src.model import TrainedModel


def top_words_per_class(model: TrainedModel, n: int = 15) -> dict:
    """Exact global explanation: for a linear model over TF-IDF features,
    the coefficient for each word IS its contribution to that class's
    score — no approximation needed."""
    feature_names = model.vectorizer.get_feature_names_out()
    result = {}

    coef = model.classifier.coef_
    class_labels = model.classifier.classes_

    for i, class_idx in enumerate(class_labels):
        class_name = model.class_names[class_idx]
        top_indices = coef[i].argsort()[::-1][:n]
        result[class_name] = [
            (feature_names[idx], round(float(coef[i][idx]), 3))
            for idx in top_indices
        ]
    return result


def explain_prediction(model: TrainedModel, text: str, num_features: int = 8):
    """Local explanation for a single prediction via LIME: which words in
    THIS specific text pushed the prediction toward its predicted class."""
    class_names_ordered = [model.class_names[i] for i in sorted(model.class_names)]
    explainer = LimeTextExplainer(class_names=class_names_ordered)

    def predict_proba_fn(texts):
        cleaned = [clean_text(t) for t in texts]
        X = model.vectorizer.transform(cleaned)
        return model.classifier.predict_proba(X)

    exp = explainer.explain_instance(
        text, predict_proba_fn, num_features=num_features,
        labels=list(range(len(class_names_ordered))),
    )

    cleaned = clean_text(text)
    X = model.vectorizer.transform([cleaned])
    pred_class = int(model.classifier.predict(X)[0])

    return {
        "text": text,
        "predicted_class": model.class_names[pred_class],
        "word_contributions": exp.as_list(label=pred_class),
    }
