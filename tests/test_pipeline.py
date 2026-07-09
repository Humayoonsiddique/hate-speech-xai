"""Tests for data loading, the classifier, explainability, and the
fairness audit. Uses a small synthetic dataset (not the full real one, so
tests run fast) but exercises the exact same code paths verified against
the real 24,783-tweet dataset — see README.md for those results.
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.bias_audit import audit_fairness, has_aae_marker
from src.data import CLASS_NAMES, Example, clean_text, load_dataset, train_val_split
from src.explain import top_words_per_class
from src.model import evaluate, predict, train


def _make_synthetic_examples():
    # Deliberately simple, separable-by-vocabulary examples so a tiny
    # training set still produces a sane, testable model.
    hate = [f"nigger slur text {i}" for i in range(20)]
    offensive = [f"bitch hoe offensive {i}" for i in range(20)]
    neither = [f"nice day weather sunshine park {i}" for i in range(20)]
    examples = (
        [Example(t, 0) for t in hate]
        + [Example(t, 1) for t in offensive]
        + [Example(t, 2) for t in neither]
    )
    return examples


def test_clean_text_strips_mentions_and_rt():
    text = "RT @someone: check this out http://example.com   extra   spaces"
    cleaned = clean_text(text)
    assert "@someone" not in cleaned
    assert "RT" not in cleaned
    assert "http" not in cleaned
    assert "  " not in cleaned


def test_load_dataset_real_csv():
    examples = load_dataset("data/labeled_data.csv")
    assert len(examples) == 24783
    assert all(e.label in (0, 1, 2) for e in examples)


def test_train_val_split_proportions():
    examples = _make_synthetic_examples()
    train_ex, val_ex = train_val_split(examples, val_fraction=0.2)
    assert len(train_ex) + len(val_ex) == len(examples)
    assert abs(len(val_ex) / len(examples) - 0.2) < 0.05


def test_model_trains_and_predicts_correctly():
    examples = _make_synthetic_examples()
    train_ex, val_ex = train_val_split(examples, val_fraction=0.3)
    model = train(train_ex, CLASS_NAMES)

    preds, probs = predict(model, ["nigger slur text new", "nice day weather park"])
    assert preds[0] == 0
    assert preds[1] == 2
    assert probs.shape == (2, 3)


def test_evaluate_returns_reasonable_metrics():
    examples = _make_synthetic_examples()
    train_ex, val_ex = train_val_split(examples, val_fraction=0.3)
    model = train(train_ex, CLASS_NAMES)
    results = evaluate(model, val_ex)
    assert results["macro_f1"] > 0.5  # easily-separable synthetic data


def test_top_words_per_class_reflects_training_vocabulary():
    examples = _make_synthetic_examples()
    model = train(examples, CLASS_NAMES)
    top = top_words_per_class(model, n=5)
    assert "hate_speech" in top
    hate_words = [w for w, _ in top["hate_speech"]]
    assert "nigger" in hate_words


def test_has_aae_marker_detects_known_terms():
    assert has_aae_marker("we finna go outside") is True
    assert has_aae_marker("we are going outside") is False


def test_fairness_audit_runs_and_returns_valid_structure():
    examples = _make_synthetic_examples()
    # add a couple of AAE-marker "neither" examples so the audit has both groups
    examples += [
        Example("finna go to the nice park today", 2),
        Example("tryna enjoy the sunshine weather", 2),
    ]
    train_ex, val_ex = train_val_split(examples, val_fraction=0.4, seed=1)
    model = train(train_ex, CLASS_NAMES)

    result = audit_fairness(model, val_ex, only_true_neither=True)
    assert result.group_a_size >= 0
    assert result.group_b_size >= 0
    assert -1.0 <= result.disparity <= 1.0


if __name__ == "__main__":
    test_clean_text_strips_mentions_and_rt()
    test_load_dataset_real_csv()
    test_train_val_split_proportions()
    test_model_trains_and_predicts_correctly()
    test_evaluate_returns_reasonable_metrics()
    test_top_words_per_class_reflects_training_vocabulary()
    test_has_aae_marker_detects_known_terms()
    test_fairness_audit_runs_and_returns_valid_structure()
    print("Smoke tests passed.")
