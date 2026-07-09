"""CLI: train the classifier on the real dataset, report performance,
run the fairness audit, and explain individual predictions.
"""

import argparse

from src.bias_audit import audit_fairness
from src.data import CLASS_NAMES, load_dataset, train_val_split
from src.explain import explain_prediction, top_words_per_class
from src.model import evaluate, train


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=str, default="data/labeled_data.csv")
    p.add_argument("--explain-text", type=str, default=None,
                    help="Explain a single prediction for this text")
    p.add_argument("--skip-audit", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()

    examples = load_dataset(args.data)
    train_examples, val_examples = train_val_split(examples)
    print(f"Loaded {len(examples)} tweets ({len(train_examples)} train / "
          f"{len(val_examples)} val)")

    model = train(train_examples, CLASS_NAMES)

    results = evaluate(model, val_examples)
    print(f"\nMacro F1: {results['macro_f1']:.4f}")
    for cls, metrics in results["report"].items():
        if isinstance(metrics, dict) and "f1-score" in metrics:
            print(f"  {cls}: precision={metrics['precision']:.3f} "
                  f"recall={metrics['recall']:.3f} f1={metrics['f1-score']:.3f} "
                  f"support={int(metrics['support'])}")

    print("\nTop words per class (global, exact — linear model coefficients):")
    for cls, words in top_words_per_class(model, n=8).items():
        word_str = ", ".join(f"{w}({s:+.2f})" for w, s in words[:8])
        print(f"  {cls}: {word_str}")

    if not args.skip_audit:
        print("\nFairness audit (AAE-marker proxy, see src/bias_audit.py):")
        audit = audit_fairness(model, val_examples)
        print(f"  {audit.group_a_name} (n={audit.group_a_size}): "
              f"{audit.group_a_flagged_rate:.1%} flagged")
        print(f"  {audit.group_b_name} (n={audit.group_b_size}): "
              f"{audit.group_b_flagged_rate:.1%} flagged")
        print(f"  Disparity: {audit.disparity:+.1%}")

    if args.explain_text:
        print(f"\nExplaining: {args.explain_text!r}")
        exp = explain_prediction(model, args.explain_text)
        print(f"  Predicted: {exp['predicted_class']}")
        for word, weight in exp["word_contributions"]:
            print(f"    {word}: {weight:+.3f}")


if __name__ == "__main__":
    main()
