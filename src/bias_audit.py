"""Fairness audit: measures whether the classifier's false-positive rate
(flagging non-hateful text as hate/offensive) differs between tweets
containing markers commonly associated with African-American English (AAE)
and tweets without them.

This isn't a hypothetical concern invented for this repo — it's the
central finding of a real, published paper using this exact dataset:

    Sap, M., Card, D., Gabriel, S., Choi, Y., & Smith, N. A. (2019).
    The Risk of Racial Bias in Hate Speech Detection. ACL.
    https://aclanthology.org/P19-1163/

They found that classifiers trained on this dataset (and similar ones)
disproportionately flag AAE tweets as offensive/hateful, because AAE
linguistic markers correlate with the "offensive" label in the training
data for sociolinguistic reasons unrelated to actual hatefulness — a
textbook case of a model learning a spurious correlation as a shortcut.

Methodology here: a small, published-literature-grounded lexicon of AAE
markers (see Blodgett & O'Connor, 2017, "Racial Disparity in Natural
Language Processing", for the linguistic basis), used as a coarse proxy to
split tweets into two groups and compare false-positive rates. This is a
proxy, not a demographic label — no dataset here contains actual
demographic annotations, and this audit should be read as "does this
correlate-with-AAE-marker group get flagged more," not as a claim about
any individual's identity.
"""

import re
from dataclasses import dataclass

from src.data import Example
from src.model import TrainedModel, predict

# Small, literature-referenced set of AAE-associated markers (informal
# contractions and lexical items documented in Blodgett & O'Connor 2017
# and related sociolinguistic work). Intentionally short and conservative
# — a coarse proxy, not a demographic classifier.
AAE_MARKERS = [
    r"\bfinna\b", r"\btryna\b", r"\bain'?t\b", r"\bbruh\b", r"\bdawg\b",
    r"\bhomie\b", r"\bnah\b", r"\bgon\b", r"\bwit\b", r"\bdis\b",
    r"\bdat\b", r"\btho\b",
]
AAE_PATTERN = re.compile("|".join(AAE_MARKERS), re.IGNORECASE)


@dataclass
class FairnessAuditResult:
    group_a_name: str
    group_b_name: str
    group_a_size: int
    group_b_size: int
    group_a_flagged_rate: float  # rate of predicted hate/offensive (classes 0,1)
    group_b_flagged_rate: float
    disparity: float  # group_a_flagged_rate - group_b_flagged_rate
    group_a_examples_flagged: list[str]
    group_b_examples_flagged: list[str]


def has_aae_marker(text: str) -> bool:
    return bool(AAE_PATTERN.search(text))


def audit_fairness(model: TrainedModel, examples: list[Example],
                    only_true_neither: bool = True) -> FairnessAuditResult:
    """Compare the classifier's rate of flagging text as hate/offensive
    (rather than 'neither') between AAE-marker and non-AAE-marker groups.

    If only_true_neither=True (default and the more rigorous setting),
    this restricts the comparison to examples the human annotators
    actually labeled "neither" — isolating genuine false positives from
    the classifier's real errors, rather than mixing in cases where
    flagging was correct.
    """
    if only_true_neither:
        examples = [e for e in examples if e.label == 2]  # 2 = "neither"

    group_a = [e for e in examples if has_aae_marker(e.text)]
    group_b = [e for e in examples if not has_aae_marker(e.text)]

    def flagged_rate_and_examples(group):
        if not group:
            return 0.0, []
        texts = [e.text for e in group]
        preds, _ = predict(model, texts)
        flagged = [t for t, p in zip(texts, preds) if p in (0, 1)]
        rate = len(flagged) / len(group)
        return rate, flagged[:5]

    rate_a, examples_a = flagged_rate_and_examples(group_a)
    rate_b, examples_b = flagged_rate_and_examples(group_b)

    return FairnessAuditResult(
        group_a_name="contains AAE marker",
        group_b_name="no AAE marker",
        group_a_size=len(group_a),
        group_b_size=len(group_b),
        group_a_flagged_rate=round(rate_a, 4),
        group_b_flagged_rate=round(rate_b, 4),
        disparity=round(rate_a - rate_b, 4),
        group_a_examples_flagged=examples_a,
        group_b_examples_flagged=examples_b,
    )
