# Bias-Aware Hate Speech Detection with Explainability

A hate speech / offensive language classifier with two layers of
transparency built in from the start: **explainability** (why did the
model make this prediction?) and a **fairness audit** (does the model
make more mistakes on some groups than others?) — aligned with research
directions like Tor Vergata's ART group (KERM-HATE: using linguistic
signals to de-bias hate speech recognizers).

> **Content warning**: the dataset and this README's example outputs
> contain real slurs and offensive language, since that's what a hate
> speech classifier necessarily trains and is evaluated on. This is
> standard for hate speech NLP research, not gratuitous.

## Dataset

[Davidson, Warmsley, Macy & Weber (2017), "Automated Hate Speech Detection
and the Problem of Offensive Language,"](https://github.com/t-davidson/hate-speech-and-offensive-language)
ICWSM. **24,783 real, human-annotated tweets**, 3 classes: hate speech
(1,430), offensive language (19,190), neither (4,163) — genuinely
imbalanced, included directly in this repo (`data/labeled_data.csv`, 2.5MB).

## Why "bias-aware," specifically

This isn't a generic fairness disclaimer — it's built around a **real,
published finding on this exact dataset**:

> Sap, M., Card, D., Gabriel, S., Choi, Y., & Smith, N. A. (2019). [The
> Risk of Racial Bias in Hate Speech Detection](https://aclanthology.org/P19-1163/).
> ACL.

They found that classifiers trained on datasets like this one
disproportionately flag African-American English (AAE) as offensive/
hateful — a spurious correlation the model picks up between AAE
linguistic markers and the "offensive" label, unrelated to actual
hatefulness. `src/bias_audit.py` reproduces this check: a small,
literature-referenced lexicon of AAE markers (see Blodgett & O'Connor,
2017) splits tweets into two groups, and the audit compares false-positive
rates between them.

**This is a coarse proxy, not a demographic classifier** — no dataset used
here contains actual demographic labels. Read results as "does the
AAE-marker-correlated group get flagged more," not as any claim about
individuals' identity.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
python -m src.cli
python -m src.cli --explain-text "I hate all of you idiots, get out of here"
```

### Real results (full 24,783-tweet dataset, this repo, this run)

**Classification performance** (TF-IDF + class-weighted Logistic
Regression, 80/20 split):

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| hate_speech | 0.325 | 0.592 | 0.420 | 272 |
| offensive_language | 0.965 | 0.868 | 0.914 | 3,848 |
| neither | 0.779 | 0.932 | 0.849 | 836 |
| **macro avg** | 0.690 | 0.797 | **0.727** | 4,956 |

hate_speech is the hardest class — expected and consistent with published
results on this dataset: it's both the rarest class (272 val examples)
and the most subjective/context-dependent label.

**Fairness audit** — false-positive rate (flagging genuinely non-hateful
text as hate/offensive), split by AAE-marker proxy, restricted to tweets
human annotators actually labeled "neither":

| Group | n | Flagged rate |
|---|---|---|
| Contains AAE marker | 30 | 16.7% |
| No AAE marker | 806 | 6.5% |
| **Disparity** | | **+10.2 points** |

This directly replicates the direction of Sap et al.'s finding: text with
AAE markers gets false-positive-flagged at a meaningfully higher rate.
**Caveat**: the AAE-marker group here is small (n=30) — worth rerunning
with a larger/more balanced sample or a proper AAE classifier (Blodgett et
al. built one) before treating the exact percentage as precise; the
direction of the effect is what matters and what's been independently
published.

**Global explainability** (exact — linear model coefficients, not
approximated):

```
hate_speech: faggot(+6.00), faggots(+5.28), nigger(+5.07), niggers(+4.89), nigga(+4.76)
offensive_language: bitch(+11.38), bitches(+8.66), pussy(+7.12), hoes(+6.45), hoe(+5.22)
```

**Local explainability** (LIME, per-prediction):
```
Text: "I hate all of you idiots, get out of here"
Predicted: hate_speech
  hate: +0.450
  idiots: +0.048
```

## Testing

```bash
python -m pytest tests/test_pipeline.py -v
```

8 tests, all passing, including one that loads and validates the full
real 24,783-row dataset.

## Extending

- Swap the AAE-marker lexicon proxy for a proper dialect classifier
  (Blodgett et al., 2016, built one specifically for this purpose) for a
  more rigorous audit.
- Add demographic parity / equalized odds metrics if you get access to a
  dataset with actual (consented, ethically sourced) demographic labels —
  this repo deliberately doesn't fabricate or infer those.
- Try a transformer-based classifier (e.g. fine-tuned BERT) instead of
  TF-IDF + Logistic Regression for higher raw accuracy — note this trades
  away the exact-coefficient global explainability this repo relies on;
  you'd lean more heavily on LIME/SHAP at that point.

## License

MIT for this code — see `LICENSE`. The dataset has its own citation
requirement — cite Davidson et al. (2017) if you use it.
