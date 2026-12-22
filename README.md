Bias-Aware Hate Speech Detection with Explainability

A hate speech and offensive language classifier with two kinds of transparency built in from the start: explainability (why did the model make this prediction?) and a fairness audit (does the model make more mistakes on some groups than others?).

Content warning: the dataset contains real slurs and offensive language, because that is what a hate speech classifier has to be trained and tested on. In this README, slurs in the example outputs are partly masked.

Dataset

Davidson, Warmsley, Macy & Weber (2017), "Automated Hate Speech Detection and the Problem of Offensive Language," ICWSM. 24,783 human-annotated tweets in 3 classes: hate speech (1,430), offensive language (19,190) and neither (4,163). The classes are very imbalanced. The data is included in this repo (data/labeled_data.csv, 2.5 MB).

Why "bias-aware"

The audit is based on a published finding on this same dataset:

Sap, M., Card, D., Gabriel, S., Choi, Y., & Smith, N. A. (2019). The Risk of Racial Bias in Hate Speech Detection. ACL.

They found that classifiers trained on data like this flag African-American English (AAE) as offensive or hateful more often than other text. The model learns a false link between AAE language features and the "offensive" label, which has nothing to do with real hatefulness. src/bias_audit.py repeats this check. A small lexicon of AAE markers taken from the literature (see Blodgett & O'Connor, 2017) splits the tweets into two groups, and the audit compares false positive rates between them.

This is a rough proxy, not a demographic classifier. None of the data here has real demographic labels. The results mean "is the group of tweets with AAE markers flagged more often", not anything about a person's identity.

Setup
bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
Usage
bash
python -m src.cli
python -m src.cli --explain-text "I hate all of you idiots, get out of here"
Results (full 24,783-tweet dataset)

Classification (TF-IDF with class-weighted logistic regression, 80/20 split):

Class	Precision	Recall	F1	Support
hate_speech	0.325	0.592	0.420	272
offensive_language	0.965	0.868	0.914	3,848
neither	0.779	0.932	0.849	836
macro avg	0.690	0.797	0.727	4,956

hate_speech is the hardest class, which matches published results on this dataset. It is the rarest class (272 validation examples) and the most subjective, context-dependent label.

Fairness audit: the false positive rate, meaning non-hateful text that gets flagged as hate or offensive. It is split by the AAE marker proxy and only uses tweets that human annotators labelled "neither".

Group	n	Flagged rate
Contains AAE marker	30	16.7%
No AAE marker	806	6.5%
Disparity		+10.2 points

This points in the same direction as Sap et al.: text with AAE markers is wrongly flagged more often. Limitation: the AAE marker group is small (n=30), so the exact percentage is not reliable. It should be repeated with a larger sample or a proper AAE dialect classifier. The direction of the effect is the main result, and it agrees with the published work.

Global explainability (exact linear model coefficients, not an approximation):

hate_speech: f*ggot(+6.00), f*ggots(+5.28), n*gger(+5.07), n*ggers(+4.89), n*gga(+4.76)
offensive_language: b*tch(+11.38), b*tches(+8.66), p*ssy(+7.12), h*es(+6.45), h*e(+5.22)

Local explainability (LIME, for one prediction):

Text: "I hate all of you idiots, get out of here"
Predicted: hate_speech
  hate: +0.450
  idiots: +0.048
Testing
bash
python -m pytest tests/test_pipeline.py -v

8 tests, all passing, including one that loads and checks the full 24,783-row dataset.

Future work
Replace the AAE marker lexicon with a proper dialect classifier (Blodgett et al., 2016, built one for this purpose) for a stronger audit.
Add demographic parity and equalised odds metrics using a dataset with real, consented demographic labels. This repo does not guess or invent such labels.
Try a transformer classifier such as fine-tuned BERT for higher accuracy. This would lose the exact-coefficient global explanations used here, so the explanations would rely more on LIME or SHAP.
License

MIT for this code, see LICENSE. Please cite Davidson et al. (2017) if you use the dataset.
