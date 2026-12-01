# The parity corpus

parity asks whether a model served through KServe on Charmed Kubeflow makes the same
*decisions* as the model that was validated in-process. To answer that, it needs a corpus:
models, the rows replayed through every serving path ("golden sets"), and the operating
points that turn scores into decisions. This document explains each choice and where it
comes from. The machine-readable definition is [`corpus/corpus.yaml`](../corpus/corpus.yaml);
the content hashes that pin it are in [`corpus/corpus.lock.json`](../corpus/corpus.lock.json).

## Selection criteria

1. **Baselines the literature already uses.** Every tabular dataset appears in a standard
   benchmark (TabArena, Grinsztajn et al.) or is the field's reference dataset for its task,
   so nobody has to take the corpus on trust.
2. **Decisions with consequences.** Credit, fraud and marketing: binary decisions taken at a
   threshold, where a flipped decision costs money. That is where serving fidelity matters,
   and where a regulated customer would ask for a gate.
3. **Servable by the runtimes Charmed Kubeflow ships.** Each model family has a KServe model
   server (sklearnserver, xgbserver, lgbserver, huggingfaceserver).
4. **Coverage of the hypotheses.** Between them, the datasets exercise every input property the
   design names as a possible cause of divergence (table below).
5. **Licences that allow publishing results.** No rows are redistributed: the repository stores
   OpenML IDs, Hugging Face commit SHAs, and hashes of the golden-row ids.
6. **CPU-only, laptop-sized.** No images or video. The largest dataset trains all five models
   in a few minutes on 8 threads, and the transformers are small enough to run on a CPU.

## Tabular datasets

| Name | OpenML | Rows | Features (categorical) | Missing | Positive rate | Appears in |
|---|---|---|---|---|---|---|
| credit-g | [46918](https://www.openml.org/d/46918) | 1,000 | 20 (13) | none | 30.0% | TabArena; fairness and multiplicity studies |
| bank-marketing | [46910](https://www.openml.org/d/46910) | 45,211 | 13 (8) | none | 11.7% | TabArena; Grinsztajn et al.; multiplicity studies |
| credit-default | [46919](https://www.openml.org/d/46919) | 30,000 | 23 (3) | none | 22.1% | TabArena; Grinsztajn et al. |
| give-me-some-credit | [46929](https://www.openml.org/d/46929) | 150,000 | 10 (0) | 19.8% of rows | 6.7% | TabArena; Grinsztajn et al. ("credit") |
| adult | [1590](https://www.openml.org/d/1590) | 48,842 | 14 (8) | 7.4% of rows | 23.9% | The most-used tabular benchmark; fairness and multiplicity studies |
| creditcard-fraud | [1597](https://www.openml.org/d/1597) | 284,807 | 29 (0) | none | 0.17% | The standard fraud and imbalanced-learning baseline |

Where TabArena curated a dataset, its version is used: the curation removes known problems.
For example, bank-marketing drops the call `duration`, which is only known after the outcome
and leaks the label.

**Why each one, in terms of the study:**

- **credit-g**: the only dataset with a *published* cost matrix (rejecting a good customer
  costs 1, accepting a bad one costs 5), so its cost-optimal threshold isn't an assumption.
  Small and categorical-heavy.
- **bank-marketing**: a contact budget is the natural operating point (top-*k* calls).
  Mixed categorical and integer features.
- **credit-default**: wide, integer-valued amounts. Integer inputs survive a float32 cast
  exactly, so this dataset acts as a control for the float-precision hypotheses.
- **give-me-some-credit**: continuous ratios, and numeric missing values in a fifth of the
  rows. Standard JSON has no NaN, so how a missing value travels over the V1 and V2 protocols
  is itself a serving question.
- **adult**: the reference point every reader knows. Its missing values are in categorical
  columns. ([Ding et al., 2021](https://arxiv.org/abs/2108.04884) argue for retiring Adult
  in *fairness* research; parity uses it as a familiar input distribution, not to make
  fairness claims.)
- **creditcard-fraud**: 0.17% positives and alert-budget decisions. This is the public stand-in
  for KONTOGRAPH's anti-money-laundering setting, where an ONNX export that moved the mean score
  by 7.4e-8 changed 12% of alerts. Its 28 PCA components are continuous floats with full
  mantissas: the inputs most exposed to float32 casts. Its golden set is the whole test split
  (56,962 rows, ~98 frauds), so the alert-budget analysis has enough positives.

**Coverage of the design's hypotheses:**

| Hypothesis (design table) | Exercised by |
|---|---|
| float32 casts of inputs (V2 `FP32`, XGBoost's float32 split thresholds) | creditcard-fraud, give-me-some-credit (continuous); credit-default as the integer control |
| missing values over JSON | give-me-some-credit (numeric NaN), adult (categorical NaN) |
| categorical handling (one-hot, native categorical splits) | credit-g, bank-marketing, adult |
| operating points far from 0.5 | credit-g (published costs), creditcard-fraud (alert budget) |
| scale: batching, per-row latency of the harness | creditcard-fraud (57k golden rows) |

**Considered and left out:** HELOC (it is in TabArena, but FICO's terms for the data are
unclear); Bank Account Fraud ([Jesus et al., NeurIPS 2022](https://arxiv.org/abs/2211.13358): a
strong fraud benchmark, but it is non-commercial (CC BY-NC-SA) and Kaggle-only, so CI could
not fetch it); IBM's synthetic AML transactions (a graph problem at millions of rows, out of
scale for a laptop); image and video models (CPU-only hardware).

## Model families

`lr` logistic regression, `rf` random forest, `hgb` scikit-learn HistGradientBoosting, `xgb`
XGBoost, `lgbm` LightGBM. These are the baselines of both TabArena and Grinsztajn et al. that
have a KServe model server. CatBoost (also a TabArena baseline) has no KServe server, so it is
out.

**Hyper-parameters are library defaults** (as in both benchmarks), with fixed seeds, plus one
documented deviation. LightGBM and HGB get XGBoost's default leaf regularisation (minimum leaf
hessian 1, L2 penalty 1). With pure defaults, both diverge on creditcard-fraud: confident
negatives have near-zero hessians, so Newton leaf values explode. LightGBM's largest leaf
reached 4,038 in log-odds; its ROC-AUC peaked at 0.90 after one tree and fell to 0.58 after
100, with scores saturated at exactly 0 and 1. With the fix it reaches 0.979 (HGB 0.969), and
no other dataset moves by more than +0.003.

**Input contract.** Every dataset is encoded once into a float64 matrix. Numeric columns are
kept as they are; categorical columns become integer codes in sorted category order; missing
values are NaN. Every KServe tabular server receives exactly this numeric tensor, so feature
engineering lives upstream (as it would behind a feature store), and parity measures from
"tensor in" to "score out". How each family consumes the codes is documented in
[`src/parity/models.py`](../src/parity/models.py).

**Artifacts.** Each model is logged with its native MLflow flavor and a requirements file pinned
to the training environment:

| Family | MLflow flavor | Artifact file | Loads in KServe as-is? |
|---|---|---|---|
| lr, rf, hgb | sklearn (cloudpickle) | `model.pkl` | sklearnserver: yes (`.pkl` is accepted) |
| xgb | xgboost (`model_format="ubj"`, also MLflow 3.15's default) | `model.ubj` | xgbserver: yes (`.bst`, `.json` and `.ubj` are accepted) |
| lgbm | lightgbm (sklearn API, cloudpickle) | `model.pkl` | lgbserver: no, it loads `*.bst`. The harness exports the booster (`serving/staging.py`) and checks that the export is bit-identical on every golden row |

## Text models

| Name | Model (pinned commit) | Data | Golden rows |
|---|---|---|---|
| sst2-distilbert | `distilbert/distilbert-base-uncased-finetuned-sst-2-english` @ `714eb0f` (Apache-2.0) | GLUE SST-2 validation | all 872 |
| mnli-deberta-xsmall | `cross-encoder/nli-deberta-v3-xsmall` @ `a150876` (Apache-2.0) | GLUE MNLI validation-matched | 1,000 (seeded sample) |

The SST-2 model is the example KServe's own `huggingfaceserver` documentation uses. The NLI
cross-encoder is the kind of model behind hallucination and factual-consistency detectors. Its
sentence-pair inputs and SentencePiece tokenizer stress pre-processing (pairing, truncation,
special tokens). KServe 0.17's `huggingfaceserver` passes V1 `instances` straight to the
tokenizer, so `[premise, hypothesis]` pairs should arrive as pairs; W3 verifies that. The
reference scores one example per forward pass (no padding), so batch effects are measured as a
serving factor rather than baked into the reference.

## The reference environment

The reference is only meaningful if it uses the libraries a careful team would train with,
and a careful team trains with the versions it serves with. `pyproject.toml` therefore
constrains the lock to the versions inside the KServe 0.17.0 runtimes that Charmed Kubeflow's
`kserve-controller` charm deploys by default, and to the MLflow version of the `mlflow-server`
charm (sources checked 20 November 2026):

| Package | Version | Source |
|---|---|---|
| Python | 3.11 | `canonical/kserve-rocks` sklearnserver, xgbserver and lgbserver rocks (Ubuntu 22.04) |
| scikit-learn | 1.5.2 | `kserve/python/sklearnserver/uv.lock` @ v0.17.0 (lgbserver locks 1.6.1) |
| xgboost | 2.1.4 | `kserve/python/xgbserver/uv.lock` @ v0.17.0 |
| lightgbm | 4.6.0 | `kserve/python/lgbserver/uv.lock` @ v0.17.0 |
| numpy / scipy / pandas | 2.2.4 / 1.15.2 / 2.2.3 | all three runtime locks |
| torch / transformers / tokenizers | 2.9.1 (CPU) / 4.57.1 / 0.22.1 | `kserve/python/huggingfaceserver/uv.lock` @ v0.17.0 |
| mlflow | 3.15.1 | `canonical/mlflow-operator` `metadata.yaml` (`charmedkubeflow/mlflow:3.15.1`) |

With versions aligned, RQ1 measures what is left: image, protocol, batching and method
semantics. Version skew becomes a controlled factor in RQ2 and a fault class in RQ4. Every
reference record also stores the full environment (package versions, BLAS and OpenMP thread
pools, CPU model, git commit).

## Operating points

Thresholds are chosen on the calibration split from reference scores, then frozen. A row is
flagged when `score >= threshold`.

- **fixed**: 0.5. This is what `predict()` does implicitly.
- **cost**: the observed calibration score minimising `FP + r * FN`, with `r = 5`. For credit-g,
  `r` is the published cost; for the others it is an assumption, varied in the RQ3
  sensitivity analysis.
- **budget**: the k-th highest calibration score, with k set by an alert rate equal to the
  training prevalence (as many alerts as expected positives).

## Splits and golden sets

Each dataset is split 60/20/20 (train/calibration/test), stratified, with a per-dataset seed
derived from the corpus seed and the dataset name, so adding a dataset never reshuffles another.
The golden set is a seeded uniform sample of 5,000 test rows (all of them when the test split is
smaller, and all 56,962 for creditcard-fraud). No golden row was seen in training or in
threshold selection.

## Leads found while building the corpus (to verify in W2 and W3, not yet results)

- **L1: MLflow 3.15 defaults vs sklearnserver.** MLflow 3.x saves scikit-learn and LightGBM
  sklearn-API models as `model.skops` by default. KServe 0.17's sklearnserver only loads
  `.joblib`, `.pkl` and `.pickle` (`MODEL_EXTENSIONS` in `sklearnserver/model.py`).
  Charmed Kubeflow pairs MLflow 3.15.1 with the KServe 0.17 rocks, so a scikit-learn model
  logged with default settings may not be servable by `modelFormat: sklearn` at all. The default
  skops save also refused our logistic-regression pipeline (`numpy.dtype` is an untrusted
  type) until trusted types were passed.
- **L2: MLServer is not rebuilt.** The charm's `kserve-mlserver` runtime uses upstream
  `seldonio/mlserver:1.5.0`. The MLflow version inside it, and whether it can load MLflow 3
  artifacts at all, is unchecked.
- **L3: two Pythons.** The `huggingfaceserver-cpu` rock is built on Python 3.10 with IPEX;
  the tabular rocks use Python 3.11.
- **L4: the method-semantics gap is large.** The reference already measures how often a
  server returning `predict()` (a hard label at 0.5) would disagree with the validated
  decision at the cost-optimal threshold. See the reference summary in the README.
- **Measured: random forests jitter.** scikit-learn's forest `predict_proba` adds per-tree
  probabilities across threads in a non-deterministic order. With the pickled `n_jobs=8`, up
  to 9 of 5,000 golden rows moved by 1-2 ULP between identical calls (no decision flipped in
  any run). The reference scores forests with `n_jobs=1` (bit-for-bit repeatable) and stores
  the as-logged jitter as `threading_noise`. `n_jobs` travels inside the pickle, so
  sklearnserver will reproduce the jitter, and the comparator's noise floor comes from it.
- **L5: precision of split thresholds.** XGBoost stores split thresholds as float32, while
  LightGBM and scikit-learn compare in float64. Known from format conversions
  ([tidypredict](https://tidypredict.tidymodels.org/articles/float-precision.html),
  [mlprodict](https://xadupre.github.io/draft/mlprodict/notebooks/lightgbm_double.html),
  [onnx/onnx#5851](https://github.com/onnx/onnx/issues/5851)); whether a V2 `FP32` request
  triggers the same effect inside KServe is an RQ2 question.

## References (verify details before citing in the paper)

- Grinsztajn, Oyallon, Varoquaux. *Why do tree-based models still outperform deep learning on
  typical tabular data?* NeurIPS 2022 Datasets and Benchmarks. [arXiv:2207.08815](https://arxiv.org/abs/2207.08815)
- *TabArena: A Living Benchmark for Machine Learning on Tabular Data*, 2025.
  [arXiv:2506.16791](https://arxiv.org/abs/2506.16791) (dataset table B.2, model table 1)
- Jesus et al. *Turning the Tables: Biased, Imbalanced, Dynamic Tabular Datasets for ML
  Evaluation*. NeurIPS 2022 Datasets and Benchmarks. [arXiv:2211.13358](https://arxiv.org/abs/2211.13358)
- Marx, Calmon, Ustun. *Predictive Multiplicity in Classification*. ICML 2020.
- *Predictive Multiplicity in Probabilistic Classification*. [arXiv:2206.01131](https://arxiv.org/abs/2206.01131)
- Ding, Hardt, Miller, Schmidt. *Retiring Adult: New Datasets for Fair Machine Learning*.
  NeurIPS 2021. [arXiv:2108.04884](https://arxiv.org/abs/2108.04884)
- Dal Pozzolo, Caelen, Johnson, Bontempi. *Calibrating Probability with Undersampling for
  Unbalanced Classification*. IEEE SSCI 2015. (creditcard-fraud)
- Yeh, Lien. *The comparisons of data mining techniques for the predictive accuracy of
  probability of default of credit card clients*. Expert Systems with Applications, 2009.
- Moro, Cortez, Rita. *A data-driven approach to predict the success of bank telemarketing*.
  Decision Support Systems, 2014.
- Kohavi. *Scaling Up the Accuracy of Naive-Bayes Classifiers: a Decision-Tree Hybrid*. KDD 1996. (Adult)
- Hofmann. *Statlog (German Credit Data)*. UCI Machine Learning Repository, 1994.
- Sanh et al. *DistilBERT*. 2019. He, Gao, Chen. *DeBERTaV3*. 2021. Wang et al. *GLUE*. ICLR 2019.
  Socher et al. *SST*. EMNLP 2013. Williams, Nangia, Bowman. *MultiNLI*. NAACL 2018.
