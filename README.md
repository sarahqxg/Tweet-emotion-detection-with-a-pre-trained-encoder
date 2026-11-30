# Tweet emotion detection with a frozen pre-trained encoder

COMP4150 Advanced Topics in Machine Learning coursework. Topic: *Attention and transformers for NLP*.

**Research question.** With the encoder frozen, do learned attention pooling and learned layer mixing improve on the
standard mean-pooling probe? Do they specifically reduce the long-tweet degradation and the minority-class errors
found in the baseline?

**Approach.** `distilbert-base-uncased` is used as a **frozen** feature extractor, so no encoder parameter is ever
trained. Each tweet is encoded once and the hidden states of all 7 layers are cached. Only small heads are trained
on top. Refinements are added **one at a time** (ablation ladder), and all model selection uses the validation set.

## Results (macro-F1)

Validation: mean ± std over 5 seeds (B0 and TF-IDF are deterministic). Test: evaluated **once**, after all choices
were fixed on validation; the test 95% CI is a bootstrap over test tweets.

| Model | What changes | Trainable params | Val macro-F1 | Test macro-F1 [95% CI] |
|---|---|---:|---:|---:|
| **B0** baseline | mean pooling, last layer, logistic regression | 4,614 | 0.598 | 0.572 [0.541, 0.602] |
| B1 | B0 as a PyTorch linear head | 4,614 | 0.592 ± 0.007 | 0.565 [0.538, 0.591] |
| A1 | B1 + attention pooling | 5,383 | 0.863 ± 0.003 | 0.837 [0.815, 0.856] |
| A2 | B1 + learned layer mix | 4,621 | 0.699 ± 0.002 | 0.668 [0.642, 0.693] |
| **A3 (final)** | attention pooling + layer mix | 5,390 | **0.903 ± 0.004** | **0.869 [0.850, 0.887]** |
| A4 | A3 + class-weighted loss | 5,390 | 0.904 ± 0.002 | 0.867 [0.847, 0.885] |
| A5 | A3 + label smoothing | 5,390 | 0.899 ± 0.007 | 0.868 [0.850, 0.884] |
| *TF-IDF + LR* | reference (bag of words) | 197,886 | 0.754 | 0.722 [0.693, 0.750] |
| *Full fine-tuning* | reference (all encoder weights trained) | 66,958,086 | 0.919 ± 0.003 | 0.881 ± 0.006 |

- A3, A4 and A5 are statistically tied on validation. The final model is the **simplest** tied variant (A3).
- A6 (A3 + class weights + label smoothing) was run only if A4 **and** A5 both beat A3 on validation. They did not,
  so A6 is not part of the reported comparison. The notebook trains it for completeness only.
- TF-IDF and full fine-tuning are **context-only reference models**. They change more than one variable, so they are
  not part of the controlled comparison.

## Repository layout

```
dataset/                     training.csv (16k), validation.csv (2k), test.csv (2k); columns text, label
code/
  reproduce_experiments.ipynb  Option B: the whole experiment in one notebook
  EDA.ipynb                    exploratory data analysis
  common.py                    split + leakage filter, metrics, bootstrap, plots (shared by all scripts)
  baseline.py                  B0 baseline + TF-IDF reference + diagnostics; builds the mean-pooled cache
  advanced.py                  token cache + ablation ladder B1, A1-A6 + analysis (H1-H3, attention maps)
  roc_analysis.py              ROC-AUC / PR-AUC on validation
  finetune_reference.py        full fine-tuning reference (5 seeds)
  final_summary.py             combined validation + test table and figures (reads saved results only)
  results/                     saved results of the reported run (JSON, CSV, figures)
requirements.txt
```

Labels: 0 sadness, 1 joy, 2 love, 3 anger, 4 fear, 5 surprise. Dataset: `dair-ai/emotion`
(Saravia et al., 2018), downloaded from Kaggle: https://www.kaggle.com/datasets/parulpandey/emotion-dataset

## Setup

Python 3.11. Package versions used for the reported results:

| Package | Version | Used for |
|---|---|---|
| torch | 2.7.0 | encoder forward pass, head training, fine-tuning |
| transformers | 4.32.1 | DistilBERT model and tokenizer |
| scikit-learn | 1.3.0 | logistic regression, TF-IDF, metrics |
| statsmodels | 0.14.0 | significance tests (logistic regression, cluster-robust) |
| scipy | 1.11.1 | chi-square test |
| numpy / pandas | 1.26.4 / 2.0.3 | data handling |
| matplotlib | 3.7.2 | figures |
| jupyter, gdown | any | notebook only (gdown: Google Drive download) |

```bash
pip install -r requirements.txt
```

Internet access is needed on the first run to download `distilbert-base-uncased` from the Hugging Face Hub
(about 260 MB). `accelerate` is **not** needed, because training uses plain PyTorch loops.

**Hardware.** The reported run used a MacBook Pro (Apple M6, 24 GB RAM, Apple GPU via PyTorch MPS). The code picks
`cuda`, `mps` or `cpu` automatically. A GPU is strongly recommended. Disk: about 6 GB for the encoder cache.

**Reproducibility.** Seeds are fixed (5 seeds, 42-46, for every trained model). Library versions, device and
hardware are saved in every `results.json`. Apple MPS and CUDA are not bit-for-bit deterministic, so retrained
models can differ slightly in the last digits. B0 and TF-IDF are deterministic.

**Test set.** Every script and the notebook have a switch `EVALUATE_ON_TEST` (default `False`). While it is off,
the test set is never loaded into a model or scored. It was set to `True` once, for the final run in the table above.

**Leakage handling.** The test set is kept intact. Any text that also appears in test is removed from train and
validation, and any validation text that also appears in train is removed from validation (`common.load_splits`).

---

## Option A: run the Python scripts

Run from the repository root. Each script has its settings at the top (section `0. Settings`).

```
dataset/*.csv
   │
   ├─► 1. baseline.py ──► frozen DistilBERT, run once ──► mean-pooled cache  (code/results/cache/)
   │                     B0: scaling x C tuned on val, diagnostics, layer probe, stats tests
   │                     TF-IDF + LR reference
   │
   ├─► 2. advanced.py ──► token-level cache (built once, ~4 GiB)
   │                     B1, A1, A2, A3 ─► best architecture ─► A4, A5 (─► A6 only if A4 and A5 both win)
   │                     analysis: ablation table, H1 length, H2 layer weights, H3 recall, attention maps,
   │                     final-model rule
   │
   ├─► 3. roc_analysis.py ──► ROC-AUC / PR-AUC of B1, A1, A3, A4 (validation)
   │
   ├─► 4. finetune_reference.py ──► full fine-tuning reference, 5 seeds (independent of 1-3)
   │
   └─► 5. final_summary.py ──► validation + test table and figures (needs the test runs)
```

**Step 1: baseline and TF-IDF** (several minutes)

```bash
python code/baseline.py
```

Runs the frozen encoder once and caches the mean-pooled hidden states of all 7 layers. Then it tunes B0 (feature
scaling x C) on validation and runs the TF-IDF reference. Outputs go to
`code/results/baseline/frozen_meanpool_lr[_N]/` (a new numbered folder for each run). They include `results.json`,
`summary.csv`, the confusion matrix, per-class F1, length buckets, layer probe, statistical tests and misclassified
examples.

**Step 2: ablation ladder** (about 1 h 40 min on an Apple M-series GPU; longer on a CPU)

```bash
python code/advanced.py              # train (resumable) + analyse
python code/advanced.py --analyze    # analysis only, from the saved runs
```

The first run builds the token-level cache. Each variant is trained over the full grid: learning rate {1e-3, 3e-3}
x weight decay {0, 1e-4, 1e-2} x 5 seeds, with AdamW, batch 64, at most 30 epochs and early stopping on validation
macro-F1. The grid point is selected by the mean over seeds. Every finished run is saved in
`code/results/advanced/runs/`, so if the script stops, rerunning it skips finished runs. B0 is refit from the
newest baseline run of step 1, so run step 1 first. Outputs go to `code/results/advanced/`: `results.json`,
`ablation_summary_val.csv`, length-bucket, layer-weight and attention figures, and per-class recall.
Note: this overwrites the saved results of the reported run in that folder.

**Step 3: ROC / PR analysis** (minutes)

```bash
python code/roc_analysis.py
```

Validation only. Outputs go to `code/results/advanced/roc/`.

**Step 4: full fine-tuning reference** (about 45 min on an Apple M-series GPU, 5 seeds; much longer on a CPU)

```bash
python code/finetune_reference.py
```

Fine-tunes all 66.96M parameters (lr 2e-5, 5 epochs, best epoch on validation). Outputs go to
`code/results/finetune/full_ft_5seeds_5epochs_lr2e-05[_N]/`.

**Step 5: final test run and summary** (only once all choices are fixed)

1. Set `EVALUATE_ON_TEST = True` in `baseline.py`, `advanced.py` and `finetune_reference.py`, and rerun steps 1, 2
   (`--analyze` is enough if the runs exist) and 4.
2. Run `python code/final_summary.py`. It reads saved results only and writes
   `code/results/final_test/final_summary_val_test.csv`, `val_vs_test.png` and `length_buckets_test.png`.
   The folders it reads are set at the top of the script (`BASELINE_RUN`, `FINETUNE_RUN`). Point them to your new
   run folders.
3. Set the switches back to `False`.

---

## Option B: use the notebook

`code/reproduce_experiments.ipynb` runs the whole experiment in one place, and computes every metric itself. It
imports the scripts above, so it runs exactly the same code. Open it from the `code/` folder:

```bash
cd code
jupyter notebook reproduce_experiments.ipynb
```

Set the options in the first code cell, then run all cells:

| Setting | Options |
|---|---|
| `ENCODER_OUTPUT_SOURCE` | `"extract"`: run the frozen encoder on your machine (needs the Hugging Face download). `"download"`: download the saved encoder outputs (about 5.2 GB) from Google Drive (`GDRIVE_LINK`, file or folder link). |
| `RUN_MODE` | `"full"`: the full grid as in the report. `"selected"`: only the (lr, weight decay) each variant selected in the original run, about 6x faster. |
| `RUN_FULL_FINETUNE` | `True` / `False`: include the full fine-tuning reference (slow without a GPU). |
| `EVALUATE_ON_TEST` | `False` (default) / `True`: also score the test set, to reproduce the test column above. |

What the notebook runs: data and leakage filter, encoder outputs, B0, B1-A5, analysis (H1-H3, attention maps,
final-model rule), A6 (shown only), ROC/PR, TF-IDF and full fine-tuning, a summary table, and a comparison of the
rerun with the reported numbers. All outputs go to `code/results/rerun/`, so the saved results of the reported run
are never overwritten. Head training is resumable.
