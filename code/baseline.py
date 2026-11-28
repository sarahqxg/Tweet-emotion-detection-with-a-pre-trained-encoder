"""
Baseline: frozen DistilBERT + masked mean pooling + logistic regression.

Dataset: dair-ai/emotion (6 labels: sadness, joy, love, anger, fear, surprise).
Recipe : distilbert-base-uncased is used as a fixed feature extractor (no parameter is trained).
         Each tweet is encoded once; the hidden states of all 7 layers (embedding output + 6
         Transformer layers) are mean-pooled over real tokens (attention mask, padding excluded)
         and cached to disk. The baseline classifier is StandardScaler + multinomial logistic
         regression on the LAST layer; C is tuned on validation macro-F1.
         The other layers are used by a layer-probe diagnostic.
Uncert.: LR on frozen features is deterministic, so uncertainty is a 95% bootstrap CI over the
         evaluation set. The multi-seed loop lives in finetune_reference.py (trainable models).
Refs   : TF-IDF + logistic regression (below) and full fine-tuning (finetune_reference.py).
Test   : used only when EVALUATE_ON_TEST = True (final run). All diagnostics run on validation.

Run from the project root:
    ~/anaconda3/bin/python code/baseline.py
Outputs go to code/results/baseline/<RUN_NAME>/; feature cache to code/results/cache/.
"""

# =============================================================================
# 0. Settings  (all tunable values live here)
# =============================================================================

# --- Encoder (frozen) ---
MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 64                          # sub-word tokens incl. [CLS]/[SEP]; % truncated is printed
EXTRACT_BATCH_SIZE = 64                  # batch size for the (no-grad) feature extraction
BASELINE_LAYER = -1                      # hidden state used by the baseline (-1 = last layer)

# --- Logistic regression (classifier-only tuning; the feature design above stays fixed) ---
C_GRID = [0.001, 0.01, 0.1, 1, 10]       # coarse grid for C, tuned on val macro-F1
                                         # (0.001 added: layer 0's best C was at the old lower edge)
MAX_EDGE_EXTENSIONS = 3                  # if the best C is at a grid edge, extend by x10 up to this often
FINE_C_FACTORS = [0.3, 0.5, 2, 3]        # fine stage: best coarse C times these factors
SCALINGS = ["standard", "none", "l2"]    # standard = per-dim z-score (fit on train); none = raw;
                                         # l2 = each row scaled to unit norm (stateless)
DEFAULT_SCALING, DEFAULT_C = "standard", 0.1   # previous baseline config, for the paired comparison
LOGREG_MAX_ITER = 2000
LOGREG_RETRY_MAX_ITER = 10000            # refit once with this if lbfgs did not converge
LOGREG_RANDOM_STATE = 0                  # lbfgs is deterministic; fixed anyway for completeness

# --- Uncertainty ---
BOOTSTRAP_SAMPLES = 1000
BOOTSTRAP_SEED = 0

# --- Data handling ---
REMOVE_SPLIT_OVERLAP = True              # test intact; overlaps dropped from train/val (common.load_splits)
EVALUATE_ON_TEST = False                 # final one-shot test run (set 28 Nov 2026), before that never use test for development

# --- Diagnostics ---
RUN_LAYER_PROBE = True                   # same LR pipeline (C tuned on val) on each of the 7 layers
LENGTH_BUCKETS = [(0, 10), (11, 20), (21, 30), (31, None)]   # sub-word tokens, excl. [CLS]/[SEP]
NEGATION_WORDS = ["not", "no", "never", "but"]                # plus any token containing "n't"
# The dataset has apostrophes stripped ("didnt"), so these forms are counted as well:
NEGATION_CONTRACTIONS = ["dont", "didnt", "doesnt", "cant", "couldnt", "wont", "wouldnt", "isnt",
                         "wasnt", "arent", "werent", "shouldnt", "havent", "hasnt", "hadnt", "aint"]

# --- TF-IDF + logistic regression reference (fixed C, not tuned) ---
RUN_TFIDF_REFERENCE = True
TFIDF_NGRAM_RANGE = (1, 2)
TFIDF_MIN_DF = 2
TFIDF_LOGREG_C = 1.0

# --- Paths and device ---
DATA_DIR = "../dataset"                  # relative to this script
OUTPUT_DIR = "results/baseline"          # relative to this script
RUN_NAME = "frozen_meanpool_lr"          # sub-folder; _2, _3, ... added if it exists
CACHE_DIR = "results/cache"              # feature cache (git-ignored)
DEVICE = "auto"                          # "auto" -> mps / cuda / cpu

CONFIG = {k: v for k, v in dict(globals()).items() if k.isupper()}


# =============================================================================
# 1. Imports
# =============================================================================
import hashlib
import json
import os
import re
import time
import warnings
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
import statsmodels.api as sm
from scipy.stats import chi2_contingency
from transformers import AutoModel, AutoTokenizer

import common
from common import LABELS, NUM_LABELS, compute_metrics, plt

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_PATH = (SCRIPT_DIR / DATA_DIR).resolve()
CACHE_PATH = (SCRIPT_DIR / CACHE_DIR).resolve()


def bootstrap_ci(y_true, y_pred):
    return common.bootstrap_macro_f1_ci(y_true, y_pred, BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED)


# =============================================================================
# 2. Tokenisation statistics
# =============================================================================
def token_lengths(texts, tokenizer):
    """Untruncated sub-word length of each text, including [CLS] and [SEP]."""
    enc = tokenizer(list(texts), add_special_tokens=True, truncation=False)
    return np.array([len(ids) for ids in enc["input_ids"]])


# =============================================================================
# 3. Frozen encoder and feature extraction (+ cache)
# =============================================================================
def load_frozen_encoder(device):
    """Pre-trained encoder with every parameter frozen (NUM_TRAINABLE_LAYERS = 0)."""
    model = AutoModel.from_pretrained(MODEL_NAME).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    assert not any(p.requires_grad for p in model.parameters())
    return model


class PeakMemory:
    """Peak device memory during extraction. CUDA has a native peak counter; MPS does not,
    so the current allocation is sampled after every batch (a close lower bound)."""

    def __init__(self, device):
        self.device, self.peak = device, 0
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

    def sample(self):
        if self.device.type == "mps":
            self.peak = max(self.peak, torch.mps.current_allocated_memory())
        elif self.device.type == "cuda":
            self.peak = torch.cuda.max_memory_allocated(self.device)

    @property
    def mb(self):
        return round(self.peak / 2**20, 1) if self.device.type in ("mps", "cuda") else None


@torch.no_grad()
def run_encoder(texts, tokenizer, model, device, memory=None):
    """Yield (batch_indices, hidden_states [B, 7, T, H], attention_mask [B, T]) per batch.

    Texts are processed in length-sorted order so dynamic padding (to the longest text in the
    batch) wastes little compute; batch_indices map each row back to its original position.
    This generator is the single place the encoder is run: other consumers (e.g. caching
    token-level last-layer outputs in fp16 for the proposed model) can be added next to
    mean_pool_all_layers without touching it."""
    texts = list(texts)
    order = np.argsort([len(t) for t in texts], kind="stable")
    for start in range(0, len(texts), EXTRACT_BATCH_SIZE):
        idx = order[start:start + EXTRACT_BATCH_SIZE]
        enc = tokenizer([texts[i] for i in idx], padding=True, truncation=True,
                        max_length=MAX_LENGTH, return_tensors="pt").to(device)
        out = model(**enc, output_hidden_states=True)
        hidden = torch.stack(out.hidden_states, dim=1)   # [B, 7, T, H]
        if memory is not None:
            memory.sample()
        yield idx, hidden, enc["attention_mask"]


def mean_pool_all_layers(texts, tokenizer, model, device, memory=None):
    """Masked mean pooling of every hidden state: returns float32 array [N, 7, H]."""
    feats = None
    for idx, hidden, mask in run_encoder(texts, tokenizer, model, device, memory):
        m = mask[:, None, :, None].to(hidden.dtype)        # [B, 1, T, 1]; 0 on padding
        pooled = (hidden * m).sum(dim=2) / m.sum(dim=2)    # [B, 7, H]
        pooled = pooled.float().cpu().numpy()
        if feats is None:
            feats = np.empty((len(texts),) + pooled.shape[1:], dtype=np.float32)
        feats[idx] = pooled
    return feats


def cache_key(split, texts, kind):
    """Cache file stem; the hash covers model, max length and the exact texts, so changing the
    leakage filter or MAX_LENGTH creates a new cache instead of silently reusing a stale one."""
    h = hashlib.sha1("\n".join([MODEL_NAME, str(MAX_LENGTH), kind, *texts]).encode()).hexdigest()[:10]
    return CACHE_PATH / f"{split}_{kind}_{h}"


def get_features(split, texts, tokenizer, model, device):
    """Mean-pooled features [N, 7, 768] for a split, loaded from cache if present.
    Returns (features, extraction stats); stats are saved with the cache so the compute report
    is complete even when extraction did not run in this session."""
    stem = cache_key(split, list(texts), "meanpool_all_layers")
    npy, meta = stem.with_suffix(".npy"), stem.with_suffix(".json")
    if npy.exists() and meta.exists():
        print(f"  {split}: loaded cached features {npy.name}")
        return np.load(npy), {**json.loads(meta.read_text()), "from_cache": True}

    memory = PeakMemory(device)
    t0 = time.time()
    feats = mean_pool_all_layers(texts, tokenizer, model, device, memory)
    stats = {"extract_time_s": round(time.time() - t0, 1), "peak_memory_mb": memory.mb,
             "device": str(device), "shape": list(feats.shape)}
    CACHE_PATH.mkdir(parents=True, exist_ok=True)
    np.save(npy, feats)
    meta.write_text(json.dumps(stats, indent=2))
    print(f"  {split}: extracted {feats.shape} in {stats['extract_time_s']}s -> {npy.name}")
    return feats, {**stats, "from_cache": False}


# =============================================================================
# 4. Logistic regression with C tuned on validation
# =============================================================================
def make_logreg(C, scaling="standard", max_iter=LOGREG_MAX_ITER):
    """Optional feature scaling (fit on the training data only, inside the pipeline) +
    multinomial L2-regularised logistic regression."""
    steps = {"standard": [StandardScaler()], "l2": [Normalizer(norm="l2")], "none": []}[scaling]
    return make_pipeline(
        *steps,
        LogisticRegression(C=C, multi_class="multinomial", solver="lbfgs",
                           max_iter=max_iter, random_state=LOGREG_RANDOM_STATE),
    )


def fit_one(X_train, y_train, X_val, y_val, C, scaling, label=""):
    """Fit one config on train and score it on val. If lbfgs does not converge, refit once
    with LOGREG_RETRY_MAX_ITER so an under-trained model never wins (or loses) the search."""
    def fit(max_iter):
        model = make_logreg(C, scaling, max_iter)
        t0 = time.time()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(X_train, y_train)
        ok = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
        return model, time.time() - t0, ok

    model, fit_time, converged = fit(LOGREG_MAX_ITER)
    retried = False
    if not converged:
        model, fit_time, converged = fit(LOGREG_RETRY_MAX_ITER)
        retried = True
    pred = model.predict(X_val)
    f1 = float(f1_score(y_val, pred, average="macro"))
    rec = {"scaling": scaling, "C": float(C), "val_macro_f1": f1, "fit_time_s": round(fit_time, 2),
           "n_iter": int(model[-1].n_iter_[0]), "converged": converged, "retried": retried}
    print(f"  {label}{scaling:<8} C={C:<8g} val macro-F1 {f1:.4f}  ({fit_time:.1f}s, {rec['n_iter']} iter"
          f"{', retried' if retried else ''}{'' if converged else ', NOT converged'})")
    return model, pred, rec


def search_C(X_train, y_train, X_val, y_val, scaling="standard", fine=True, label=""):
    """C search for one scaling, on val macro-F1:
    1. coarse grid C_GRID;
    2. while the best C sits on a grid edge, extend that edge by x10 (max MAX_EDGE_EXTENSIONS);
    3. if fine, try best C x FINE_C_FACTORS.
    The winning model is already fitted on the full training set (that is the refit).
    Returns (best model, best val predictions, best record, all records)."""
    tried, best = {}, None

    def run(C):
        nonlocal best
        C = float(f"{C:.6g}")
        if C in tried:
            return
        model, pred, rec = fit_one(X_train, y_train, X_val, y_val, C, scaling, label)
        tried[C] = rec
        if best is None or rec["val_macro_f1"] > best[2]["val_macro_f1"]:
            best = (model, pred, rec)

    for C in C_GRID:
        run(C)
    for _ in range(MAX_EDGE_EXTENSIONS):
        lo, hi, c = min(tried), max(tried), best[2]["C"]
        if c == lo:
            run(lo / 10)
        elif c == hi:
            run(hi * 10)
        else:
            break
    if fine:
        c = best[2]["C"]
        for f in FINE_C_FACTORS:
            run(c * f)
    records = sorted(tried.values(), key=lambda r: r["C"])
    return best[0], best[1], best[2], records


# =============================================================================
# 5. Diagnostics
# =============================================================================
def per_class_table(y_train, y_eval, y_pred):
    """Per-class precision / recall / F1 with class counts (shows the imbalance)."""
    p, r, f, support = precision_recall_fscore_support(
        y_eval, y_pred, labels=range(NUM_LABELS), zero_division=0)
    train_counts = np.bincount(y_train, minlength=NUM_LABELS)
    return pd.DataFrame({
        "class": LABELS, "train_count": train_counts,
        "train_share": np.round(train_counts / train_counts.sum(), 4),
        "eval_count": support, "precision": p.round(4), "recall": r.round(4), "f1": f.round(4)})


def length_bucket_table(content_lengths, y_true, y_pred):
    """Macro-F1 by tweet length (sub-word tokens excluding [CLS]/[SEP]). Long tweets average
    more tokens into one vector, so a drop here hints at mean-pooling dilution.
    Macro-F1 per bucket averages over the classes present in that bucket."""
    rows = []
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    for lo, hi in LENGTH_BUCKETS:
        sel = (content_lengths >= lo) & (content_lengths <= (hi if hi is not None else np.inf))
        name = f"<={hi}" if lo == 0 else (f">{lo - 1}" if hi is None else f"{lo}-{hi}")
        if sel.sum() == 0:
            rows.append({"bucket": name, "n": 0, "macro_f1": None, "accuracy": None})
            continue
        present = np.unique(y_true[sel])
        lo_ci, hi_ci = common.bootstrap_macro_f1_ci(y_true[sel], y_pred[sel], BOOTSTRAP_SAMPLES,
                                                    BOOTSTRAP_SEED, labels=present)
        rows.append({"bucket": name, "n": int(sel.sum()),
                     "macro_f1": round(float(f1_score(y_true[sel], y_pred[sel], labels=present,
                                                      average="macro", zero_division=0)), 4),
                     "ci_low": round(lo_ci, 4), "ci_high": round(hi_ci, 4),
                     "accuracy": round(float((y_true[sel] == y_pred[sel]).mean()), 4)})
    return pd.DataFrame(rows)


def layer_probe(feats_train, y_train, feats_val, y_val, scaling):
    """Same LR pipeline as the tuned baseline (its scaling; C searched on the coarse grid with
    edge extension) on each cached hidden state."""
    rows = []
    for layer in range(feats_train.shape[1]):
        _, _, best, _ = search_C(feats_train[:, layer], y_train, feats_val[:, layer], y_val,
                                 scaling=scaling, fine=False, label=f"layer {layer}: ")
        rows.append({"layer": layer, "name": "embeddings" if layer == 0 else f"layer {layer}",
                     "scaling": scaling, "best_C": best["C"],
                     "val_macro_f1": round(best["val_macro_f1"], 4)})
    return pd.DataFrame(rows)


def logit_effects(correct, predictors):
    """Logistic regression of P(correct) on the given predictors (dict name -> array).
    Returns odds ratio, its 95% CI and p-value per predictor (OR < 1 = more errors)."""
    X = sm.add_constant(pd.DataFrame(predictors).astype(float))
    fit = sm.Logit(np.asarray(correct, dtype=float), X).fit(disp=0)
    ci = np.exp(fit.conf_int())
    return {name: {"coef": round(float(fit.params[name]), 4),
                   "odds_ratio": round(float(np.exp(fit.params[name])), 4),
                   "or_95ci": [round(float(ci.loc[name, 0]), 4), round(float(ci.loc[name, 1]), 4)],
                   "p_value": float(fit.pvalues[name])}
            for name in predictors}


def stats_tests(texts, content_lengths, y_true, y_pred):
    """Significance tests for the two failure hypotheses (on the tuned baseline, val only).
    Length: logistic regression correct ~ log(length) (trend over the bucket table).
    Negation: chi-square on the 2x2 (negation x correct) table, then
              correct ~ negation + log(length), because long tweets contain negation words more
              often, so the raw effect is partly a length effect."""
    correct = (np.asarray(y_true) == np.asarray(y_pred)).astype(int)
    log_len = np.log(np.maximum(content_lengths, 1))
    out = {"length_trend": logit_effects(correct, {"log_length": log_len})}
    for name, pat in [("spec_words", _NEG_SPEC), ("with_apostrophe_free_contractions", _NEG_EXT)]:
        neg = np.array([bool(pat.search(t)) for t in texts]).astype(int)
        table = pd.crosstab(neg, correct).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
        chi2, p, _, _ = chi2_contingency(table.values)
        out[f"negation_{name}"] = {
            "error_rate_with_negation_pct": round(100 * float(1 - correct[neg == 1].mean()), 1),
            "error_rate_without_negation_pct": round(100 * float(1 - correct[neg == 0].mean()), 1),
            "n_with_negation": int(neg.sum()), "n_without_negation": int((1 - neg).sum()),
            "chi2": round(float(chi2), 3), "chi2_p_value": float(p),
            "logit_negation_plus_length": logit_effects(correct, {"negation": neg, "log_length": log_len}),
        }
    return out


def plot_layer_probe(df, path):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(df["layer"], df["val_macro_f1"], "-o")
    ax.set_xticks(df["layer"], ["emb"] + [str(i) for i in df["layer"][1:]])
    ax.set_xlabel("Hidden state (0 = embedding output)")
    ax.set_ylabel("Validation macro-F1")
    ax.set_title(f"Layer probe: frozen {MODEL_NAME}, mean pooling + LR")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_length_buckets(df, path, split):
    fig, ax = plt.subplots(figsize=(6, 4))
    f1 = df["macro_f1"].fillna(0).values
    err = np.vstack([f1 - df["ci_low"].fillna(0).values, df["ci_high"].fillna(0).values - f1])
    ax.bar(df["bucket"], f1, yerr=err, capsize=4)
    for i, (hi, n) in enumerate(zip(df["ci_high"].fillna(0), df["n"])):
        ax.text(i, hi + 0.015, f"n={n}", ha="center", fontsize=9)
    ax.set_xlabel("Tweet length (sub-word tokens)")
    ax.set_ylabel(f"{split} macro-F1")
    ax.set_ylim(0, 1.05)
    ax.set_title("Macro-F1 by tweet length (95% bootstrap CI)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


_NEG_SPEC = re.compile(r"\b(?:" + "|".join(NEGATION_WORDS) + r")\b|n't", re.IGNORECASE)
_NEG_EXT = re.compile(r"\b(?:" + "|".join(NEGATION_WORDS + NEGATION_CONTRACTIONS) + r")\b|n't",
                      re.IGNORECASE)


def negation_stats(all_texts, error_texts):
    """How many misclassified texts contain a negation / contrast word, compared with the
    base rate in the whole evaluation split (a higher rate among errors = a real weakness)."""
    def count(pattern, texts):
        return int(sum(bool(pattern.search(t)) for t in texts))
    out = {}
    for name, pat in [("spec_words", _NEG_SPEC), ("with_apostrophe_free_contractions", _NEG_EXT)]:
        n_err, n_all = count(pat, error_texts), count(pat, all_texts)
        out[name] = {"errors_with_negation": n_err, "n_errors": len(error_texts),
                     "error_rate_pct": round(100 * n_err / max(len(error_texts), 1), 1),
                     "eval_with_negation": n_all, "n_eval": len(all_texts),
                     "base_rate_pct": round(100 * n_all / max(len(all_texts), 1), 1)}
    return out


# =============================================================================
# 6. TF-IDF + logistic regression reference (fixed C)
# =============================================================================
def run_tfidf_reference(train_df, val_df, test_df):
    print("\n=== TF-IDF + logistic regression reference (C fixed) ===")
    t0 = time.time()
    vec = TfidfVectorizer(ngram_range=TFIDF_NGRAM_RANGE, min_df=TFIDF_MIN_DF, sublinear_tf=True)
    X_train = vec.fit_transform(train_df["text"])
    clf = LogisticRegression(C=TFIDF_LOGREG_C, max_iter=LOGREG_MAX_ITER)
    clf.fit(X_train, train_df["label"])
    train_time = time.time() - t0
    val_pred = clf.predict(vec.transform(val_df["text"]))
    res = {"train_time_s": round(train_time, 2), "n_features": int(X_train.shape[1]),
           "n_parameters": int(clf.coef_.size + clf.intercept_.size),
           "val": compute_metrics(val_df["label"], val_pred),
           "val_macro_f1_95ci": bootstrap_ci(val_df["label"], val_pred)}
    if EVALUATE_ON_TEST:
        test_pred = clf.predict(vec.transform(test_df["text"]))
        res["test"] = compute_metrics(test_df["label"], test_pred)
        res["test_macro_f1_95ci"] = bootstrap_ci(test_df["label"], test_pred)
    print(f"  val macro-F1 {res['val']['macro_f1']:.4f}  accuracy {res['val']['accuracy']:.4f}")
    return res


# =============================================================================
# 7. Evaluation of the baseline on one split (val, or test in the final run)
# =============================================================================
def evaluate_split(split, df, y_pred, content_len, y_train, out_dir):
    """Metrics, bootstrap CI and all per-split diagnostics; writes CSV/PNG files."""
    y = df["label"].values
    metrics = compute_metrics(y, y_pred)
    metrics["macro_f1_95ci"] = bootstrap_ci(y, y_pred)

    common.plot_confusion(y, y_pred, f"Frozen {MODEL_NAME} + mean pool + LR ({split})",
                          out_dir / f"confusion_matrix_{split}.png")
    pc = per_class_table(y_train, y, y_pred)
    pc.to_csv(out_dir / f"per_class_{split}.csv", index=False)
    lb = length_bucket_table(content_len, y, y_pred)
    lb.to_csv(out_dir / f"length_buckets_{split}.csv", index=False)
    plot_length_buckets(lb, out_dir / f"length_buckets_{split}.png", split)
    errors = common.save_errors(df, y_pred, out_dir / f"errors_{split}.csv")
    neg = negation_stats(df["text"].tolist(), errors["text"].tolist())
    result = {"metrics": metrics, "per_class": pc.to_dict(orient="records"),
              "length_buckets": lb.to_dict(orient="records"), "negation": neg,
              "n_errors": len(errors)}
    if split == "val":   # hypothesis tests are part of model development -> validation only
        result["stats_tests"] = stats_tests(df["text"].tolist(), content_len, y, y_pred)
        with open(out_dir / "stats_tests_val.json", "w") as f:
            json.dump(result["stats_tests"], f, indent=2)
    return result


# =============================================================================
# 8. Main
# =============================================================================
def main():
    out_dir = common.unique_dir((SCRIPT_DIR / OUTPUT_DIR / RUN_NAME).resolve())
    out_dir.mkdir(parents=True)
    device = common.get_device(DEVICE)
    versions = common.library_versions()
    print("Device:", device)
    print("Versions:", versions)

    # --- data (leakage filter first) ---
    train_df, val_df, test_df = common.load_splits(DATA_PATH, REMOVE_SPLIT_OVERLAP)
    print(f"Sizes: train {len(train_df)}, val {len(val_df)}, test {len(test_df)}")
    splits = {"train": train_df, "val": val_df}
    if EVALUATE_ON_TEST:
        splits["test"] = test_df
    report = {"config": CONFIG, "versions": versions, "device": str(device),
              "data_sizes": {"train": len(train_df), "val": len(val_df), "test": len(test_df)}}

    # --- tokenisation statistics ---
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    lengths = {s: token_lengths(df["text"], tokenizer) for s, df in splits.items()}
    report["truncation_pct"] = {}
    for s, L in lengths.items():
        pct = 100 * float((L > MAX_LENGTH).mean())
        report["truncation_pct"][s] = round(pct, 3)
        print(f"  {s}: {pct:.2f}% of tweets truncated at {MAX_LENGTH} tokens "
              f"(max length {L.max()}, mean {L.mean():.1f})")

    # --- references ---
    if RUN_TFIDF_REFERENCE:
        report["tfidf_reference"] = run_tfidf_reference(train_df, val_df, test_df)

    # --- frozen feature extraction (cached) ---
    print(f"\n=== Feature extraction: frozen {MODEL_NAME}, masked mean pooling, all layers ===")
    encoder = load_frozen_encoder(device)
    n_encoder = sum(p.numel() for p in encoder.parameters())
    feats, extract_stats = {}, {}
    for s, df in splits.items():
        feats[s], extract_stats[s] = get_features(s, df["text"].tolist(), tokenizer, encoder, device)
    del encoder
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()

    # --- baseline: LR on the last layer; scaling x C tuned on val macro-F1 ---
    print(f"\n=== Baseline: LR on hidden state {BASELINE_LAYER} (scaling x C tuned on val macro-F1) ===")
    y_train, y_val = train_df["label"].values, val_df["label"].values
    X = {s: f[:, BASELINE_LAYER] for s, f in feats.items()}
    t0 = time.time()
    per_scaling, all_records = {}, []
    for scaling in SCALINGS:
        model, pred, best_rec, recs = search_C(X["train"], y_train, X["val"], y_val, scaling)
        per_scaling[scaling] = (model, pred, best_rec)
        all_records += recs
        print(f"  -> best for {scaling}: C={best_rec['C']:g}  val macro-F1 {best_rec['val_macro_f1']:.4f}")
    tuning_time = time.time() - t0
    best_scaling = max(per_scaling, key=lambda s: per_scaling[s][2]["val_macro_f1"])
    clf, best_val_pred, best_rec = per_scaling[best_scaling]
    best_C, best_fit_time = best_rec["C"], best_rec["fit_time_s"]
    lr = clf[-1]
    n_trainable = int(lr.coef_.size + lr.intercept_.size)
    print(f"  selected: scaling={best_scaling}, C={best_C:g} (val macro-F1 {best_rec['val_macro_f1']:.4f})")
    pd.DataFrame(all_records).to_csv(out_dir / "c_search.csv", index=False)

    # Is the selected config really better? Paired bootstrap on val against the best config of
    # every other scaling and against the previous baseline config (DEFAULT_SCALING, DEFAULT_C).
    _, default_pred, _ = fit_one(X["train"], y_train, X["val"], y_val,
                                           DEFAULT_C, DEFAULT_SCALING, "previous config: ")
    others = {f"best_{s}": per_scaling[s][1] for s in SCALINGS if s != best_scaling}
    others[f"previous_{DEFAULT_SCALING}_C{DEFAULT_C:g}"] = default_pred
    comparisons = {name: common.paired_bootstrap_diff(y_val, best_val_pred, p,
                                                      BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED)
                   for name, p in others.items()}
    report["baseline"] = {"selected": {"scaling": best_scaling, "C": best_C},
                          "best_per_scaling": {s: v[2] for s, v in per_scaling.items()},
                          "c_search": all_records,
                          "paired_comparisons_val": comparisons}

    # --- evaluation + diagnostics ---
    for s in [k for k in splits if k != "train"]:
        df = splits[s]
        res = evaluate_split(s, df, clf.predict(X[s]), lengths[s] - 2, y_train, out_dir)
        report["baseline"][s] = res

    if RUN_LAYER_PROBE:
        print("\n=== Layer probe (validation) ===")
        probe = layer_probe(feats["train"], y_train, feats["val"], y_val, best_scaling)
        probe.to_csv(out_dir / "layer_probe_val.csv", index=False)
        plot_layer_probe(probe, out_dir / "layer_probe_val.png")
        report["layer_probe_val"] = probe.to_dict(orient="records")

    # --- compute report ---
    report["compute"] = {
        "hardware": {"device": str(device), "processor": versions["processor"],
                     "platform": versions["platform"]},
        "encoder_parameters_frozen": int(n_encoder),
        "trainable_parameters": n_trainable,
        "trainable_parameters_formula": f"{lr.coef_.shape[1]}*{NUM_LABELS} + {NUM_LABELS}",
        "feature_extraction": extract_stats,
        "feature_extraction_time_s_total": round(sum(v["extract_time_s"] for v in extract_stats.values()), 1),
        "peak_device_memory_mb": max((v["peak_memory_mb"] or 0) for v in extract_stats.values()) or None,
        "lr_train_time_s_best_C": best_fit_time,
        "lr_tuning_time_s_all_C": round(tuning_time, 1),
    }

    # --- save ---
    with open(out_dir / "results.json", "w") as f:
        json.dump(report, f, indent=2, default=str)
    rows = []
    if RUN_TFIDF_REFERENCE:
        for s in ("val", "test"):
            if s in report["tfidf_reference"]:
                m = report["tfidf_reference"][s]
                rows.append({"model": "TF-IDF + LR (C=1)", "split": s, "macro_f1": m["macro_f1"],
                             "ci_low": report["tfidf_reference"][f"{s}_macro_f1_95ci"][0],
                             "ci_high": report["tfidf_reference"][f"{s}_macro_f1_95ci"][1],
                             "accuracy": m["accuracy"], **m["per_class_f1"]})
    for s in ("val", "test"):
        if s in report["baseline"]:
            m = report["baseline"][s]["metrics"]
            rows.append({"model": f"Frozen DistilBERT + mean + LR ({best_scaling}, C={best_C:g})", "split": s,
                         "macro_f1": m["macro_f1"], "ci_low": m["macro_f1_95ci"][0],
                         "ci_high": m["macro_f1_95ci"][1], "accuracy": m["accuracy"],
                         **m["per_class_f1"]})
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "summary.csv", index=False)

    # --- console summary ---
    print("\n=== Summary ===")
    with pd.option_context("display.width", 200, "display.precision", 4):
        print(summary.to_string(index=False))
    for s in [k for k in splits if k != "train"]:
        print(f"\nLength buckets ({s}):")
        print(pd.DataFrame(report["baseline"][s]["length_buckets"]).to_string(index=False))
        neg = report["baseline"][s]["negation"]["with_apostrophe_free_contractions"]
        print(f"Negation/contrast words: {neg['error_rate_pct']}% of {s} errors "
              f"vs {neg['base_rate_pct']}% of all {s} texts")
        st = report["baseline"][s].get("stats_tests")
        if st:
            lt = st["length_trend"]["log_length"]
            print(f"Length trend: OR per log-token {lt['odds_ratio']:.3f} {lt['or_95ci']}, p={lt['p_value']:.2g}")
            for k in ("negation_spec_words", "negation_with_apostrophe_free_contractions"):
                t = st[k]
                adj = t["logit_negation_plus_length"]["negation"]
                print(f"{k}: error {t['error_rate_with_negation_pct']}% vs "
                      f"{t['error_rate_without_negation_pct']}%  chi2 p={t['chi2_p_value']:.2g} | "
                      f"length-adjusted OR {adj['odds_ratio']:.3f} {adj['or_95ci']}, p={adj['p_value']:.2g}")
    print("\nPaired bootstrap (selected minus other, val macro-F1):")
    for name, c in report["baseline"]["paired_comparisons_val"].items():
        print(f"  vs {name:<24} diff {c['diff']:+.4f}  95% CI [{c['ci'][0]:+.4f}, {c['ci'][1]:+.4f}]  "
              f"p(not better)={c['p_a_not_better']:.3f}")
    if RUN_LAYER_PROBE:
        print("\nLayer probe (val macro-F1):",
              "  ".join(f"{r['name']}: {r['val_macro_f1']:.3f}" for r in report["layer_probe_val"]))
    c = report["compute"]
    print(f"\nCompute: {c['trainable_parameters']:,} trainable params ({c['trainable_parameters_formula']}), "
          f"{c['encoder_parameters_frozen']:,} frozen encoder params | extraction "
          f"{c['feature_extraction_time_s_total']}s, LR fit {c['lr_train_time_s_best_C']}s | "
          f"peak memory {c['peak_device_memory_mb']} MB | {device} ({c['hardware']['processor']})")
    print(f"Saved results to {out_dir}")


if __name__ == "__main__":
    main()
