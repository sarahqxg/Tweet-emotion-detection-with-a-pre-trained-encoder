"""
Baseline: partially frozen fine-tuning of a pre-trained encoder for tweet emotion classification.

Dataset: dair-ai/emotion (6 labels: sadness, joy, love, anger, fear, surprise).
Recipe : pre-trained encoder + linear classification head, plain cross-entropy loss,
         AdamW with linear warm-up/decay, trained for a fixed number of epochs.
         Compute-efficient setting: embeddings and lower Transformer layers are frozen, only the
         top NUM_TRAINABLE_LAYERS layers + head are trained (~22% of parameters for 2 layers).
         Full fine-tuning (PARTIAL_FREEZE=False) is kept as an upper-bound reference.
         The best epoch is selected on validation macro-F1 (test is never used for selection).
Repeats: the whole run is repeated over several random seeds; results are reported as mean ± std.
Extra  : an optional TF-IDF + logistic regression reference, to show what the encoder adds.

Run from the project root:
    ~/anaconda3/bin/python code/baseline.py
Outputs go to code/results/baseline/ (results.json, confusion matrix, misclassified examples).
"""

# =============================================================================
# 0. Hyperparameters and settings  (all tunable values live here)
# =============================================================================

# --- Encoder model ---
MODEL_NAME = "distilbert-base-uncased"   # pre-trained encoder from the Hugging Face Hub
MAX_LENGTH = 64                          # max sub-word tokens; EDA: 99th pct = 52 words

# --- Partial freezing (which encoder parts are trained) ---
PARTIAL_FREEZE = True                   # False -> full fine-tuning (all 67M params trained)
                                         # True  -> freeze embeddings + lower layers, train only the top ones
NUM_TRAINABLE_LAYERS = 2                 # used when PARTIAL_FREEZE=True: top Transformer layers left trainable
                                         # (DistilBERT has 6; 2 -> layers 5-6 + head, 0 -> head only)

# --- Optimisation ---
BATCH_SIZE = 32                          # training batch size
EVAL_BATCH_SIZE = 128                    # batch size for validation / test prediction
LEARNING_RATE = 5e-5                     # standard fine-tuning LR for BERT-style encoders
WEIGHT_DECAY = 0.01                      # AdamW weight decay (not applied to bias / LayerNorm)
NUM_EPOCHS = 5                           # fixed epoch budget; best epoch picked on validation
#NUM_EPOCHS = 1
WARMUP_RATIO = 0.1                       # fraction of total steps used for linear LR warm-up
MAX_GRAD_NORM = 1.0                      # gradient clipping threshold

# --- Repeated runs (uncertainty) ---
SEEDS = [42, 43, 44]                     # one full training run per seed
#SEEDS = [42]                             # single run with fixed seed
BOOTSTRAP_SAMPLES = 1000                 # resamples for the 95% CI on macro-F1
BOOTSTRAP_SEED = 0                       # seed for the bootstrap resampling

# --- Data handling ---
REMOVE_SPLIT_OVERLAP = True              # drop val/test texts that also appear in earlier splits (leakage)
EVALUATE_ON_TEST = False                 # keep False during development; set True only for the final run

# --- TF-IDF + logistic regression reference ---
RUN_TFIDF_REFERENCE = True
TFIDF_NGRAM_RANGE = (1, 2)               # unigrams + bigrams
TFIDF_MIN_DF = 2                         # ignore terms seen in fewer than 2 training texts
LOGREG_C = 1.0                           # inverse regularisation strength
LOGREG_MAX_ITER = 2000

# --- Paths, device and logging ---
DATA_DIR = "../dataset"                  # relative to this script
OUTPUT_DIR = "results/baseline"          # relative to this script; each run gets its own sub-folder
RUN_NAME = ""                            # sub-folder name, e.g. "full_3seeds_3epochs";
                                         # "" -> auto name from settings, e.g. "3seeds_3epochs"
DEVICE = "auto"                          # "auto" -> mps / cuda / cpu
LOG_EVERY = 100                          # print training loss every N steps

# --- Overfitting diagnostics ---
TRACK_OVERFITTING = True                 # each epoch: val loss + train metrics in eval mode + learning curves
TRAIN_EVAL_SIZE = 2000                   # stratified train subset scored each epoch (same size as val);
                                         # None -> score the full training set (slower)
TRAIN_EVAL_SEED = 0                      # fixed, so every epoch/seed scores the same train subset

# Snapshot of every setting above, saved with the results for reproducibility
CONFIG = {k: v for k, v in dict(globals()).items() if k.isupper()}


# =============================================================================
# 1. Imports and constants
# =============================================================================
import os
import platform
import random
import sys
import time
import json
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")  # silence tokenizer fork warnings

import numpy as np
import pandas as pd
import sklearn
import torch
import transformers
from torch.utils.data import DataLoader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

import matplotlib
matplotlib.use("Agg")  # write figures to file, no window
import matplotlib.pyplot as plt

LABELS = ["sadness", "joy", "love", "anger", "fear", "surprise"]
NUM_LABELS = len(LABELS)

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_PATH = (SCRIPT_DIR / DATA_DIR).resolve()

def resolve_run_dir():
    """Output folder for this run: OUTPUT_DIR/RUN_NAME. Never overwrites an earlier run:
    if the folder already exists, a suffix _2, _3, ... is added."""
    name = RUN_NAME or f"{len(SEEDS)}seed{'s' if len(SEEDS) > 1 else ''}_{NUM_EPOCHS}epoch{'s' if NUM_EPOCHS > 1 else ''}"
    if not RUN_NAME and PARTIAL_FREEZE:
        name += f"_top{NUM_TRAINABLE_LAYERS}layers"
    if not RUN_NAME:
        name += f"_lr{LEARNING_RATE:g}"
    base = (SCRIPT_DIR / OUTPUT_DIR / name).resolve()
    path, i = base, 2
    while path.exists():
        path = base.with_name(f"{base.name}_{i}")
        i += 1
    return path


OUT_PATH = resolve_run_dir()


# =============================================================================
# 2. Reproducibility and device
# =============================================================================
def set_seed(seed):
    """Seed every random number generator used (Python, NumPy, PyTorch CPU/MPS/CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    """Pick the compute device. Note: MPS (Apple GPU) is not bit-for-bit deterministic,
    which is one more reason to report results over several seeds."""
    if DEVICE != "auto":
        return torch.device(DEVICE)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def library_versions():
    """Library versions recorded alongside the results (reproducibility requirement)."""
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "scikit-learn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }


# =============================================================================
# 3. Data loading and leakage handling
# =============================================================================
def load_splits():
    """Load the provided train/validation/test split.

    The EDA found identical texts shared across splits (5 train∩val, 11 train∩test,
    3 val∩test). With REMOVE_SPLIT_OVERLAP, such texts are removed from the later split
    (val loses texts seen in train; test loses texts seen in train or val), so evaluation
    never scores a sentence the model was trained or selected on."""
    train = pd.read_csv(DATA_PATH / "training.csv")
    val = pd.read_csv(DATA_PATH / "validation.csv")
    test = pd.read_csv(DATA_PATH / "test.csv")

    if REMOVE_SPLIT_OVERLAP:
        seen = set(train["text"])
        n_val = len(val)
        val = val[~val["text"].isin(seen)]
        seen |= set(val["text"])
        n_test = len(test)
        test = test[~test["text"].isin(seen)]
        print(f"Leakage filter: removed {n_val - len(val)} val and {n_test - len(test)} test texts")

    return (train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True))


# =============================================================================
# 4. Tokenisation and DataLoaders
# =============================================================================
def make_loader(df, tokenizer, batch_size, shuffle, seed=0):
    """Build a DataLoader that tokenises each batch on the fly.
    Padding is dynamic (to the longest text in the batch), which is faster than
    padding everything to MAX_LENGTH because tweets are short."""
    data = list(zip(df["text"].tolist(), df["label"].tolist()))

    def collate(batch):
        texts, labels = zip(*batch)
        enc = tokenizer(list(texts), padding=True, truncation=True,
                        max_length=MAX_LENGTH, return_tensors="pt")
        enc["labels"] = torch.tensor(labels, dtype=torch.long)
        return enc

    generator = torch.Generator().manual_seed(seed)  # makes the shuffle order seed-dependent
    return DataLoader(data, batch_size=batch_size, shuffle=shuffle,
                      collate_fn=collate, generator=generator)


# =============================================================================
# 5. Metrics
# =============================================================================
def compute_metrics(y_true, y_pred):
    """Accuracy, macro-F1 (primary metric: weights all six emotions equally despite the
    imbalance) and per-class F1 (to see the minority classes love / surprise)."""
    per_class = f1_score(y_true, y_pred, labels=range(NUM_LABELS), average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "per_class_f1": {name: float(v) for name, v in zip(LABELS, per_class)},
    }


def bootstrap_macro_f1_ci(y_true, y_pred, n=BOOTSTRAP_SAMPLES, seed=BOOTSTRAP_SEED):
    """95% bootstrap confidence interval for macro-F1, resampling evaluation examples.
    This captures uncertainty from the finite evaluation set (seeds capture training noise)."""
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    scores = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        scores.append(f1_score(y_true[idx], y_pred[idx], average="macro", zero_division=0))
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return [float(lo), float(hi)]


def summarise_runs(runs):
    """Mean and sample std of each metric across seeds."""
    def stat(values):
        values = np.asarray(values, dtype=float)
        return {"mean": float(values.mean()),
                "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0}

    return {
        "accuracy": stat([r["accuracy"] for r in runs]),
        "macro_f1": stat([r["macro_f1"] for r in runs]),
        "per_class_f1": {c: stat([r["per_class_f1"][c] for r in runs]) for c in LABELS},
    }


# =============================================================================
# 6. Reference model: TF-IDF + logistic regression
# =============================================================================
def run_tfidf_reference(train_df, val_df, test_df):
    """Classical bag-of-words reference. The solver is deterministic, so a single run is
    enough; its uncertainty is reported with the bootstrap CI instead of seed std."""
    print("\n=== TF-IDF + logistic regression reference ===")
    t0 = time.time()
    vectorizer = TfidfVectorizer(ngram_range=TFIDF_NGRAM_RANGE, min_df=TFIDF_MIN_DF, sublinear_tf=True)
    X_train = vectorizer.fit_transform(train_df["text"])  # fitted on training data only
    clf = LogisticRegression(C=LOGREG_C, max_iter=LOGREG_MAX_ITER)
    clf.fit(X_train, train_df["label"])
    train_time = time.time() - t0

    val_pred = clf.predict(vectorizer.transform(val_df["text"]))
    result = {
        "train_time_s": round(train_time, 2),
        "n_features": int(X_train.shape[1]),
        "n_parameters": int(clf.coef_.size + clf.intercept_.size),
        "val": compute_metrics(val_df["label"], val_pred),
        "val_macro_f1_95ci": bootstrap_macro_f1_ci(val_df["label"], val_pred),
    }
    if EVALUATE_ON_TEST:
        test_pred = clf.predict(vectorizer.transform(test_df["text"]))
        result["test"] = compute_metrics(test_df["label"], test_pred)
        result["test_macro_f1_95ci"] = bootstrap_macro_f1_ci(test_df["label"], test_pred)

    print(f"val macro-F1 {result['val']['macro_f1']:.4f}  accuracy {result['val']['accuracy']:.4f}  "
          f"({train_time:.1f}s)")
    return result


# =============================================================================
# 7. Encoder fine-tuning and evaluation
# =============================================================================
@torch.no_grad()
def evaluate(model, loader, device):
    """Score a loader in eval mode (dropout off). Returns (predicted label ids, mean loss).
    The loss is always plain unweighted cross-entropy, even if training later uses a
    modified loss, so loss curves stay comparable across experiments."""
    model.eval()
    eval_loss_fn = torch.nn.CrossEntropyLoss(reduction="sum")
    preds, total_loss, n = [], 0.0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        labels = batch.pop("labels")
        logits = model(**batch).logits
        total_loss += eval_loss_fn(logits, labels).item()
        n += labels.size(0)
        preds.append(logits.argmax(dim=-1).cpu())
    return torch.cat(preds).numpy(), total_loss / n


def predict(model, loader, device):
    """Return predicted label ids for every example in the loader."""
    return evaluate(model, loader, device)[0]


def train_eval_subset(train_df):
    """Fixed, stratified subset of the training data, scored each epoch in eval mode so that
    train and validation metrics are measured the same way (the overfitting gap)."""
    if TRAIN_EVAL_SIZE is None or TRAIN_EVAL_SIZE >= len(train_df):
        return train_df
    frac = TRAIN_EVAL_SIZE / len(train_df)
    return (train_df.groupby("label", group_keys=False)
            .apply(lambda g: g.sample(frac=frac, random_state=TRAIN_EVAL_SEED))
            .reset_index(drop=True))


def apply_partial_freeze(model):
    """Freeze the embeddings and the lower Transformer layers so only the top
    NUM_TRAINABLE_LAYERS layers and the classification head are updated.
    Lower layers hold general language knowledge from pre-training; the top layers are
    the most task-specific, so they are the ones worth adapting to emotions."""
    base = model.base_model                       # the encoder without the classification head
    layers = (base.transformer.layer if hasattr(base, "transformer")   # DistilBERT
              else base.encoder.layer)                                 # BERT / RoBERTa
    n_layers = len(layers)
    if not 0 <= NUM_TRAINABLE_LAYERS <= n_layers:
        raise ValueError(f"NUM_TRAINABLE_LAYERS must be between 0 and {n_layers}")

    for p in base.embeddings.parameters():
        p.requires_grad = False
    for layer in layers[: n_layers - NUM_TRAINABLE_LAYERS]:
        for p in layer.parameters():
            p.requires_grad = False
    n_frozen = n_layers - NUM_TRAINABLE_LAYERS
    frozen = "embeddings" + (f" + layers 1-{n_frozen}" if n_frozen else "")
    print(f"  partial freeze: {frozen} frozen, top {NUM_TRAINABLE_LAYERS} layer(s) + head trained")


def build_optimizer(model, num_training_steps):
    """AdamW (no weight decay on bias / LayerNorm, the usual BERT recipe) with a
    linear warm-up followed by linear decay to zero. Frozen parameters are left out,
    which also saves the optimizer memory they would otherwise need."""
    no_decay = ("bias", "LayerNorm.weight")
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    groups = [
        {"params": [p for n, p in trainable if not any(nd in n for nd in no_decay)],
         "weight_decay": WEIGHT_DECAY},
        {"params": [p for n, p in trainable if any(nd in n for nd in no_decay)],
         "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(groups, lr=LEARNING_RATE)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(WARMUP_RATIO * num_training_steps), num_training_steps)
    return optimizer, scheduler


def train_one_seed(seed, train_df, val_df, test_df, tokenizer, device):
    """Fine-tune a fresh copy of the pre-trained encoder with one seed.
    Returns the metrics dict plus validation (and optionally test) predictions."""
    print(f"\n=== Encoder run, seed {seed} ===")
    set_seed(seed)  # also fixes the random initialisation of the classification head

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=NUM_LABELS,
        id2label=dict(enumerate(LABELS)), label2id={l: i for i, l in enumerate(LABELS)},
    ).to(device)
    if PARTIAL_FREEZE:
        apply_partial_freeze(model)
    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  parameters: {n_params:,} total, {n_trainable:,} trainable ({n_trainable / n_params:.1%})")

    train_loader = make_loader(train_df, tokenizer, BATCH_SIZE, shuffle=True, seed=seed)
    val_loader = make_loader(val_df, tokenizer, EVAL_BATCH_SIZE, shuffle=False)
    if TRACK_OVERFITTING:
        train_eval_df = train_eval_subset(train_df)
        train_eval_loader = make_loader(train_eval_df, tokenizer, EVAL_BATCH_SIZE, shuffle=False)
    optimizer, scheduler = build_optimizer(model, len(train_loader) * NUM_EPOCHS)

    # Plain (unweighted) cross-entropy. Kept explicit so refinements such as class
    # weights or focal loss can later be swapped in here, changing only this line.
    loss_fn = torch.nn.CrossEntropyLoss()

    history, best_f1, best_epoch, best_state = [], -1.0, None, None
    t0 = time.time()
    for epoch in range(1, NUM_EPOCHS + 1):
        # --- training pass ---
        model.train()
        running = 0.0
        for step, batch in enumerate(train_loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop("labels")
            loss = loss_fn(model(**batch).logits, labels)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            optimizer.step()
            scheduler.step()

            running += loss.item()
            if step % LOG_EVERY == 0:
                print(f"  epoch {epoch} step {step}/{len(train_loader)}  loss {running / step:.4f}")

        # --- validation pass: keep the epoch with the best macro-F1 ---
        val_pred_epoch, val_loss = evaluate(model, val_loader, device)
        val_metrics = compute_metrics(val_df["label"], val_pred_epoch)
        record = {"epoch": epoch, "train_loss": running / len(train_loader),  # running avg, dropout on
                  "val_loss": val_loss,
                  "val_macro_f1": val_metrics["macro_f1"], "val_accuracy": val_metrics["accuracy"]}
        print(f"  epoch {epoch} done: train loss {record['train_loss']:.4f}  val loss {val_loss:.4f}  "
              f"val macro-F1 {val_metrics['macro_f1']:.4f}  val acc {val_metrics['accuracy']:.4f}")

        # --- overfitting check: score the train subset exactly like validation ---
        if TRACK_OVERFITTING:
            tr_pred, tr_loss = evaluate(model, train_eval_loader, device)
            tr_metrics = compute_metrics(train_eval_df["label"], tr_pred)
            record.update({"train_eval_loss": tr_loss,
                           "train_eval_macro_f1": tr_metrics["macro_f1"],
                           "train_eval_accuracy": tr_metrics["accuracy"],
                           "gap_macro_f1": tr_metrics["macro_f1"] - val_metrics["macro_f1"],
                           "gap_loss": val_loss - tr_loss})
            print(f"           train(eval) loss {tr_loss:.4f}  train(eval) macro-F1 {tr_metrics['macro_f1']:.4f}  "
                  f"| gap F1 {record['gap_macro_f1']:+.4f}  gap loss {record['gap_loss']:+.4f}")
        history.append(record)
        if val_metrics["macro_f1"] > best_f1:
            best_f1, best_epoch = val_metrics["macro_f1"], epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    train_time = time.time() - t0

    # --- final evaluation with the best checkpoint ---
    model.load_state_dict(best_state)
    val_pred = predict(model, val_loader, device)
    result = {
        "seed": seed,
        "best_epoch": best_epoch,
        "train_time_s": round(train_time, 1),
        "n_parameters": int(n_params),
        "n_trainable_parameters": int(n_trainable),
        "history": history,
        "val": compute_metrics(val_df["label"], val_pred),
        "val_macro_f1_95ci": bootstrap_macro_f1_ci(val_df["label"], val_pred),
    }
    test_pred = None
    if EVALUATE_ON_TEST:
        test_loader = make_loader(test_df, tokenizer, EVAL_BATCH_SIZE, shuffle=False)
        test_pred = predict(model, test_loader, device)
        result["test"] = compute_metrics(test_df["label"], test_pred)
        result["test_macro_f1_95ci"] = bootstrap_macro_f1_ci(test_df["label"], test_pred)

    # free GPU memory before the next seed (important on an 8GB machine)
    del model, optimizer, scheduler, best_state
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()
    return result, val_pred, test_pred


# =============================================================================
# 8. Outputs: confusion matrix, error examples, summary table
# =============================================================================
def plot_confusion(y_true, y_pred, title, path):
    """Row-normalised confusion matrix (each row = true class, sums to 1)."""
    cm = confusion_matrix(y_true, y_pred, labels=range(NUM_LABELS), normalize="true")
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(NUM_LABELS), LABELS, rotation=45, ha="right")
    ax.set_yticks(range(NUM_LABELS), LABELS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(NUM_LABELS):
        for j in range(NUM_LABELS):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center",
                    color="white" if cm[i, j] > 0.5 else "black", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_learning_curves(runs, path):
    """Train (eval mode) vs validation loss and macro-F1 per epoch, one colour per seed.
    Overfitting shows as validation loss rising / val F1 falling while train keeps improving."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    colors = plt.cm.tab10.colors
    for i, r in enumerate(runs):
        h = r["history"]
        ep = [x["epoch"] for x in h]
        c = colors[i % len(colors)]
        axes[0].plot(ep, [x["train_eval_loss"] for x in h], "-o", color=c, label=f"train, seed {r['seed']}")
        axes[0].plot(ep, [x["val_loss"] for x in h], "--s", color=c, label=f"val, seed {r['seed']}")
        axes[1].plot(ep, [x["train_eval_macro_f1"] for x in h], "-o", color=c, label=f"train, seed {r['seed']}")
        axes[1].plot(ep, [x["val_macro_f1"] for x in h], "--s", color=c, label=f"val, seed {r['seed']}")
        axes[1].axvline(r["best_epoch"], color=c, alpha=0.3, lw=1)  # epoch kept by model selection
    axes[0].set_title("Loss (cross-entropy, eval mode)")
    axes[1].set_title("Macro-F1 (faint line = best epoch)")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.set_xticks(range(1, NUM_EPOCHS + 1))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_errors(df, y_pred, path):
    """Misclassified examples for the error analysis section of the report."""
    out = df.assign(true=df["label"].map(dict(enumerate(LABELS))),
                    pred=pd.Series(y_pred).map(dict(enumerate(LABELS))))
    out[out["label"] != y_pred][["true", "pred", "text"]].to_csv(path, index=False)


def print_summary(summary, tfidf=None, split="val"):
    """Console table: mean ± std over seeds for the encoder, single run for TF-IDF."""
    print(f"\n=== Summary ({split}) ===")
    header = f"{'model':<22}{'macro-F1':>16}{'accuracy':>16}" + "".join(f"{c:>10}" for c in LABELS)
    print(header)
    if tfidf is not None and split in tfidf:
        m = tfidf[split]
        print(f"{'TF-IDF + LogReg':<22}{m['macro_f1']:>16.4f}{m['accuracy']:>16.4f}"
              + "".join(f"{m['per_class_f1'][c]:>10.3f}" for c in LABELS))
    s = summary
    print(f"{MODEL_NAME.split('/')[-1]:<22}"
          f"{s['macro_f1']['mean']:>9.4f}±{s['macro_f1']['std']:.4f}"
          f"{s['accuracy']['mean']:>9.4f}±{s['accuracy']['std']:.4f}"
          + "".join(f"{s['per_class_f1'][c]['mean']:>10.3f}" for c in LABELS))


# =============================================================================
# 9. Main: run everything and save results
# =============================================================================
def main():
    OUT_PATH.mkdir(parents=True, exist_ok=True)
    device = get_device()
    versions = library_versions()
    print("Device:", device)
    print("Versions:", versions)

    # --- data ---
    train_df, val_df, test_df = load_splits()
    print(f"Sizes: train {len(train_df)}, val {len(val_df)}, test {len(test_df)}")

    report = {"config": CONFIG, "versions": versions, "device": str(device),
              "data_sizes": {"train": len(train_df), "val": len(val_df), "test": len(test_df)}}

    # --- classical reference ---
    if RUN_TFIDF_REFERENCE:
        report["tfidf_reference"] = run_tfidf_reference(train_df, val_df, test_df)

    # --- encoder baseline over several seeds ---
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    runs, val_preds, test_preds = [], [], []
    for seed in SEEDS:
        result, val_pred, test_pred = train_one_seed(seed, train_df, val_df, test_df, tokenizer, device)
        runs.append(result)
        val_preds.append(val_pred)
        test_preds.append(test_pred)

    report["encoder_runs"] = runs
    report["encoder_summary_val"] = summarise_runs([r["val"] for r in runs])
    report["compute"] = {
        "n_parameters": runs[0]["n_parameters"],
        "n_trainable_parameters": runs[0]["n_trainable_parameters"],
        "train_time_s_per_seed": [r["train_time_s"] for r in runs],
        "mean_train_time_s": float(np.mean([r["train_time_s"] for r in runs])),
    }
    if EVALUATE_ON_TEST:
        report["encoder_summary_test"] = summarise_runs([r["test"] for r in runs])

    # --- figures and error files (validation predictions pooled over seeds) ---
    plot_confusion(np.tile(val_df["label"].values, len(SEEDS)), np.concatenate(val_preds),
                   f"{MODEL_NAME} - validation (pooled over {len(SEEDS)} seeds)",
                   OUT_PATH / "confusion_matrix_val.png")
    save_errors(val_df, val_preds[0], OUT_PATH / f"errors_val_seed{SEEDS[0]}.csv")
    if TRACK_OVERFITTING:
        plot_learning_curves(runs, OUT_PATH / "learning_curves.png")
    if EVALUATE_ON_TEST:
        plot_confusion(np.tile(test_df["label"].values, len(SEEDS)), np.concatenate(test_preds),
                       f"{MODEL_NAME} - test (pooled over {len(SEEDS)} seeds)",
                       OUT_PATH / "confusion_matrix_test.png")

    # --- save and print ---
    with open(OUT_PATH / "results.json", "w") as f:
        json.dump(report, f, indent=2)
    print_summary(report["encoder_summary_val"], report.get("tfidf_reference"), "val")
    if EVALUATE_ON_TEST:
        print_summary(report["encoder_summary_test"], report.get("tfidf_reference"), "test")
    print(f"\nParameters: {report['compute']['n_parameters']:,} "
          f"({report['compute']['n_trainable_parameters']:,} trainable)  |  "
          f"mean training time per seed: {report['compute']['mean_train_time_s']:.0f}s on {device}")
    print(f"Saved results to {OUT_PATH}")


if __name__ == "__main__":
    main()
