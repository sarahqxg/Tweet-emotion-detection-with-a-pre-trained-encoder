"""
Shared pieces used by every experiment script (baseline.py, finetune_reference.py, later the
proposed model), so all models see exactly the same data split, metrics and plots.
"""
import platform
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
import transformers
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

import matplotlib
matplotlib.use("Agg")  # write figures to file, no window
import matplotlib.pyplot as plt

LABELS = ["sadness", "joy", "love", "anger", "fear", "surprise"]
NUM_LABELS = len(LABELS)


# =============================================================================
# Reproducibility and device
# =============================================================================
def set_seed(seed):
    """Seed every random number generator used (Python, NumPy, PyTorch CPU/MPS/CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(choice="auto"):
    """Pick the compute device. MPS (Apple GPU) is not bit-for-bit deterministic."""
    if choice != "auto":
        return torch.device(choice)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def hardware_info():
    """CPU/chip name and RAM (platform.processor() only says 'arm' on Apple Silicon)."""
    import subprocess
    def sysctl(key):
        try:
            return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True).stdout.strip()
        except OSError:
            return ""
    chip = sysctl("machdep.cpu.brand_string") or platform.processor() or platform.machine()
    mem = sysctl("hw.memsize")
    return {"chip": chip, "ram_gb": round(int(mem) / 2**30) if mem.isdigit() else None}


def library_versions():
    """Library versions recorded alongside the results (reproducibility requirement)."""
    hw = hardware_info()
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": hw["chip"],
        "ram_gb": hw["ram_gb"],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "scikit-learn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }


# =============================================================================
# Data loading and leakage handling
# =============================================================================
def load_splits(data_path, remove_overlap=True):
    """Load the official train/validation/test split and remove cross-split duplicates.

    Rule: the test set is kept intact (it is the official benchmark). Any text that also
    appears in test is dropped from train and val; any text in val that also appears in
    train is dropped from val. Afterwards no text is shared between any two splits, so the
    model is never selected or evaluated on a sentence it was trained on."""
    data_path = Path(data_path)
    train = pd.read_csv(data_path / "training.csv")
    val = pd.read_csv(data_path / "validation.csv")
    test = pd.read_csv(data_path / "test.csv")

    if remove_overlap:
        test_texts = set(test["text"])
        n_train, n_val = len(train), len(val)
        train = train[~train["text"].isin(test_texts)]
        val = val[~val["text"].isin(test_texts)]
        n_val_test = n_val - len(val)
        n_val2 = len(val)
        val = val[~val["text"].isin(set(train["text"]))]
        print(f"Leakage filter: removed {n_train - len(train)} train rows (text in test), "
              f"{n_val_test} val rows (text in test), {n_val2 - len(val)} val rows (text in train); "
              f"test kept intact ({len(test)})")

    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


# =============================================================================
# Metrics
# =============================================================================
def compute_metrics(y_true, y_pred):
    """Accuracy, macro-F1 (primary metric) and per-class F1."""
    per_class = f1_score(y_true, y_pred, labels=range(NUM_LABELS), average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=range(NUM_LABELS),
                                   average="macro", zero_division=0)),
        "per_class_f1": {name: float(v) for name, v in zip(LABELS, per_class)},
    }


def bootstrap_macro_f1_ci(y_true, y_pred, n=1000, seed=0, labels=None):
    """95% bootstrap confidence interval for macro-F1, resampling evaluation examples.
    Captures uncertainty from the finite evaluation set (seeds capture training noise).
    labels: classes averaged over (default all six; a subset for e.g. a length bucket)."""
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = range(NUM_LABELS) if labels is None else labels
    scores = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        scores.append(f1_score(y_true[idx], y_pred[idx], labels=labels,
                               average="macro", zero_division=0))
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return [float(lo), float(hi)]


def paired_bootstrap_diff(y_true, pred_a, pred_b, n=1000, seed=0):
    """Paired bootstrap of macro-F1(a) - macro-F1(b) on the same examples.
    Returns the observed difference, its 95% CI and the share of resamples where a <= b
    (a one-sided bootstrap p-value for 'a is better than b')."""
    rng = np.random.default_rng(seed)
    y, a, b = map(np.asarray, (y_true, pred_a, pred_b))
    f = lambda yy, pp: f1_score(yy, pp, labels=range(NUM_LABELS), average="macro", zero_division=0)
    diffs = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        diffs.append(f(y[idx], a[idx]) - f(y[idx], b[idx]))
    diffs = np.asarray(diffs)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": float(f(y, a) - f(y, b)), "ci": [float(lo), float(hi)],
            "p_a_not_better": float((diffs <= 0).mean())}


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
# Outputs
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


def save_errors(df, y_pred, path):
    """Misclassified examples (text, true, pred) for the error analysis. Returns them."""
    y_pred = np.asarray(y_pred)
    names = dict(enumerate(LABELS))
    out = pd.DataFrame({"text": df["text"].values,
                        "true": df["label"].map(names).values,
                        "pred": pd.Series(y_pred).map(names).values})
    out = out[df["label"].values != y_pred]
    out.to_csv(path, index=False)
    return out


def unique_dir(base):
    """base, or base_2, base_3, ... if it exists, so earlier runs are never overwritten."""
    base = Path(base)
    path, i = base, 2
    while path.exists():
        path = base.with_name(f"{base.name}_{i}")
        i += 1
    return path
