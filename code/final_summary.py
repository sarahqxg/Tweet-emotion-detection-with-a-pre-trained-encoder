"""
Combined validation + test summary of every model (reads saved results only; scores nothing).

Run from the project root after baseline.py, advanced.py and finetune_reference.py (test flags on):
    ~/anaconda3/bin/python code/final_summary.py
Outputs go to code/results/final_test/: final_summary_val_test.csv, val_vs_test.png,
length_buckets_test.png.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LABELS, plt

RES = Path(__file__).resolve().parent / "results"
BASELINE_RUN = RES / "baseline/frozen_meanpool_lr_4"
ADVANCED = RES / "advanced"
FINETUNE_RUN = RES / "finetune/full_ft_5seeds_5epochs_lr2e-05_2"
OUT = RES / "final_test"
NAMES = {"B1": "B1 bridge (torch head)", "A2": "A2 + layer mix", "A1": "A1 + attention",
         "A3": "A3 attention + mix", "A4": "A4 A3 + class weights", "A5": "A5 A3 + label smoothing"}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    B = json.loads((BASELINE_RUN / "results.json").read_text())
    A = json.loads((ADVANCED / "results.json").read_text())
    F = json.loads((FINETUNE_RUN / "results.json").read_text())
    final = A["final_model"]

    rows = []

    def add(name, key, group, params, val, val_sd, test, test_sd, ci, acc, pc):
        rows.append({"model": name + (" (final)" if key == final else ""), "key": key, "group": group,
                     "trained_params": params, "val_macro_f1": val, "val_std": val_sd,
                     "test_macro_f1": test, "test_std": test_sd, "test_ci_low": ci[0], "test_ci_high": ci[1],
                     "test_accuracy": acc, **{f"test_f1_{c}": pc[c] for c in LABELS}})

    t = B["tfidf_reference"]
    add("TF-IDF + LR", "TFIDF", "reference", t["n_parameters"], t["val"]["macro_f1"], 0, t["test"]["macro_f1"], 0,
        t["test_macro_f1_95ci"], t["test"]["accuracy"], t["test"]["per_class_f1"])
    b = B["baseline"]
    add("B0 frozen + mean + LR", "B0", "baseline", 4614, b["val"]["metrics"]["macro_f1"], 0,
        b["test"]["metrics"]["macro_f1"], 0, b["test"]["metrics"]["macro_f1_95ci"],
        b["test"]["metrics"]["accuracy"], b["test"]["metrics"]["per_class_f1"])
    for k in ["B1", "A2", "A1", "A3", "A4", "A5"]:
        v, s = A["variants"][k], A["test"][k]["summary"]
        add(NAMES[k], k, "advanced", v["n_trainable"], v["val_macro_f1"]["mean"], v["val_macro_f1"]["std"],
            s["macro_f1"]["mean"], s["macro_f1"]["std"], A["test"][k]["seed_avg_ci"], s["accuracy"]["mean"],
            {c: s["per_class_f1"][c]["mean"] for c in LABELS})
    fs, fv = F["encoder_summary_test"], F["encoder_summary_val"]
    cis = [r["test_macro_f1_95ci"] for r in F["encoder_runs"]]   # no saved predictions: mean of per-seed CIs
    add("Full fine-tuning", "FT", "reference", F["compute"]["n_trainable_parameters"], fv["macro_f1"]["mean"],
        fv["macro_f1"]["std"], fs["macro_f1"]["mean"], fs["macro_f1"]["std"],
        [float(np.mean([c[0] for c in cis])), float(np.mean([c[1] for c in cis]))], fs["accuracy"]["mean"],
        {c: fs["per_class_f1"][c]["mean"] for c in LABELS})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "final_summary_val_test.csv", index=False)

    b1 = df.loc[df.key == "B1", "test_macro_f1"].item()
    ft = df.loc[df.key == "FT", "test_macro_f1"].item()
    with pd.option_context("display.width", 250, "display.precision", 3):
        print(df.drop(columns=["group", "key"]).to_string(index=False))
    for k in ["A1", "A2", "A3", "A4", "A5"]:
        x = df.loc[df.key == k, "test_macro_f1"].item()
        print(f"{k}: test gap closed {(x - b1) / (ft - b1):.1%}")

    # validation vs test, all models
    fig, ax = plt.subplots(figsize=(9, 4.6))
    order = df.sort_values("test_macro_f1")
    y = np.arange(len(order))
    ax.barh(y + 0.2, order.val_macro_f1, 0.4, xerr=order.val_std, color="#b9c3d3", label="validation", capsize=2)
    ax.barh(y - 0.2, order.test_macro_f1, 0.4,
            xerr=[order.test_macro_f1 - order.test_ci_low, order.test_ci_high - order.test_macro_f1],
            color=["#1f9d6b" if k == final else "#2f6fd6" for k in order.key], label="test (95% CI)", capsize=2)
    ax.set_yticks(y, order.model)
    ax.set_xlim(0.5, 0.95)
    ax.set_xlabel("Macro-F1")
    ax.grid(alpha=0.3, axis="x")
    ax.legend(loc="lower right")
    ax.set_title("Validation vs test macro-F1, all models (green = final model)")
    fig.tight_layout()
    fig.savefig(OUT / "val_vs_test.png", dpi=150)
    plt.close(fig)

    # test macro-F1 by tweet length
    fig, ax = plt.subplots(figsize=(7, 4.3))
    for k, col in [("B1", "#8a94a6"), ("A2", "#c77700"), ("A1", "#7aa3e5"), ("A3", "#1f9d6b"), ("A4", "#2f6fd6")]:
        lb = pd.DataFrame(A["test"][k]["length_buckets"])
        ax.errorbar(lb.bucket, lb.macro_f1_mean, yerr=lb.macro_f1_std, marker="o", capsize=3,
                    label=k + (" (final)" if k == final else ""), color=col)
    ax.set_xlabel("Tweet length (sub-word tokens)")
    ax.set_ylabel("Test macro-F1 (mean ± std over seeds)")
    ax.set_title("Test macro-F1 by tweet length")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "length_buckets_test.png", dpi=150)
    plt.close(fig)
    print(f"Saved to {OUT}")


if __name__ == "__main__":
    main()
