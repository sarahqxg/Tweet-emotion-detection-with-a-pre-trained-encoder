"""
Threshold-free comparison of advanced variants on VALIDATION: ROC-AUC and PR-AUC (average
precision), one-vs-rest per emotion, from the saved models (5 seeds per variant).

Purpose: macro-F1 depends on the decision threshold (argmax). Class weighting (A4) mostly shifts
that threshold towards rare classes. If A3 and A4 rank tweets equally well (same AUC), the class
weights changed only the operating point, not the learned representation.

Validation only: the test set has been used once already and is not touched here.
Run from the project root (after advanced.py):
    ~/anaconda3/bin/python code/roc_analysis.py
Outputs go to code/results/advanced/roc/.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.preprocessing import label_binarize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import advanced as A
import common
from common import LABELS, NUM_LABELS, plt

VARIANTS = ["B1", "A1", "A3", "A4"]        # context + the two final candidates
COMPARE = ("A4", "A3")                      # paired bootstrap of the AUC difference
COLORS = {"B1": "#8a94a6", "A1": "#7aa3e5", "A3": "#2f6fd6", "A4": "#1f9d6b"}
N_BOOT, BOOT_SEED = 1000, 0
OUT = A.OUT / "roc"


@torch.no_grad()
def predict_proba(model, feeder):
    model.eval()
    probs = np.empty((len(feeder), NUM_LABELS), dtype=np.float64)
    for idx in feeder.eval_batches():
        x, m = feeder.batch(idx)
        probs[idx] = torch.softmax(model(x, m), -1).cpu().numpy()
    return probs


def scores(y, P):
    Y = label_binarize(y, classes=range(NUM_LABELS))
    auc = [roc_auc_score(Y[:, c], P[:, c]) for c in range(NUM_LABELS)]
    ap = [average_precision_score(Y[:, c], P[:, c]) for c in range(NUM_LABELS)]
    return {"macro_roc_auc": float(np.mean(auc)), "macro_pr_auc": float(np.mean(ap)),
            "roc_auc": dict(zip(LABELS, map(float, auc))), "pr_auc": dict(zip(LABELS, map(float, ap)))}


def paired_bootstrap(y, probs_a, probs_b, key):
    """Bootstrap over validation tweets of the seed-averaged macro AUC difference a - b."""
    rng = np.random.default_rng(BOOT_SEED)
    f = lambda idx, P: np.mean([scores(y[idx], p[idx])[key] for p in P])
    full = np.arange(len(y))
    diffs = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < NUM_LABELS:
            continue
        diffs.append(f(idx, probs_a) - f(idx, probs_b))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": float(f(full, probs_a) - f(full, probs_b)), "ci": [float(lo), float(hi)],
            "p_a_not_better": float((np.asarray(diffs) <= 0).mean())}


def main():
    A.EVALUATE_ON_TEST = False                       # never load or score test here
    OUT.mkdir(parents=True, exist_ok=True)
    device = common.get_device(A.DEVICE)
    base = A.build_data(device, need_tokens=True)
    y = base["dfs"]["val"]["label"].values

    probs, rows = {}, []
    for k in VARIANTS:
        sel = A.select_grid_point(k)
        probs[k] = []
        for r in sel["runs"]:
            spec = r["spec"]
            model = A.Head(spec["pooling"], spec["layer_ids"], base["mu"], base["sd"]).to(device)
            model.load_state_dict(torch.load(r["state_path"]))
            p = predict_proba(model, A.feeders_for(dict(spec), base, device)["val"])
            assert (p.argmax(1) == r["val_pred"]).mean() > 0.999, "probabilities do not match saved predictions"
            probs[k].append(p)
            rows.append({"variant": k, "seed": r["seed"], **{kk: v for kk, v in scores(y, p).items()
                                                            if kk.startswith("macro")}})
        print(f"{k}: scored {len(probs[k])} seeds", flush=True)

    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(OUT / "auc_per_seed_val.csv", index=False)
    summary = {}
    for k in VARIANTS:
        s = [scores(y, p) for p in probs[k]]
        summary[k] = {
            "macro_roc_auc": {"mean": float(np.mean([x["macro_roc_auc"] for x in s])),
                              "std": float(np.std([x["macro_roc_auc"] for x in s], ddof=1))},
            "macro_pr_auc": {"mean": float(np.mean([x["macro_pr_auc"] for x in s])),
                             "std": float(np.std([x["macro_pr_auc"] for x in s], ddof=1))},
            "roc_auc": {c: float(np.mean([x["roc_auc"][c] for x in s])) for c in LABELS},
            "pr_auc": {c: float(np.mean([x["pr_auc"][c] for x in s])) for c in LABELS},
        }
    a, b = COMPARE
    summary["paired"] = {f"{a}-{b} macro_roc_auc": paired_bootstrap(y, probs[a], probs[b], "macro_roc_auc"),
                         f"{a}-{b} macro_pr_auc": paired_bootstrap(y, probs[a], probs[b], "macro_pr_auc")}
    (OUT / "auc_summary_val.json").write_text(json.dumps(summary, indent=2))

    table = pd.DataFrame([{"variant": k, "macro_ROC_AUC": summary[k]["macro_roc_auc"]["mean"],
                           "std": summary[k]["macro_roc_auc"]["std"],
                           "macro_PR_AUC": summary[k]["macro_pr_auc"]["mean"],
                           "std ": summary[k]["macro_pr_auc"]["std"],
                           **{f"AUC_{c}": summary[k]["roc_auc"][c] for c in LABELS},
                           **{f"AP_{c}": summary[k]["pr_auc"][c] for c in LABELS}} for k in VARIANTS])
    table.to_csv(OUT / "auc_summary_val.csv", index=False)

    # Curves: per class, from the seed-averaged probabilities of each variant
    Y = label_binarize(y, classes=range(NUM_LABELS))
    for kind in ("roc", "pr"):
        fig, axes = plt.subplots(2, 3, figsize=(13, 8.2))
        for c, ax in enumerate(axes.ravel()):
            for k in VARIANTS:
                p = np.mean(probs[k], 0)[:, c]
                if kind == "roc":
                    fpr, tpr, _ = roc_curve(Y[:, c], p)
                    ax.plot(fpr, tpr, color=COLORS[k], lw=1.6,
                            label=f"{k}  AUC {roc_auc_score(Y[:, c], p):.3f}")
                else:
                    prec, rec, _ = precision_recall_curve(Y[:, c], p)
                    ax.plot(rec, prec, color=COLORS[k], lw=1.6,
                            label=f"{k}  AP {average_precision_score(Y[:, c], p):.3f}")
            if kind == "roc":
                ax.plot([0, 1], [0, 1], ls=":", color="#bbb", lw=1)
                ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
            else:
                ax.axhline(Y[:, c].mean(), ls=":", color="#bbb", lw=1)
                ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
            ax.set_title(f"{LABELS[c]} (n={int(Y[:, c].sum())})")
            ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="lower right" if kind == "roc" else "lower left")
        fig.suptitle(f"{'ROC' if kind == 'roc' else 'Precision-recall'} curves, one-vs-rest, validation "
                     "(seed-averaged probabilities)", fontsize=12)
        fig.tight_layout()
        fig.savefig(OUT / f"{kind}_curves_val.png", dpi=150)
        plt.close(fig)

    # Where does each model operate on the ROC curve? (A3 vs A4 argmax points for rare classes)
    op = []
    for k in COMPARE[::-1]:
        for c in ("love", "surprise"):
            ci = LABELS.index(c)
            pred = np.mean(probs[k], 0).argmax(1)
            tpr = float(((pred == ci) & (y == ci)).sum() / (y == ci).sum())
            fpr = float(((pred == ci) & (y != ci)).sum() / (y != ci).sum())
            op.append({"variant": k, "class": c, "TPR(recall)": tpr, "FPR": fpr})
    pd.DataFrame(op).to_csv(OUT / "operating_points_val.csv", index=False)

    with pd.option_context("display.width", 250, "display.precision", 4):
        print(table.to_string(index=False))
        print(pd.DataFrame(op).to_string(index=False))
    for name, d in summary["paired"].items():
        print(f"{name}: {d['diff']:+.4f} [{d['ci'][0]:+.4f}, {d['ci'][1]:+.4f}]  p(not better)={d['p_a_not_better']:.3f}")
    print(f"Saved to {OUT}")


if __name__ == "__main__":
    main()
