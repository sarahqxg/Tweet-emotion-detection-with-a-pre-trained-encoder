"""
Advanced model: frozen DistilBERT + targeted refinements of the pooling / layer / loss, added one at
a time on top of the baseline (see baseline.py). The encoder is never trained.

Ablation ladder (every variant = full grid lr x weight decay x 5 seeds, grid point chosen by the
mean validation macro-F1 over seeds):
  B1  linear head on mean-pooled last layer   (bridge: same model as the sklearn baseline B0,
                                                trained with the PyTorch loop)
  A1  B1 + attention pooling                  (targets long-tweet dilution)
  A2  B1 + learned layer mix                  (targets the layer-probe finding)
  A3  B1 + attention pooling + layer mix
  A4  best of A1-A3 + class-weighted CE       (targets love / surprise recall)
  A5  best of A1-A3 + label smoothing         (noisy keyword-based labels)
  A6  best arch + class weights + smoothing   (only if A4 and A5 both beat the best arch)

Inputs: mean-pooled cache [N, 7, 768] from baseline.py (mean-pool variants) and a ragged fp16
token cache [tokens, 7, 768] (attention variants), both built once and reused. Inputs are
standardised per layer and dimension with train *token* statistics; that is affine, so mean
pooling / layer mixing on the pooled cache equals the token path exactly.

Every run is saved as soon as it finishes; rerunning the script skips finished runs (resume).
Run from the project root:
    caffeinate -i ~/anaconda3/bin/python code/advanced.py            # train (resumable) + analyse
    ~/anaconda3/bin/python code/advanced.py --analyze                 # analysis only
Outputs go to code/results/advanced/.
"""

# =============================================================================
# 0. Settings
# =============================================================================
SEEDS = [42, 43, 44, 45, 46]
LR_GRID = [1e-3, 3e-3]
WD_GRID = [0.0, 1e-4, 1e-2]
BATCH_SIZE = 64
EVAL_BATCH_SIZE = 256
MAX_EPOCHS = 30
PATIENCE = 5                          # early stopping on val macro-F1 (best epoch is kept)
LABEL_SMOOTHING = 0.1                 # fixed (standard value), not tuned -> equal tuning effort
ARCHS = {                             # name -> (pooling, layers)
    "B1": ("mean", "last"),
    "A1": ("attn", "last"),
    "A2": ("mean", "mix"),
    "A3": ("attn", "mix"),
}
LOSS_VARIANTS = {"A4": "weighted", "A5": "smooth", "A6": "weighted+smooth"}
# Final-model rule: among A1-A6, take the best mean val macro-F1, then pick the SIMPLEST variant whose
# paired-bootstrap difference to the best is not significant (95% CI includes 0); a one-standard-error
# style parsimony tie-break. (The tie-break was added on 28 Nov 2026, after the one-shot test run; the
# original rule was plain argmax, which chose A4. Both are reported.)
COMPLEXITY = {"A1": 1, "A2": 1, "A3": 2, "A4": 3, "A5": 3, "A6": 4}   # number of refinements
LONG_TWEET_TOKENS = 20                # heat-map examples are drawn from tweets longer than this
N_HEATMAP_EXAMPLES = 4                # per group (correct / misclassified)
EVALUATE_ON_TEST = False                # final one-shot evaluation (set 28 Nov 2026)
OUTPUT_DIR = "results/advanced"
DEVICE = "auto"

CONFIG = {k: v for k, v in dict(globals()).items() if k.isupper()}

# =============================================================================
# 1. Imports
# =============================================================================
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, recall_score
from transformers import AutoTokenizer

import baseline as bl
import common
from common import LABELS, NUM_LABELS, compute_metrics, plt

SCRIPT_DIR = Path(__file__).resolve().parent
OUT = (SCRIPT_DIR / OUTPUT_DIR).resolve()
RUNS = OUT / "runs"
N_LAYERS, HIDDEN, LAST = 7, 768, 6


# =============================================================================
# 2. Token-level cache (ragged fp16, all layers)
# =============================================================================
def get_token_cache(split, texts, tokenizer, encoder_getter, device):
    """Ragged fp16 token outputs of all 7 hidden states: array [total_tokens, 7, 768] (memory-mapped)
    plus offsets [N+1]. Text i owns rows offsets[i]:offsets[i+1] ([CLS] ... [SEP], truncated at
    MAX_LENGTH, exactly the tokens mean pooling averaged). Built once, then loaded."""
    stem = bl.cache_key(split, list(texts), "tokens_all_layers_fp16")
    npy, offs_f, meta = (stem.with_suffix(".npy"), stem.with_name(stem.name + "_offsets.npy"),
                         stem.with_suffix(".json"))
    if npy.exists() and offs_f.exists() and meta.exists():
        print(f"  {split}: loaded token cache {npy.name}")
        return np.load(npy, mmap_mode="r"), np.load(offs_f), json.loads(meta.read_text())

    lengths = np.minimum(bl.token_lengths(texts, tokenizer), bl.MAX_LENGTH)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    bl.CACHE_PATH.mkdir(parents=True, exist_ok=True)
    tmp = npy.with_name(npy.stem + "_tmp.npy")
    mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16,
                                   shape=(int(offsets[-1]), N_LAYERS, HIDDEN))
    encoder = encoder_getter()
    memory = bl.PeakMemory(device)
    t0 = time.time()
    for idx, hidden, mask in bl.run_encoder(texts, tokenizer, encoder, device, memory):
        h = hidden.half().permute(0, 2, 1, 3).cpu().numpy()      # [B, T, 7, H]
        n_tok = mask.sum(1).cpu().numpy()
        for j, i in enumerate(idx):
            assert n_tok[j] == lengths[i], "token count mismatch"
            mm[offsets[i]:offsets[i + 1]] = h[j, :n_tok[j]]
    mm.flush()
    del mm
    tmp.rename(npy)
    np.save(offs_f, offsets)
    stats = {"extract_time_s": round(time.time() - t0, 1), "peak_memory_mb": memory.mb,
             "n_tokens": int(offsets[-1]), "size_gb": round(npy.stat().st_size / 2**30, 2)}
    meta.write_text(json.dumps(stats, indent=2))
    print(f"  {split}: token cache {stats['n_tokens']:,} tokens, {stats['size_gb']} GB, "
          f"{stats['extract_time_s']}s -> {npy.name}")
    return np.load(npy, mmap_mode="r"), offsets, stats


def token_stats(tokens, chunk=20000):
    """Per-layer, per-dimension mean and std over all training tokens (float64 accumulation)."""
    s = np.zeros((N_LAYERS, HIDDEN)); ss = np.zeros((N_LAYERS, HIDDEN))
    for a in range(0, len(tokens), chunk):
        x = np.asarray(tokens[a:a + chunk], dtype=np.float64)
        s += x.sum(0); ss += (x ** 2).sum(0)
    mu = s / len(tokens)
    sd = np.sqrt(np.maximum(ss / len(tokens) - mu ** 2, 1e-12))
    return mu.astype(np.float32), sd.astype(np.float32)


# =============================================================================
# 3. Model
# =============================================================================
class Head(torch.nn.Module):
    """Standardise -> (optional) softmax layer mix -> mean or attention pooling -> linear.
    Accepts token input [B, T, L, H] with mask [B, T], or pooled input [B, L, H] (mean only)."""

    def __init__(self, pooling, layer_ids, mu, sd):
        super().__init__()
        self.pooling, self.layer_ids = pooling, list(layer_ids)
        self.register_buffer("mu", torch.tensor(mu[self.layer_ids]))
        self.register_buffer("sd", torch.tensor(sd[self.layer_ids]))
        self.mix = torch.nn.Parameter(torch.zeros(len(self.layer_ids))) if len(self.layer_ids) > 1 else None
        if pooling == "attn":
            self.query = torch.nn.Linear(HIDDEN, 1)
            torch.nn.init.zeros_(self.query.weight)   # zero init: uniform attention = mean pooling
            torch.nn.init.zeros_(self.query.bias)
        self.fc = torch.nn.Linear(HIDDEN, NUM_LABELS)

    def layer_weights(self):
        return None if self.mix is None else torch.softmax(self.mix, 0)

    def represent(self, x, mask=None):
        x = (x.float() - self.mu) / self.sd
        x = x.squeeze(-2) if self.mix is None else (x * self.layer_weights()[:, None]).sum(-2)
        if x.dim() == 2:                              # pooled input: already mean-pooled
            assert self.pooling == "mean"
            return x, None
        if self.pooling == "mean":
            m = mask[..., None]
            return (x * m).sum(1) / m.sum(1), None
        scores = self.query(x).squeeze(-1).masked_fill(mask == 0, float("-inf"))
        attn = torch.softmax(scores, -1)
        return (attn[..., None] * x).sum(1), attn

    def forward(self, x, mask=None):
        return self.fc(self.represent(x, mask)[0])


def n_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# =============================================================================
# 4. Data feeding
# =============================================================================
class Feeder:
    """Builds batches for one split, either from the pooled cache or the token cache."""

    def __init__(self, labels, layer_ids, device, pooled=None, tokens=None, offsets=None):
        self.y = np.asarray(labels)
        self.layer_ids, self.device = list(layer_ids), device
        self.offsets = offsets
        self.tokens = tokens
        self.pooled = (torch.tensor(pooled[:, self.layer_ids]).to(device)
                       if pooled is not None else None)
        self.lengths = None if offsets is None else np.diff(offsets)

    def __len__(self):
        return len(self.y)

    def batch(self, idx):
        if self.pooled is not None:
            return self.pooled[torch.as_tensor(idx, device=self.device)], None
        T = int(self.lengths[idx].max())
        x = np.zeros((len(idx), T, len(self.layer_ids), HIDDEN), np.float16)
        m = np.zeros((len(idx), T), np.float32)
        for j, i in enumerate(idx):
            n = self.lengths[i]
            x[j, :n] = self.tokens[self.offsets[i]:self.offsets[i + 1], self.layer_ids]
            m[j, :n] = 1
        return torch.from_numpy(x).to(self.device), torch.from_numpy(m).to(self.device)

    def eval_batches(self):
        order = (np.argsort(self.lengths, kind="stable") if self.lengths is not None
                 else np.arange(len(self)))       # length-sorted -> little padding
        for a in range(0, len(order), EVAL_BATCH_SIZE):
            yield order[a:a + EVAL_BATCH_SIZE]


@torch.no_grad()
def predict(model, feeder, return_attention=False):
    model.eval()
    preds = np.empty(len(feeder), dtype=np.int64)
    attn = {}
    for idx in feeder.eval_batches():
        x, m = feeder.batch(idx)
        rep, a = model.represent(x, m)
        preds[idx] = model.fc(rep).argmax(-1).cpu().numpy()
        if return_attention and a is not None:
            a = a.cpu().numpy()
            for j, i in enumerate(idx):
                attn[int(i)] = a[j, :feeder.lengths[i]]
    return (preds, attn) if return_attention else preds


# =============================================================================
# 5. One training run
# =============================================================================
def make_loss(loss_kind, class_weights, device):
    w = torch.tensor(class_weights, dtype=torch.float32, device=device) if "weighted" in loss_kind else None
    ls = LABEL_SMOOTHING if "smooth" in loss_kind else 0.0
    return lambda logits, y: F.cross_entropy(logits, y, weight=w, label_smoothing=ls)


def train_run(spec, lr, wd, seed, data, device):
    """Train one head; early stopping on val macro-F1. Returns (record, best state, val preds)."""
    common.set_seed(seed)
    model = Head(spec["pooling"], spec["layer_ids"], data["mu"], data["sd"]).to(device)
    decay = [p for n, p in model.named_parameters() if n.endswith("weight")]
    no_decay = [p for n, p in model.named_parameters() if not n.endswith("weight")]  # biases, mix
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": wd},
                             {"params": no_decay, "weight_decay": 0.0}], lr=lr)
    loss_fn = make_loss(spec["loss"], data["class_weights"], device)
    tr, va = data["train"], data["val"]
    y_tr = torch.tensor(tr.y, device=device)
    rng = np.random.default_rng(seed)

    best_f1, best_epoch, best_state, history = -1.0, 0, None, []
    t0 = time.time()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        perm, total = rng.permutation(len(tr)), 0.0
        for a in range(0, len(perm), BATCH_SIZE):
            idx = perm[a:a + BATCH_SIZE]
            x, m = tr.batch(idx)
            loss = loss_fn(model(x, m), y_tr[torch.as_tensor(idx, device=device)])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        f1 = float(f1_score(va.y, predict(model, va), average="macro"))
        history.append({"epoch": epoch, "train_loss": total / len(tr), "val_macro_f1": f1})
        if f1 > best_f1:
            best_f1, best_epoch = f1, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= PATIENCE:
            break
    train_time = time.time() - t0

    model.load_state_dict(best_state)
    val_pred = predict(model, va)
    lw = model.layer_weights()
    rec = {"variant": spec["name"], "lr": lr, "wd": wd, "seed": seed,
           "best_epoch": best_epoch, "epochs_run": len(history), "train_time_s": round(train_time, 1),
           "n_trainable": n_trainable(model), "val": compute_metrics(va.y, val_pred),
           "layer_weights": None if lw is None else lw.detach().cpu().tolist(), "history": history}
    return rec, best_state, val_pred


def run_files(name, lr, wd, seed):
    """File names of one run. Built explicitly: names contain dots (lr0.001), so Path.with_suffix
    would cut them."""
    stem = f"{name}_lr{lr:g}_wd{wd:g}_seed{seed}"
    return {k: RUNS / f"{stem}{ext}" for k, ext in
            (("json", ".json"), ("pt", ".pt"), ("valpred", "_valpred.npy"))}


def run_variant(spec, data, device):
    """Full grid x seeds for one variant; skips finished runs. Returns per-grid-point summaries."""
    for lr in LR_GRID:
        for wd in WD_GRID:
            for seed in SEEDS:
                p = run_files(spec["name"], lr, wd, seed)
                if p["json"].exists():
                    continue
                rec, state, val_pred = train_run(spec, lr, wd, seed, data, device)
                torch.save(state, p["pt"])
                np.save(p["valpred"], val_pred)
                p["json"].write_text(json.dumps({**rec, "spec": spec}, indent=1))  # written last = done
                print(f"  {spec['name']} lr={lr:g} wd={wd:g} seed={seed}: val macro-F1 "
                      f"{rec['val']['macro_f1']:.4f} (best epoch {rec['best_epoch']}/{rec['epochs_run']}, "
                      f"{rec['train_time_s']}s)", flush=True)
    return select_grid_point(spec["name"])


def load_runs(name):
    out = []
    for f in sorted(RUNS.glob(f"{name}_lr*_seed*.json")):
        rec = json.loads(f.read_text())
        p = run_files(name, rec["lr"], rec["wd"], rec["seed"])
        rec["val_pred"] = np.load(p["valpred"])
        rec["state_path"] = str(p["pt"])
        out.append(rec)
    return out


def select_grid_point(name):
    """Grid point with the highest mean val macro-F1 over seeds; returns its seed runs."""
    runs = load_runs(name)
    df = pd.DataFrame([{"lr": r["lr"], "wd": r["wd"], "seed": r["seed"], "f1": r["val"]["macro_f1"]}
                       for r in runs])
    grid = df.groupby(["lr", "wd"])["f1"].agg(["mean", "std", "count"]).reset_index()
    best = grid.loc[grid["mean"].idxmax()]
    chosen = sorted([r for r in runs if r["lr"] == best["lr"] and r["wd"] == best["wd"]],
                    key=lambda r: r["seed"])
    return {"name": name, "lr": float(best["lr"]), "wd": float(best["wd"]),
            "mean": float(best["mean"]), "std": float(best["std"]),
            "grid": grid.to_dict(orient="records"), "runs": chosen}


# =============================================================================
# 6. Analysis helpers
# =============================================================================
def seed_avg_bootstrap(y, preds_a, preds_b=None, n=1000, seed=0):
    """Bootstrap over examples of the seed-averaged macro-F1 (or of the difference a - b)."""
    rng = np.random.default_rng(seed)
    f = lambda yy, P, idx: np.mean([f1_score(yy, p[idx], average="macro") for p in P])
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        v = f(y[idx], preds_a, idx)
        if preds_b is not None:
            v -= f(y[idx], preds_b, idx)
        vals.append(v)
    vals = np.asarray(vals)
    full = np.arange(len(y))
    obs = f(y, preds_a, full) - (f(y, preds_b, full) if preds_b is not None else 0)
    out = {"value": float(obs), "ci": [float(x) for x in np.percentile(vals, [2.5, 97.5])]}
    if preds_b is not None:
        out["p_not_better"] = float((vals <= 0).mean())
    return out


def length_buckets(y, preds, content_len):
    rows = []
    for lo, hi in bl.LENGTH_BUCKETS:
        sel = (content_len >= lo) & (content_len <= (hi if hi is not None else np.inf))
        present = np.unique(y[sel])
        f1s = [f1_score(y[sel], p[sel], labels=present, average="macro", zero_division=0) for p in preds]
        name = f"<={hi}" if lo == 0 else (f">{lo - 1}" if hi is None else f"{lo}-{hi}")
        rows.append({"bucket": name, "n": int(sel.sum()), "macro_f1_mean": float(np.mean(f1s)),
                     "macro_f1_std": float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0})
    return rows


def length_interaction(y, preds_new, preds_ref, content_len):
    """correct ~ new + log_len + new:log_len, over all seeds of both models, cluster-robust by
    example. A positive interaction = the new model degrades less with length (H1)."""
    log_len = np.log(np.maximum(content_len, 1))
    rows = []
    for is_new, P in ((1, preds_new), (0, preds_ref)):
        for p in P:
            rows.append(pd.DataFrame({"correct": (p == y).astype(float), "new": float(is_new),
                                      "log_len": log_len, "ex": np.arange(len(y))}))
    d = pd.concat(rows, ignore_index=True)
    d["new_x_log_len"] = d["new"] * d["log_len"]
    X = sm.add_constant(d[["new", "log_len", "new_x_log_len"]])
    fit = sm.Logit(d["correct"], X).fit(disp=0, cov_type="cluster", cov_kwds={"groups": d["ex"]})
    ci = fit.conf_int()
    return {k: {"coef": float(fit.params[k]), "ci": [float(ci.loc[k, 0]), float(ci.loc[k, 1])],
                "p_value": float(fit.pvalues[k])} for k in ("new", "log_len", "new_x_log_len")}


def plot_heatmaps(rows, path, title):
    """One line per example: tokens coloured by attention weight."""
    fig, axes = plt.subplots(len(rows), 1, figsize=(14, 0.9 * len(rows) + 0.6))
    axes = np.atleast_1d(axes)
    cmap = plt.cm.Reds
    for ax, r in zip(axes, rows):
        ax.axis("off")
        w = r["weights"] / r["weights"].max()
        units = sum(len(t) + 1.5 for t in r["tokens"])        # row width in characters
        step = min(0.0068, 1.0 / units)                        # long rows are squeezed to fit
        size = 8 * step / 0.0068
        x = 0.0
        for tok, wi in zip(r["tokens"], w):
            ax.text(x, 0.5, tok, fontsize=size, va="center", family="monospace",
                    bbox=dict(facecolor=cmap(0.85 * wi), edgecolor="none", pad=1.5))
            x += step * (len(tok) + 1.5)
        ax.set_xlim(0, 1.0)
        ax.set_title(f"true={r['true']}  pred={r['pred']}", fontsize=8, loc="left")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# =============================================================================
# 7. Main
# =============================================================================
def build_data(device, need_tokens):
    train_df, val_df, test_df = common.load_splits(bl.DATA_PATH, bl.REMOVE_SPLIT_OVERLAP)
    tokenizer = AutoTokenizer.from_pretrained(bl.MODEL_NAME)
    enc = {}

    def encoder():
        if "m" not in enc:
            enc["m"] = bl.load_frozen_encoder(device)
        return enc["m"]

    splits = {"train": train_df, "val": val_df, **({"test": test_df} if EVALUATE_ON_TEST else {})}
    pooled, extract = {}, {}
    for s, df in splits.items():
        texts = df["text"].tolist()
        cached = bl.cache_key(s, texts, "meanpool_all_layers").with_suffix(".npy").exists()
        # the encoder is only loaded if some cache is missing
        pooled[s], extract[s] = bl.get_features(s, texts, tokenizer, None if cached else encoder(), device)
    tokens = {}
    if need_tokens:
        for s, df in splits.items():
            tokens[s] = get_token_cache(s, df["text"].tolist(), tokenizer, encoder, device)
    if "m" in enc:
        del enc["m"]
        if device.type == "mps":
            torch.mps.empty_cache()

    stats_f = bl.CACHE_PATH / "train_token_stats.npz"
    if need_tokens or stats_f.exists():
        if not stats_f.exists():
            mu, sd = token_stats(tokens["train"][0])
            np.savez(stats_f, mu=mu, sd=sd, key=bl.cache_key("train", train_df["text"].tolist(), "stats").name)
        st = np.load(stats_f)
        # compare the file name only (it holds the hash): the stored key may be a path from another machine
        assert Path(str(st["key"])).name == bl.cache_key("train", train_df["text"].tolist(), "stats").name, \
            "token stats are from a different training set; delete train_token_stats.npz"
        mu, sd = st["mu"], st["sd"]
    else:
        raise RuntimeError("token statistics need the token cache: run without --analyze first")

    counts = np.bincount(train_df["label"], minlength=NUM_LABELS)
    return {"dfs": splits, "tokenizer": tokenizer, "pooled": pooled, "tokens": tokens,
            "extract": extract, "mu": mu, "sd": sd,
            "class_weights": (counts.sum() / (NUM_LABELS * counts)).tolist()}


def feeders_for(spec, base, device):
    layer_ids = [LAST] if spec["layers"] == "last" else list(range(N_LAYERS))
    spec["layer_ids"] = layer_ids
    out = {}
    for s, df in base["dfs"].items():
        y = df["label"].values
        if spec["pooling"] == "mean":
            out[s] = Feeder(y, layer_ids, device, pooled=base["pooled"][s])
        else:
            tok, offs, _ = base["tokens"][s]
            out[s] = Feeder(y, layer_ids, device, tokens=tok, offsets=offs)
    return out


def make_spec(name, arch, loss="ce"):
    pooling, layers = ARCHS[arch]
    return {"name": name, "arch": arch, "pooling": pooling, "layers": layers, "loss": loss}


def train_all(base, device):
    results = {}

    def go(spec):
        data = {**feeders_for(spec, base, device), "mu": base["mu"], "sd": base["sd"],
                "class_weights": base["class_weights"]}
        print(f"\n=== {spec['name']}: pooling={spec['pooling']} layers={spec['layers']} loss={spec['loss']} ===",
              flush=True)
        results[spec["name"]] = run_variant(spec, data, device)
        r = results[spec["name"]]
        print(f"  -> {spec['name']} selected lr={r['lr']:g} wd={r['wd']:g}: "
              f"val macro-F1 {r['mean']:.4f} ± {r['std']:.4f}", flush=True)

    for name in ARCHS:
        go(make_spec(name, name))
    best_arch = max(["A1", "A2", "A3"], key=lambda k: results[k]["mean"])
    print(f"\nBest architecture: {best_arch} ({results[best_arch]['mean']:.4f})")
    go(make_spec("A4", best_arch, "weighted"))
    go(make_spec("A5", best_arch, "smooth"))
    if results["A4"]["mean"] > results[best_arch]["mean"] and results["A5"]["mean"] > results[best_arch]["mean"]:
        go(make_spec("A6", best_arch, "weighted+smooth"))
    else:
        print("A6 skipped: class weights and label smoothing do not both beat the best architecture")
    return results, best_arch


def analyse(results, best_arch, base, device, compute):
    val_df = base["dfs"]["val"]
    y = val_df["label"].values
    content_len = np.minimum(bl.token_lengths(val_df["text"], base["tokenizer"]), bl.MAX_LENGTH) - 2
    P = {k: [r["val_pred"] for r in v["runs"]] for k, v in results.items()}

    # B0 = the sklearn baseline, refit with its selected config (deterministic, seconds)
    b0_sel = _baseline_selection()
    b0 = bl.make_logreg(b0_sel["C"], b0_sel["scaling"]).fit(base["pooled"]["train"][:, LAST],
                                                             base["dfs"]["train"]["label"].values)
    b0_pred = b0.predict(base["pooled"]["val"][:, LAST])

    rows, report = [], {"config": CONFIG, "versions": common.library_versions(), "device": str(device),
                        "best_arch": best_arch, "b0_selection": b0_sel, "variants": {}}
    m0 = compute_metrics(y, b0_pred)
    report["b0_val"] = m0
    rows.append({"variant": "B0 sklearn LR", "lr": "", "wd": "", "macro_f1": m0["macro_f1"],
                 "std": 0.0, "acc": m0["accuracy"], **m0["per_class_f1"],
                 "diff_vs_B1": None, "diff_ci": None, "p_not_better": None, "n_trainable": 4614,
                 "mean_epochs": None, "mean_train_time_s": None})
    for k, v in results.items():
        runs = v["runs"]
        diff = seed_avg_bootstrap(y, P[k], P["B1"]) if k != "B1" else None
        spec = runs[0]["spec"]
        info = {
            "spec": {kk: spec[kk] for kk in ("arch", "pooling", "layers", "loss")},
            "selected": {"lr": v["lr"], "wd": v["wd"]}, "grid": v["grid"],
            "val_macro_f1": {"mean": v["mean"], "std": v["std"]},
            "seed_avg_ci": seed_avg_bootstrap(y, P[k])["ci"],
            "summary": common.summarise_runs([r["val"] for r in runs]),
            "recall": {c: float(np.mean([recall_score(y, p, labels=[i], average="macro", zero_division=0)
                                         for p in P[k]])) for i, c in enumerate(LABELS)},
            "diff_vs_B1": diff, "length_buckets": length_buckets(y, P[k], content_len),
            "layer_weights_mean": (np.mean([r["layer_weights"] for r in runs], 0).tolist()
                                   if runs[0]["layer_weights"] else None),
            "layer_weights_std": (np.std([r["layer_weights"] for r in runs], 0, ddof=1).tolist()
                                  if runs[0]["layer_weights"] else None),
            "n_trainable": runs[0]["n_trainable"],
            "best_epochs": [r["best_epoch"] for r in runs],
            "mean_train_time_s": float(np.mean([r["train_time_s"] for r in runs])),
        }
        report["variants"][k] = info
        s = info["summary"]
        rows.append({"variant": k, "lr": v["lr"], "wd": v["wd"], "macro_f1": v["mean"], "std": v["std"],
                     "acc": s["accuracy"]["mean"], **{c: s["per_class_f1"][c]["mean"] for c in LABELS},
                     "diff_vs_B1": diff["value"] if diff else None,
                     "diff_ci": diff["ci"] if diff else None,
                     "p_not_better": diff["p_not_better"] if diff else None,
                     "n_trainable": info["n_trainable"], "mean_epochs": float(np.mean(info["best_epochs"])),
                     "mean_train_time_s": info["mean_train_time_s"]})
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "ablation_summary_val.csv", index=False)

    # H1: does attention pooling flatten the length curve?
    report["H1_length_interaction"] = {
        "A1_vs_B1": length_interaction(y, P["A1"], P["B1"], content_len),
        "A3_vs_A2": length_interaction(y, P["A3"], P["A2"], content_len),
    }
    lb = pd.DataFrame([{"variant": k, **r} for k in results for r in report["variants"][k]["length_buckets"]])
    lb.to_csv(OUT / "length_buckets_val.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for k in results:
        d = lb[lb["variant"] == k]
        ax.errorbar(d["bucket"], d["macro_f1_mean"], yerr=d["macro_f1_std"], marker="o", capsize=3, label=k)
    ax.set_xlabel("Tweet length (sub-word tokens)"); ax.set_ylabel("Val macro-F1 (mean ± std over seeds)")
    ax.set_title("Macro-F1 by tweet length"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "length_buckets_val.png", dpi=150); plt.close(fig)

    # H2: learned layer weights
    mix = {k: report["variants"][k] for k in results if report["variants"][k]["layer_weights_mean"]}
    if mix:
        fig, ax = plt.subplots(figsize=(7, 4))
        width = 0.8 / len(mix)
        for i, (k, info) in enumerate(mix.items()):
            ax.bar(np.arange(N_LAYERS) + i * width, info["layer_weights_mean"], width,
                   yerr=info["layer_weights_std"], capsize=2, label=k)
        ax.set_xticks(np.arange(N_LAYERS) + width * (len(mix) - 1) / 2, ["emb"] + [str(i) for i in range(1, 7)])
        ax.set_xlabel("Hidden state"); ax.set_ylabel("Softmax weight (mean ± std over seeds)")
        ax.set_title("Learned layer weights"); ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")
        fig.tight_layout(); fig.savefig(OUT / "layer_weights.png", dpi=150); plt.close(fig)

    # H3: per-class recall table
    pd.DataFrame([{"variant": k, **report["variants"][k]["recall"]} for k in results]).to_csv(
        OUT / "per_class_recall_val.csv", index=False)

    # Final advanced model: best mean val macro-F1 among A1-A6, then the simplest statistically tied one
    cands = [k for k in results if k != "B1"]
    best = max(cands, key=lambda k: results[k]["mean"])
    ties = {}
    for k in cands:
        d = seed_avg_bootstrap(y, P[best], P[k]) if k != best else {"value": 0.0, "ci": [0.0, 0.0]}
        ties[k] = {"diff_best_minus_k": d["value"], "ci": d["ci"], "tied": k == best or d["ci"][0] <= 0}
    final = min([k for k in cands if ties[k]["tied"]], key=lambda k: (COMPLEXITY[k], -results[k]["mean"]))
    report["final_selection"] = {"rule": "simplest variant statistically tied with the best (val, paired bootstrap)",
                                 "best_by_mean": best, "final": final, "comparisons": ties}
    report["final_model"] = final
    common.plot_confusion(np.tile(y, len(P[final])), np.concatenate(P[final]),
                          f"{final} (val, pooled over {len(P[final])} seeds)", OUT / f"confusion_matrix_val_{final}.png")
    common.save_errors(val_df, P[final][0], OUT / f"errors_val_{final}_seed{SEEDS[0]}.csv")

    # Attention: heat maps + most attended tokens (best attention variant, first seed)
    attn_variants = [k for k in results if results[k]["runs"][0]["spec"]["pooling"] == "attn"]
    if attn_variants:
        k = final if final in attn_variants else max(attn_variants, key=lambda a: results[a]["mean"])
        spec = results[k]["runs"][0]["spec"]
        model = Head(spec["pooling"], spec["layer_ids"], base["mu"], base["sd"]).to(device)
        model.load_state_dict(torch.load(results[k]["runs"][0]["state_path"]))
        feeder = feeders_for(dict(spec), base, device)["val"]
        pred, attn = predict(model, feeder, return_attention=True)
        enc = base["tokenizer"](val_df["text"].tolist(), truncation=True, max_length=bl.MAX_LENGTH)
        toks = [base["tokenizer"].convert_ids_to_tokens(ids) for ids in enc["input_ids"]]
        rng = np.random.default_rng(0)
        long_ = np.where(content_len > LONG_TWEET_TOKENS)[0]
        picks = []
        for ok in (True, False):
            pool = [i for i in long_ if (pred[i] == y[i]) == ok]
            picks += list(rng.choice(pool, min(N_HEATMAP_EXAMPLES, len(pool)), replace=False))
        plot_heatmaps([{"tokens": toks[i], "weights": attn[i], "true": LABELS[y[i]], "pred": LABELS[pred[i]]}
                       for i in picks], OUT / f"attention_heatmaps_{k}.png",
                      f"{k} attention (seed {SEEDS[0]}): first {N_HEATMAP_EXAMPLES} correct, then misclassified")
        top = pd.Series([toks[i][int(np.argmax(attn[i]))] for i in range(len(y))]).value_counts()
        top.head(30).rename_axis("token").reset_index(name="n_argmax").to_csv(
            OUT / f"attention_top_tokens_{k}.csv", index=False)
        special = float(np.mean([toks[i][int(np.argmax(attn[i]))] in ("[CLS]", "[SEP]") for i in range(len(y))]))
        report["attention"] = {"variant": k, "share_argmax_on_special_tokens": special,
                               "top_tokens": top.head(15).to_dict()}

    report["compute"] = {**compute, "hardware": {"device": str(device), **common.hardware_info()}}
    if EVALUATE_ON_TEST:
        report["test"] = evaluate_test(results, list(results), base, device)
    with open(OUT / "results.json", "w") as f:
        json.dump(report, f, indent=2, default=str)

    with pd.option_context("display.width", 250, "display.precision", 4, "display.max_columns", 30):
        print("\n=== Ablation summary (validation, mean over seeds) ===")
        print(summary.drop(columns=["diff_ci"]).to_string(index=False))
    for name, r in report["H1_length_interaction"].items():
        t = r["new_x_log_len"]
        print(f"H1 {name}: interaction coef {t['coef']:+.3f} [{t['ci'][0]:+.3f}, {t['ci'][1]:+.3f}], p={t['p_value']:.2g}")
    for k, info in mix.items():
        print(f"H2 {k} layer weights:", " ".join(f"{w:.2f}" for w in info["layer_weights_mean"]))
    print("H3 recall love/surprise:", "  ".join(
        f"{k}: {report['variants'][k]['recall']['love']:.3f}/{report['variants'][k]['recall']['surprise']:.3f}"
        for k in results))
    if "attention" in report:
        print(f"Attention ({report['attention']['variant']}): argmax on [CLS]/[SEP] "
              f"{100 * report['attention']['share_argmax_on_special_tokens']:.1f}%; top tokens "
              f"{list(report['attention']['top_tokens'])[:10]}")
    print(f"Final advanced model: {final}.  Saved to {OUT}")


def evaluate_test(results, names, base, device):
    """One-shot test evaluation of the given variants (every seed of the selected grid point).
    Model selection is already finished on validation; nothing here feeds back into it."""
    y = base["dfs"]["test"]["label"].values
    content_len = np.minimum(bl.token_lengths(base["dfs"]["test"]["text"], base["tokenizer"]), bl.MAX_LENGTH) - 2
    out, P = {}, {}
    for k in names:
        preds = []
        for r in results[k]["runs"]:
            spec = r["spec"]
            model = Head(spec["pooling"], spec["layer_ids"], base["mu"], base["sd"]).to(device)
            model.load_state_dict(torch.load(r["state_path"]))
            preds.append(predict(model, feeders_for(dict(spec), base, device)["test"]))
        P[k] = preds
        out[k] = {"summary": common.summarise_runs([compute_metrics(y, p) for p in preds]),
                  "seed_avg_ci": seed_avg_bootstrap(y, preds)["ci"],
                  "recall": {c: float(np.mean([recall_score(y, p, labels=[i], average="macro", zero_division=0)
                                               for p in preds])) for i, c in enumerate(LABELS)},
                  "length_buckets": length_buckets(y, preds, content_len)}
        common.plot_confusion(np.tile(y, len(preds)), np.concatenate(preds), f"{k} (test, pooled over seeds)",
                              OUT / f"confusion_matrix_test_{k}.png")
        np.save(OUT / f"test_preds_{k}.npy", np.stack(preds))
    pairs = [(k, "B1") for k in names if k != "B1"] + [("A3", "A1"), ("A3", "A2"), ("A1", "A2"),
                                                       ("A4", "A3"), ("A5", "A3")]
    out["paired_comparisons"] = {f"{a}-{b}": seed_avg_bootstrap(y, P[a], P[b])
                                 for a, b in pairs if a in P and b in P}
    out["H1_length_interaction"] = {f"{a}_vs_{b}": length_interaction(y, P[a], P[b], content_len)
                                    for a, b in (("A1", "B1"), ("A3", "A2")) if a in P and b in P}
    return out


def _baseline_selection():
    """Selected (scaling, C) of the most recent baseline run, so B0 is exactly the reported baseline."""
    runs = sorted((SCRIPT_DIR / bl.OUTPUT_DIR).glob(f"{bl.RUN_NAME}*/results.json"),
                  key=lambda p: p.stat().st_mtime)
    for p in reversed(runs):
        sel = json.loads(p.read_text()).get("baseline", {}).get("selected")
        if sel:
            return {**sel, "from": str(p.parent.name)}
    raise RuntimeError("no tuned baseline run found: run baseline.py first")


def main():
    analyze_only = "--analyze" in sys.argv
    OUT.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(exist_ok=True)
    device = common.get_device(DEVICE)
    print("Device:", device, "|", common.hardware_info())
    base = build_data(device, need_tokens=True)   # memory-mapped: loading is instant
    t0 = time.time()
    if analyze_only:
        results = {k: select_grid_point(k) for k in list(ARCHS) + list(LOSS_VARIANTS)
                   if any(RUNS.glob(f"{k}_lr*.json"))}
        best_arch = max(["A1", "A2", "A3"], key=lambda k: results[k]["mean"])
    else:
        results, best_arch = train_all(base, device)
    compute = {"train_session_time_s": round(time.time() - t0, 1),
               "token_cache": {s: v[2] for s, v in base["tokens"].items()},
               "pooled_extraction": base["extract"]}
    analyse(results, best_arch, base, device, compute)


if __name__ == "__main__":
    main()
