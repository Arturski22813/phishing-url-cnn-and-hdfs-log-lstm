"""Shared code for DLC Assignment 2: paths, seeds, metrics, URL and log encoding, models, training."""
import json, os, random, re, time, copy
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve

SEED = 42
DATA, MODELS, OUT, FIG = Path("data"), Path("models"), Path("outputs"), Path("figures")
HDFS_SAMPLE = 150_000          # stratified sample of blocks required by the brief
MAX_EPOCHS, PATIENCE, BATCH, LR = 10, 2, 256, 1e-3
if os.environ.get("DLC_SMOKE"):   # quick pipeline test on tiny synthetic data, never used for results
    HDFS_SAMPLE, MAX_EPOCHS = 3_000, 2
for d in (MODELS, OUT, FIG):
    d.mkdir(exist_ok=True)


def seed_all(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def find(name):
    """First file with this name anywhere under data/."""
    hits = sorted(DATA.rglob(name))
    if not hits:
        raise FileNotFoundError(f"{name} not found under {DATA.resolve()} - see README.md")
    return hits[0]


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def update_json(path, **kw):
    p = Path(path); d = json.loads(p.read_text()) if p.exists() else {}
    d.update(kw); save_json(d, p); return d


# ---------------------------------------------------------------- metrics
def best_f1_threshold(y, p):
    """Threshold with the highest F1 (used on validation only)."""
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-12)
    return float(th[int(np.argmax(f1))])


def metrics(y, p, thr):
    y = np.asarray(y); d = (np.asarray(p) >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, d, labels=[0, 1]).ravel()
    prec = tp / (tp + fp) if tp + fp else 0.0; rec = tp / (tp + fn) if tp + fn else float("nan")
    return {"n": int(len(y)), "positives": int(y.sum()),
            "pr_auc": float(average_precision_score(y, p)) if 0 < y.sum() < len(y) else float("nan"),
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0, "precision": prec, "recall": rec,
            "fpr": fp / (fp + tn) if fp + tn else float("nan"), "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


# ---------------------------------------------------------------- URLs
def normalise_url(u):
    """Format check: lower-case, drop http:// or https://, a leading www. and a trailing /."""
    u = str(u).strip().lower()
    u = re.sub(r"^https?://", "", u); u = re.sub(r"^www\.", "", u)
    return re.sub(r"/$", "", u)


def build_char_vocab(urls):
    """0 = padding, 1 = unknown, then every character seen in the training URLs."""
    chars = sorted(set("".join(urls)))
    return {c: i + 2 for i, c in enumerate(chars)}


def encode_chars(urls, stoi, L):
    X = np.zeros((len(urls), L), dtype=np.int64)
    for i, u in enumerate(urls):
        ids = [stoi.get(c, 1) for c in str(u)[:L]]
        X[i, :len(ids)] = ids
    return torch.from_numpy(X)


class CharCNN(nn.Module):
    """Embedding(V, 32) -> Conv1d(k=5, 128) -> ReLU -> global max pool -> Dropout(0.3) -> Linear -> 1 logit."""
    def __init__(self, vocab_size, emb=32, filters=128, kernel=5, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.conv = nn.Conv1d(emb, filters, kernel_size=kernel)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(filters, 1)

    def forward(self, x):                       # x: (batch, L) character ids
        h = self.emb(x).transpose(1, 2)         # (batch, 32, L)
        h = torch.relu(self.conv(h))            # (batch, 128, L-4)
        h = h.max(dim=2).values                 # global max pooling over positions
        return self.out(self.drop(h)).squeeze(1)


# ---------------------------------------------------------------- logs
def parse_events(s):
    """'[E5,E22,E5]', 'E5 E22 E5' or 'E5,E22' -> ['E5', 'E22', 'E5']."""
    return re.findall(r"E\d+", str(s))


def build_event_vocab(seqs):
    ev = sorted({e for s in seqs for e in s}, key=lambda e: int(e[1:]))
    return {e: i + 2 for i, e in enumerate(ev)}


def encode_events(seqs, stoi, L):
    X = np.zeros((len(seqs), L), dtype=np.int64); lens = np.zeros(len(seqs), dtype=np.int64)
    for i, s in enumerate(seqs):
        ids = [stoi.get(e, 1) for e in s[:L]] or [1]
        X[i, :len(ids)] = ids; lens[i] = len(ids)
    return torch.from_numpy(X), torch.from_numpy(lens)


def log1p_sparse(X):
    """log(1 + count) for the count baseline (keeps very long blocks from dominating)."""
    return X.log1p()


class EventRNN(nn.Module):
    """Embedding(E, 16) -> one LSTM layer (64 units, packed) -> last hidden state -> Linear -> 1 logit."""
    def __init__(self, n_events, emb=16, hidden=64):
        super().__init__()
        self.emb = nn.Embedding(n_events, emb, padding_idx=0)
        self.rnn = nn.LSTM(emb, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x, lengths):              # x: (batch, L) event ids, lengths: true lengths
        packed = nn.utils.rnn.pack_padded_sequence(self.emb(x), lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h, _) = self.rnn(packed)            # h: (1, batch, 64), state after the last real event
        return self.out(h[-1]).squeeze(1)


# ---------------------------------------------------------------- training
def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def predict_proba(model, inputs, batch=4096):
    model.eval(); dev = next(model.parameters()).device; out = []
    for i in range(0, len(inputs[0]), batch):
        out.append(torch.sigmoid(model(*[t[i:i + batch].to(dev) for t in inputs])).cpu())
    return torch.cat(out).numpy()


def train(model, train_inputs, y_train, val_inputs, y_val, max_epochs=None, patience=PATIENCE, batch=BATCH, lr=LR):
    """BCEWithLogits(pos_weight = neg/pos on train), Adam, early stopping on validation PR-AUC, best checkpoint restored."""
    max_epochs = max_epochs or MAX_EPOCHS
    seed_all(); dev = device(); model.to(dev)
    yt = torch.tensor(np.array(y_train), dtype=torch.float32); yv = np.array(y_val)
    pos_weight = torch.tensor(float((yt == 0).sum() / (yt == 1).sum()), device=dev)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(SEED)
    hist, best, best_state, bad, t0 = [], -1.0, None, 0, time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train(); total, nb = 0.0, 0
        for idx in torch.randperm(len(yt), generator=g).split(batch):
            opt.zero_grad()
            loss = crit(model(*[t[idx].to(dev) for t in train_inputs]), yt[idx].to(dev))
            loss.backward(); opt.step(); total += loss.item(); nb += 1
        p = predict_proba(model, val_inputs)
        with torch.no_grad():
            vl = crit(torch.logit(torch.as_tensor(p, device=dev).clamp(1e-7, 1 - 1e-7)), torch.as_tensor(yv, dtype=torch.float32, device=dev)).item()
        ap = average_precision_score(yv, p)
        hist.append({"epoch": epoch, "train_loss": total / nb, "val_loss": vl, "val_pr_auc": ap, "seconds": time.perf_counter() - t0})
        print(f"epoch {epoch:2d}  train loss {total / nb:.4f}  val loss {vl:.4f}  val PR-AUC {ap:.5f}")
        if ap > best:
            best, best_state, bad = ap, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                print(f"early stop: no improvement for {patience} epochs"); break
    model.load_state_dict(best_state)
    info = {"history": hist, "best_epoch": int(np.argmax([h["val_pr_auc"] for h in hist])) + 1,
            "best_val_pr_auc": best, "train_seconds": time.perf_counter() - t0, "device": str(dev)}
    print(f"best epoch {info['best_epoch']}, val PR-AUC {best:.5f}, {info['train_seconds']:.0f} s on {dev}")
    return model, info


def plot_curves(hist, title, path):
    import matplotlib.pyplot as plt
    e = [h["epoch"] for h in hist]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].plot(e, [h["train_loss"] for h in hist], "o-", label="train"); ax[0].plot(e, [h["val_loss"] for h in hist], "o-", label="validation")
    ax[0].set_title(f"{title}: loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(e, [h["val_pr_auc"] for h in hist], "o-", color="C2"); ax[1].set_title(f"{title}: validation PR-AUC"); ax[1].set_xlabel("epoch")
    b = int(np.argmax([h["val_pr_auc"] for h in hist])); ax[1].plot(e[b], hist[b]["val_pr_auc"], "*", ms=14, color="C3", label="kept checkpoint"); ax[1].legend()
    for a in ax: a.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.show()
