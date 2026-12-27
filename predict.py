"""Score new URLs or HDFS log blocks with the saved detectors.

    python predict.py INPUT.csv OUTPUT.csv [--model cnn|tfidf|rnn|counts]

INPUT has a column `url` (one URL per row) or `events` (event IDs of one block, e.g. "E5 E22 E5 E11 E9").
OUTPUT is the same table with two new columns: score (0 to 1) and alert (1 if score >= validation threshold).
URLs are treated as strings only: nothing is opened or resolved.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch, joblib

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.dlc import CharCNN, EventRNN, encode_chars, encode_events, parse_events, predict_proba, log1p_sparse  # noqa: F401 (log1p_sparse is needed to unpickle the count baseline)

M = ROOT / "models"


def score_urls(urls, model):
    if model == "tfidf":
        b = joblib.load(M / "tfidf_lr.joblib"); return b["model"].predict_proba(b["vectorizer"].transform(urls))[:, 1], b["threshold"]
    ck = torch.load(M / "cnn.pt", map_location="cpu")
    net = CharCNN(len(ck["chars"]) + 2); net.load_state_dict(ck["state_dict"])
    return predict_proba(net, [encode_chars(urls, {c: i + 2 for i, c in enumerate(ck["chars"])}, ck["L"])]), ck["threshold"]


def score_events(seqs, model):
    if model == "counts":
        b = joblib.load(M / "count_lr.joblib"); return b["model"].predict_proba([" ".join(s) for s in seqs])[:, 1], b["threshold"]
    ck = torch.load(M / "rnn.pt", map_location="cpu")
    net = EventRNN(len(ck["events"]) + 2); net.load_state_dict(ck["state_dict"])
    X, lens = encode_events(seqs, {e: i + 2 for i, e in enumerate(ck["events"])}, ck["L"])
    return predict_proba(net, [X, lens]), ck["threshold"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input"); ap.add_argument("output"); ap.add_argument("--model", choices=["cnn", "tfidf", "rnn", "counts"])
    a = ap.parse_args()
    df = pd.read_csv(a.input)
    cols = {c.strip().lower(): c for c in df.columns}
    if "url" in cols:
        score, thr = score_urls(df[cols["url"]].fillna("").astype(str).tolist(), a.model or "cnn"); kind = "url"
    elif "events" in cols:
        score, thr = score_events([parse_events(s) for s in df[cols["events"]]], a.model or "rnn"); kind = "events"
    else:
        sys.exit("input needs a column named 'url' or 'events'")
    df["score"] = np.round(score, 6); df["alert"] = (score >= thr).astype(int)
    df.to_csv(a.output, index=False)
    print(f"{len(df)} rows ({kind}), model {a.model or ('cnn' if kind == 'url' else 'rnn')}, threshold {thr:.4f}: {int(df.alert.sum())} alerts -> {a.output}")


if __name__ == "__main__":
    main()
