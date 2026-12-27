# Phishing URL Char-CNN and HDFS Log LSTM

**Deep Learning in Cybersecurity · Astana IT University · Assignment 2 (Operation Night Shift)**

Team **BelgibaevGayarov**: **Artur Belgibaev**, **Aibar Gayarov** (CS-2404)<br>
Instructor: Tulenov Beibarys<br>
28 December 2026

[![Colab](https://img.shields.io/badge/Colab-Task%201%20URLs-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/Arturski22813/phishing-url-cnn-and-hdfs-log-lstm/blob/main/notebooks/01_urls_baseline.ipynb)
[![Colab](https://img.shields.io/badge/Colab-Task%202%20Char--CNN-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/Arturski22813/phishing-url-cnn-and-hdfs-log-lstm/blob/main/notebooks/02_char_cnn.ipynb)
[![Colab](https://img.shields.io/badge/Colab-Task%203%20Red%20team-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/Arturski22813/phishing-url-cnn-and-hdfs-log-lstm/blob/main/notebooks/03_redteam.ipynb)
[![Colab](https://img.shields.io/badge/Colab-Task%204%20LSTM-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/Arturski22813/phishing-url-cnn-and-hdfs-log-lstm/blob/main/notebooks/04_hdfs_rnn.ipynb)
[![Colab](https://img.shields.io/badge/Colab-Task%205%20Handover-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/Arturski22813/phishing-url-cnn-and-hdfs-log-lstm/blob/main/notebooks/05_handover.ipynb)
<br>
[![Report](https://img.shields.io/badge/Report-PDF-1F6FEB)](DLC_A2_BelgibaevGayarov_report.pdf)
![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.14-EE4C2C?logo=pytorch&logoColor=white)
![Run](https://img.shields.io/badge/executed%20on-Google%20Colab%20GPU-555555?logo=googlecolab)

---

Two detectors for a university SOC: a character-level CNN that flags phishing URLs (PhiUSIIL) and an LSTM that flags anomalous HDFS storage blocks from their log events (Loghub HDFS_v1). We also attack our own URL detector and hand both models over as a command-line tool.

## Results (test splits, seed 42)

| Detector | Test PR-AUC | F1 | FPR | Baseline PR-AUC |
|---|---|---|---|---|
| Char-CNN, URLs from unseen domains | **0.9989** | 0.9975 | 0.020% | TF-IDF + LogReg 0.9988 |
| LSTM, all HDFS test blocks | **0.9990** | 0.9871 | 0.037% | Counts + LogReg 0.9938 |
| LSTM, blocks with unseen event sequences | **0.9929** | 0.9670 | 0.724% | Counts + LogReg 0.9716 |

Main findings:

- **The URL data has a shortcut.** Every legitimate URL in PhiUSIIL is a bare home page (`https://www.` + domain, nothing after it). Normalising the format lowers the baseline's validation PR-AUC from 0.9992 to 0.9450.
- **The red team fooled the CNN 10 times out of 10.** `https://www.paypal-verify.com` scores 0.007; adding one `/` raises it to 1.000.
- **The LSTM uses event order.** Shuffling the events in each test block drops its PR-AUC from 0.999 to 0.060; the count model is unaffected by construction.

## Notebooks (executed, with all outputs)

All five notebooks were run in Google Colab on a GPU and saved with their outputs, execution counters and training logs. Opening them on GitHub, Colab or nbviewer shows these saved results without running anything.

| Notebook | Task | Open | What is inside |
|---|---|---|---|
| `01_urls_baseline.ipynb` | 1 | [GitHub](notebooks/01_urls_baseline.ipynb) · [Colab](https://colab.research.google.com/github/Arturski22813/phishing-url-cnn-and-hdfs-log-lstm/blob/main/notebooks/01_urls_baseline.ipynb) · [nbviewer](https://nbviewer.org/github/Arturski22813/phishing-url-cnn-and-hdfs-log-lstm/blob/main/notebooks/01_urls_baseline.ipynb) | Class comparison, shortcut search, domain-grouped 70/15/15 split (0 shared domains), TF-IDF baseline, format check |
| `02_char_cnn.ipynb` | 2 | [GitHub](notebooks/02_char_cnn.ipynb) · [Colab](https://colab.research.google.com/github/Arturski22813/phishing-url-cnn-and-hdfs-log-lstm/blob/main/notebooks/02_char_cnn.ipynb) · [nbviewer](https://nbviewer.org/github/Arturski22813/phishing-url-cnn-and-hdfs-log-lstm/blob/main/notebooks/02_char_cnn.ipynb) | Char-CNN (22,881 parameters), training with early stopping, validation threshold, single test evaluation |
| `03_redteam.ipynb` | 3 | [GitHub](notebooks/03_redteam.ipynb) · [Colab](https://colab.research.google.com/github/Arturski22813/phishing-url-cnn-and-hdfs-log-lstm/blob/main/notebooks/03_redteam.ipynb) · [nbviewer](https://nbviewer.org/github/Arturski22813/phishing-url-cnn-and-hdfs-log-lstm/blob/main/notebooks/03_redteam.ipynb) | 10 hand-written URLs scored by the CNN, shortcut probe |
| `04_hdfs_rnn.ipynb` | 4 | [GitHub](notebooks/04_hdfs_rnn.ipynb) · [Colab](https://colab.research.google.com/github/Arturski22813/phishing-url-cnn-and-hdfs-log-lstm/blob/main/notebooks/04_hdfs_rnn.ipynb) · [nbviewer](https://nbviewer.org/github/Arturski22813/phishing-url-cnn-and-hdfs-log-lstm/blob/main/notebooks/04_hdfs_rnn.ipynb) | 150k-block sample, seen/unseen sequences, count baseline, LSTM, order test, three explained blocks |
| `05_handover.ipynb` | 5 | [GitHub](notebooks/05_handover.ipynb) · [Colab](https://colab.research.google.com/github/Arturski22813/phishing-url-cnn-and-hdfs-log-lstm/blob/main/notebooks/05_handover.ipynb) · [nbviewer](https://nbviewer.org/github/Arturski22813/phishing-url-cnn-and-hdfs-log-lstm/blob/main/notebooks/05_handover.ipynb) | `predict.py` on both case files, forecast with bootstrap intervals, exact package versions |

Every number in the report comes from these notebooks and from `outputs/results_0*.json`.

## Scoring tool

```
python predict.py redteam_urls.csv out.csv          # column `url`    -> Char-CNN
python predict.py outputs/sample_blocks.csv out.csv # column `events` -> LSTM, e.g. "E5 E22 E5 E11 E9"
python predict.py input.csv out.csv --model tfidf   # or --model counts: the baselines
```
The tool adds `score` (0 to 1) and `alert` (score ≥ the validation threshold). URLs are handled as strings only: nothing is opened or resolved.

## Re-running

1. Data (not included): `PhiUSIIL_Phishing_URL_Dataset.csv` (UCI dataset 967) and `Event_traces.csv`, `anomaly_label.csv`, `HDFS.log_templates.csv` from `HDFS_v1.zip → preprocessed/` (Loghub, Zenodo). Put them anywhere under `data/`.
2. **Colab:** copy the repository to Google Drive as `MyDrive/DLC_A2_Belgibaev` (or change `ROOT` in the first cell), choose *Runtime → GPU* and *Run all* in notebooks 01 → 05. **Locally:** `pip install -r requirements.txt` and run the notebooks in the same order.

## Repository

```
notebooks/   01–05, executed
src/dlc.py   models (CharCNN, EventRNN), encoding, training loop, metrics
predict.py   scoring tool
models/      cnn.pt, rnn.pt, tfidf_lr.joblib, count_lr.joblib, thresholds.json (3.3 MB)
outputs/     splits, test scores, results_0*.json, red-team and case-file outputs
figures/     plots used in the report
```

## AI use

Generative AI (Claude, Anthropic) was used for code and report drafting; see Appendix B of the report.
