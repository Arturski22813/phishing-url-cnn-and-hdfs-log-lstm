# DLC Assignment 2 · Operation Night Shift

**Team BelgibaevGayarov: Artur Belgibaev, Aibar Gayarov (CS-2404)** · Deep Learning in Cybersecurity · Astana IT University

Report: `DLC_A2_BelgibaevGayarov_report.pdf`. All notebooks were executed in Google Colab (GPU) and are saved with their outputs.

Two detectors for a SOC: a character-level CNN for phishing URLs (PhiUSIIL) and an LSTM for anomalous HDFS log blocks (Loghub HDFS_v1), plus a red-team test and a scoring tool.

## Where to put the data (not included)

```
data/PhiUSIIL_Phishing_URL_Dataset.csv            UCI dataset 967
data/hdfs/Event_traces.csv                         HDFS_v1.zip -> preprocessed/
data/hdfs/anomaly_label.csv                        HDFS_v1.zip -> preprocessed/
data/hdfs/HDFS.log_templates.csv                   HDFS_v1.zip -> preprocessed/
```
Any sub-folder of `data/` works: files are found by name.

## Run order

| Notebook | Task | What it does |
|---|---|---|
| `01_urls_baseline` | 1 | class comparison, domain-grouped 70/15/15 split, TF-IDF baseline, format check |
| `02_char_cnn` | 2 | char-CNN, training, threshold on validation, single test evaluation |
| `03_redteam` | 3 | scores `redteam_urls.csv` with the CNN |
| `04_hdfs_rnn` | 4 | 150k-block sample, split, count baseline, LSTM, unseen sequences, order test, examples |
| `05_handover` | 5 | runs `predict.py` on both files, forecast, writes exact `requirements.txt` |

Each notebook depends on the files written by the previous ones (`outputs/`, `models/`). All seeds are 42.

**Google Colab:** put this folder in Google Drive as `MyDrive/DLC_A2_Belgibaev` (or change ROOT in the first cell), open each notebook, choose *Runtime → Change runtime type → GPU*, then *Run all*. The first cell mounts Drive and switches to the folder. **Locally:** `pip install -r requirements.txt`, then run the notebooks from `notebooks/` in order.

## Scoring tool

```
python predict.py redteam_urls.csv outputs/redteam_predict.csv        # column `url` -> Char-CNN
python predict.py outputs/sample_blocks.csv outputs/blocks_predict.csv  # column `events` -> LSTM
python predict.py input.csv output.csv --model tfidf                  # or counts: the baselines
```
Adds `score` (0 to 1) and `alert` (score ≥ validation threshold). URLs are handled as strings only.

## Files

`src/dlc.py` models, encoding, training loop and metrics · `models/` cnn.pt, rnn.pt, tfidf_lr.joblib, count_lr.joblib, thresholds.json · `outputs/` splits, scores, results_0X.json, red-team outputs · `figures/` plots.
