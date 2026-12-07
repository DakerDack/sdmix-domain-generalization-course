# Stage C analysis entry points

All commands run from the repository root with the approved config:

```bash
RELEASE=configs/experiments/stage_b_final.v2.approved.json
```

The approved config must be `status=FROZEN` and `gate=G2_APPROVED`. The scripts
never train, tune, or select on target data.

## 1. Export target NPZ (after tag `g2-method-v2-coral` and data audit)

```bash
python -m analysis.export_target \
  --target pamap2 --release "$RELEASE" \
  --output data/processed/final/pamap2.npz \
  --manifest artifacts/results/summary/target_manifest_pamap2.json

python -m analysis.export_target \
  --target uci_har --release "$RELEASE" \
  --output data/processed/final/uci_har.npz \
  --manifest artifacts/results/summary/target_manifest_uci_har.json
```

Expected: UCI-HAR 30 subjects / 10299 windows; PAMAP2 8 subjects / 7199 windows.
The manifest records the NPZ SHA256, subject/window/class counts and source archive
fingerprint. No target normalization is fitted.

## 2. Source-only formal training (54 runs)

The existing frozen runner already loops all methods and seeds from the config:

```bash
python -m src.training.run uci_har_to_pamap2 --config "$RELEASE" \
  --output artifacts/results/checkpoints/g2_v1
python -m src.training.run pamap2_to_uci_har --config "$RELEASE" \
  --output artifacts/results/checkpoints/g2_v1
```

Run each direction on one reference machine/job. Expected 9 methods x 3 seeds =
27 runs per direction. Do not mix methods/seeds across machines.

## 3. Target evaluation

```bash
python -m analysis.evaluate_cnn_targets \
  --checkpoints artifacts/results/checkpoints/g2_v1 \
  --targets data/processed/final \
  --release "$RELEASE" \
  --output artifacts/results/raw

python -m analysis.evaluate_rf_targets \
  --targets data/processed/final \
  --release "$RELEASE" \
  --output artifacts/results/raw
```

`evaluate_cnn_targets.py` calls the frozen `src.training.predict` gate; it
refuses anything except `FROZEN + G2_APPROVED`. `evaluate_rf_targets.py` uses the
Stage A frozen RF candidate and source-fitted normalization.

## 4. Aggregation and paired bootstrap

```bash
python -m analysis.statistics --kind cnn \
  --raw-root artifacts/results/raw \
  --out artifacts/results/summary/statistics_cnn.json \
  --csv artifacts/results/summary/metrics_cnn.csv

python -m analysis.statistics --kind rf --methods random_forest --comparisons '' \
  --raw-root artifacts/results/raw \
  --out artifacts/results/summary/statistics_rf.json \
  --csv artifacts/results/summary/metrics_rf.csv
```

Primary comparisons: `sdmix - mixup` and `selected_extension - sdmix`
(per-direction selected extension from the frozen G2 config). Bootstrap:
10000 paired subject resamples, seed 20261204, 95% percentile CI. Seeds are not
treated as independent subjects; overlapping windows are not independent.

## 5. Report tables and figures

```bash
python -m analysis.collect \
  --train-root artifacts/results/checkpoints/g2_v1 \
  --raw-root artifacts/results/raw \
  --summary-root artifacts/results/summary \
  --out artifacts/results/summary/formal_summary.json \
  --run-id 47784913469

python -m analysis.figures \
  --summary artifacts/results/summary/formal_summary.json \
  --stats artifacts/results/summary/statistics_cnn.json \
  --out artifacts/figures \
  --run-id 47784913469
```

`collect.py` joins source validation, target metrics, per-class/subject results and
resources into one reviewed summary and five CSV tables. `figures.py` generates
fig1-fig9 and `figure_manifest.json` from that summary; no hand-edited numbers.

## 6. Outputs

- `artifacts/results/summary/target_manifest_*.json`
- `artifacts/results/summary/statistics_cnn.json`, `metrics_cnn.csv`
- `artifacts/results/summary/statistics_rf.json`, `metrics_rf.csv`
- `artifacts/results/summary/formal_summary.json` and `table_*.csv`
- `artifacts/figures/fig1..fig9` and `figure_manifest.json`
- `artifacts/results/raw/` and `artifacts/results/checkpoints/` are gitignored;
  only small reviewed summaries and figures are committed.
