# G3 formal-run evidence archive (run 47784913469)

This directory permanently preserves the lightweight, reviewable outputs of the
**first formal Stage C run**, without raw datasets, target NPZ, model weights or
credentials.

- Formal run: `47784913469` (GitHub Actions, all jobs success)
- Head: `e581eda97bb290f7b8e111dadfd97c1563233645`
- G2 tag: `g2-method-v2-coral` -> `1df3ca828ed201c3baddfcbdf8e1e613dab273cf`
- Approved config SHA256: `9e95c468cdecf7e0ee3ba80af5309fa8d5b4ab24ccdc6131355cbb430a526264`
- Date: 2026-12-07

## Contents

- `targets/cnn/<direction>/<method>/<seed>.json`: 54 target result JSONs
  (9 methods x 3 seeds x 2 directions), each with overall/subject/class metrics,
  confusion matrix, checkpoint and target-bundle hashes.
- `targets/rf/<direction>/random_forest/<seed>.json`: 6 frozen Stage A RF target
  result JSONs.
- `source/<direction>/<method>/<seed>/result.json`: 54 source-only training result
  JSONs (source validation metrics, resources, normalization, provenance).
- `target_manifests/target_manifest_*.json`: target composition and SHA records.
- `evidence.sha256`: SHA256 of every file above (relative paths).

The archived JSONs contain metrics, configuration/provenance hashes and
dataset subject identifiers only. They do **not** contain raw sensor arrays,
target NPZ files, model checkpoints, personal identifiers, tokens or keys.
`grep` audit for token/password/secret/private-key/local-home/authorization
strings returned no matches.

## Separate runs (not used for formal tables)

- `47788556177`: independent validation; UCI->PAMAP2 metrics identical, PAMAP2->UCI
  varies by 0-4.08 pp; negative conclusion unchanged.
- `47790198985`: another PR-triggered validation; not used for formal tables.
- Failed/aborted: `47783506562` (torch import order), `47783669018` (target direction
  mapping), `47786942306` (committed-manifest preservation conflict).

The committed `artifacts/results/summary/` and `artifacts/figures/` are built from
run `47784913469`. Later validation runs do not overwrite them.

## Regeneration (offline, no target access)

From the repository root:

```bash
python -m analysis.statistics --kind cnn \
  --raw-root artifacts/results/g3_v1/targets \
  --out artifacts/results/summary/statistics_cnn.json \
  --csv artifacts/results/summary/metrics_cnn.csv
python -m analysis.statistics --kind rf --methods random_forest --comparisons '' \
  --raw-root artifacts/results/g3_v1/targets \
  --out artifacts/results/summary/statistics_rf.json \
  --csv artifacts/results/summary/metrics_rf.csv
python -m analysis.collect \
  --train-root artifacts/results/g3_v1/source \
  --raw-root artifacts/results/g3_v1/targets \
  --summary-root artifacts/results/summary \
  --out artifacts/results/summary/formal_summary.json \
  --run-id 47784913469
python -m analysis.figures \
  --summary artifacts/results/summary/formal_summary.json \
  --stats artifacts/results/summary/statistics_cnn.json \
  --out artifacts/figures --run-id 47784913469
```

The source/target data and checkpoints are not required for these offline
regenerations; they are needed only to repeat training/inference under an
explicitly authorized target run.
