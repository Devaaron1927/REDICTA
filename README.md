# REDICTA

A reproducible household microfinance take-up project for the Banerjee et al. rural Indian villages data set.

## Goal

Estimate household-level take-up using a transparent evaluation protocol with whole-village holdout folds, and compare:

- tabular baselines
- graph neural baselines
- a simplified relation-aware message-passing model inspired by the RSP paper

The project is intentionally designed for honest comparison rather than chasing a paper-specific target.

## Data contract

The processed graph bundle is built from the raw Banerjee replication files under `data/raw/banerjee/datav4.0/Data` and saved as `data/processed/villages.pt`.

Important constraints:

- household-level rows are aligned by `village` and `adjmatrix_key`
- one duplicate row in the raw individual-data file is removed before aggregation
- missing sentinel values such as `-999`, `-888`, and related codes are treated as missing, not as valid numeric values
- village-level CV is used: all households from the same village stay in the same fold

## Setup

```bash
python -m pip install -r requirements.txt
# or use the project's conda environment
conda env create -f environment.yml
conda activate REDICTA
```

## Reproduction

```bash
# build processed graph files if needed
python src/data/graph_builder.py data/raw/banerjee/datav4.0/Data

# run the richer tabular benchmark
python src/baselines_tabular_v2.py

# run the graph-model checks
python -m pytest -q tests/test_graph.py tests/test_models.py
```

## Current benchmark summary

The validated village-level benchmark from `reports/baselines_tabular_v2.txt` is:

- labeled households: 10618
- villages: 49
- prevalence: 0.173
- best tabular result: XGBoost + neighbor-mean features
  - AUROC: 0.628 ± 0.004
  - AUPRC: 0.257 ± 0.004
  - per-village AUROC: 0.621 ± 0.005

The biggest gain came from the degree and neighbor-mean features, while the raw household aggregate features alone were not enough to improve over the base covariates.

## Notes

- The code keeps cross-village leakage out of the evaluation protocol.
- The raw data is large and intentionally handled through explicit validation steps before modeling.
- The task sequence is: tabular ceiling, graph baselines, then RSP-style ablations.
