# Project decisions

## 1. Use village-level holdout folds

All experiments use a whole-village split rather than random household splits. This avoids leakage from the same village being represented in both train and test sets.

## 2. Treat raw sentinel values as missing data

Values such as `-999`, `-888`, and related codes are treated as missing before aggregation or modeling. This is necessary because the raw Banerjee data encodes missingness with special negative integers.

## 3. Keep the feature ladder honest

The tabular ladder is built as a sequence of feature sets:

- A: raw household covariates
- B: raw covariates + individual-level household aggregates
- C: features + degree information
- D: features + neighbor means

This makes it possible to attribute performance gains to specific graph structure features rather than to hidden design choices.

## 4. Compare models under the same evaluation protocol

The same village splits, seeds, and metrics are used across models so the final comparison is interpretable.

## 5. RSP-style model is intentionally simplified

The project uses a lightweight relation-aware message-passing model with a GRU-style update to mirror the spirit of the paper without reproducing the full original architecture or paper-specific tuning.
