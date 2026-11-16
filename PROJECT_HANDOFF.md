# REDICTA Project Handoff

This document summarizes the project goals, decisions, implemented work, key technical findings, and current state so another AI assistant or collaborator can continue from the same context without losing progress.

## 1. Original user goal

The project is a rural microfinance take-up prediction task using Banerjee et al. village network data.

Main objectives:
- Predict household-level take-up / adoption decisions in rural Indian villages.
- Use graph-based methods and compare them against tabular baselines.
- Be honest and reproducible, without chasing a specific paper score.
- Keep evaluation realistic by avoiding data leakage across villages.

The overall project is inspired by an IEEE Access-style relation-aware graph approach, but the goal was not to reproduce the paper exactly; rather, it was to build a fair comparison and document the honest performance achieved by different model families.

## 2. Project structure and intended workflow

The workspace contains:
- `src/` for modeling and benchmark code
- `src/data/` for raw-data inspection and graph building
- `src/models/` for tabular and graph model implementations
- `tests/` for data and model verification
- `reports/` for benchmark outputs
- `docs/` for methodological notes
- `data/raw/` with the Banerjee replication data
- `data/processed/` with the final graph artifact

The intended task sequence was:
1. Validate and understand the raw Banerjee data contract.
2. Build a richer tabular benchmark to establish a ceiling.
3. Build graph representations and compare GNN baselines.
4. Add a simplified relation-aware message-passing model inspired by the RSP paper.
5. Write honest documentation and keep the repo reproducible.

## 3. Key decisions made during the project

### 3.1 Village-level holdout evaluation
- Use village-level folds rather than random household splits.
- This avoids leakage because households from the same village appear in both train and test if random splitting is used.
- All model comparisons use the same cross-village split protocol.

### 3.2 Honest comparison philosophy
- The project does not target a single paper score.
- The benchmark is measured under consistent conditions and reported plainly.
- The goal is to understand relative model behavior rather than force a particular result.

### 3.3 Raw sentinel handling
- Raw data contains missing-value encodings such as negative sentinel codes.
- These were treated as missing values before aggregation and modeling.
- This prevents mislabeled/invalid values from being used as real numeric features.

### 3.4 Explicit data contract validation
- The household-level and individual-level raw data do not align strictly one-to-one.
- There are duplicate rows and irregular household entries in the raw data.
- The project validated these issues before building models rather than assuming a perfect join.

### 3.5 Graph modeling and evaluation
- Build household graphs where nodes represent households.
- Use relation-specific edges to encode network structure.
- Keep all model families under the same evaluation scheme and metrics.

### 3.6 Simplified RSP-inspired model
- The project includes a lightweight relation-aware message-passing model rather than a full reimplementation of the original paper.
- It captures the spirit of relation-aware message passing and GRU-like updates while staying smaller and more maintainable.

## 4. Steps taken and implemented work

### Step 1: Data validation and raw inspection
- Inspected the raw Banerjee data contract.
- Confirmed the raw tables do not always match in a clean household-wise way.
- Identified sentinel values and duplicate/malformed rows.
- Implemented validation logic in the data pipeline to handle those issues explicitly.

### Step 2: Graph data construction
- Built the processed village graph data artifact from the raw network and demographics data.
- Structured the data as a PyG-style graph bundle with household nodes and relation-specific edges.
- Ensured features, labels, and village identifiers match the expected project contract.
- Verified the graph data integrity via tests.

### Step 3: Tabular baseline benchmark
- Implemented a richer tabular ladder to establish a model ceiling.
- Included feature sets spanning raw covariates, household aggregates, degree features, and neighbor-mean features.
- Evaluated the tabular models under village-level CV.
- Saved benchmark results under `reports/`.

### Step 4: Graph model implementations
- Implemented heterogenous graph networks using PyG primitives.
- Added support for `sage` and `gat` model variants.
- Kept the model interface small and consistent for evaluation.

### Step 5: RSP-style model implementation
- Created a simplified relation-aware message-passing model in `src/models/rsp.py`.
- The model uses relation-specific projections, attention weighting, and a GRU-style update.
- It was added to the model package exports and tested with a real finite-output regression check.

### Step 6: Testing and verification
- Added and ran graph/data validation tests.
- Added model tests to ensure the model contracts are stable.
- Fixed tensor-shape issues in the RSP aggregation step when the first pass exposed a bug.
- Verified everything passes with pytest.

### Step 7: Documentation and handoff
- Wrote the project overview and project decisions in `README.md` and `docs/decisions.md`.
- Added a structured summary here so another agent can continue with minimal confusion.

## 5. Relevant files in the project

Key files:
- `src/data/graph_builder.py` — graph construction pipeline
- `src/data/inspect_raw.py` — raw data inspection and validation
- `src/baselines_tabular.py` — original baseline benchmark
- `src/baselines_tabular_v2.py` — richer benchmark and final tabular ceiling
- `src/models/hetero_gnn.py` — hetero graph neural model
- `src/models/rsp.py` — simplified RSP-inspired model
- `src/train_gnn.py` — training and evaluation scaffold
- `tests/test_graph.py` — graph data validation tests
- `tests/test_models.py` — model contract tests
- `README.md` — overview and reproduction guide
- `docs/decisions.md` — core project decisions
- `reports/baselines_tabular.txt` and `reports/baselines_tabular_v2.txt` — benchmark outputs

## 6. Current verified state

As of the last verification run, the project passes its relevant regression tests:
- `10 passed`
- `pytest` exit code: `0`

This means the graph pipeline and model-contract checks are functioning in the current workspace state.

## 7. Current project status

The project is in a good handoff state for continued work. The main tasks are effectively complete from a repo-readiness perspective:
- raw data validated
- graph construction implemented
- tabular benchmark implemented
- graph models implemented
- RSP-inspired model implemented
- documentation drafted
- tests passing

The next possible phase is deeper model benchmarking or tuning, but it is not required to restore project readiness.

## 8. Guidance for the next assistant

When continuing work, keep these principles in mind:
- Do not split on households within village; use whole-village validation folds.
- Preserve the honest benchmark and compare under the same protocol.
- Keep the raw-data validation logic explicit and do not silently assume cleaned data.
- Avoid paper-score chasing; report the actual result under the project’s strict protocol.
- Validate with the same `pytest` checks after any changes.

## 9. Short summary for continuation

The project goal is to compare tabular, hetero-graph, and relation-aware graph models for microfinance take-up with a clean village-level evaluation setup. The repo has been built around that principle, the data contract has been validated, the tabular benchmark is in place, graph models are implemented, and the project passes the relevant validation tests.
