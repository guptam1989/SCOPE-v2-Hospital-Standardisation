# SCOPE-v2: Identifiability-Gated Per-Hospital Standardisation of Frozen Medical Foundation Encoders

Code, job scripts, dated plans and pre-specified protocols, and result files for the paper
"Identifiability-Gated Per-Hospital Standardisation of Frozen Medical Foundation Encoders for Label-Free Adaptation to
Unseen Hospitals" (P. Sharma and V. Sharma).

## Contents
- `code/` analysis code. The final layer is `code/scope_rev.py`; baselines are in `code/baselines.py`, statistics in
  `code/stats_rev.py`, the decomposition in `code/decomp.py`, and the control analyses in `code/controls.py`.
  Files ending in `_preE` or `_preF` are earlier versions kept for the record.
- `jobs/` PBS job scripts as run on the cluster. Replace `$FRAGMM_DIR` (project directory) and `$WORK_DIR` with your
  own paths. PBS does not expand variables in `#PBS -o`, so edit those lines too.
- `plans/` the design note of the final layer, the dated pre-specified protocols (fundus, glaucoma, chest radiographs) with
  their amendments, and the dated plans of the exploratory analyses.
- `results/`, `results_rev/` result files (CSV/JSON) from which every table and figure of the paper is generated.
- `figures/` figure files.

## Data
All datasets are public and were streamed from their providers; no image data are included here. Extracted
embeddings are not included because of their size.

## Requirements
See `requirements.txt`. GPU feature extraction used one multi-instance partition of an NVIDIA H100.

## Licence
MIT, see `LICENSE`.
