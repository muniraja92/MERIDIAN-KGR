# MERIDIAN-KGR: decomposing the gains of a validation-calibrated ensemble of post-processed BPR models

This repository accompanies the article *MERIDIAN-KGR: Decomposing the Gains of a Validation-Calibrated Ensemble of Post-Processed BPR Models for Top-N Recommendation*. It contains the code, the sampled negative candidates of every seed, SHA-256 checksums of the frozen split, the knowledge graph and the complete candidate sets, the seed mappings, the per-seed summaries and the per-user outputs behind every table, figure and paired test in the article and its Supplementary Material.

**Data licence.** The MovieLens-1M licence does not allow the ratings to be redistributed, so no ratings, interactions or held-out items are included here. `code/rebuild_artifacts.py` recreates the exact frozen split, knowledge-graph triples and complete candidate sets from your own copy of MovieLens-1M and verifies every one of them against `checksums.json`. Please cite Harper and Konstan (2015) when you use the data.

## Contents

| Path | Content |
|---|---|
| `code/meridian_orig.py` | The original research implementation (an unpublished prototype), unchanged. SHA-256: `18255d6c838a5e3106650c97ae63f5abc8ed372090ff359e194bba21f0a47f9c` |
| `code/run_audit.py` | Main harness: validation-only ensemble selection, raw-base controls, ablations, ItemKNN, EASE, BPR-MF, sampled and full-catalogue evaluation |
| `code/lightgcn.py` | LightGCN trained through its propagation (PyTorch, early stopping on validation) |
| `code/knn_ext.py` | Extended ItemKNN neighbourhood grid (reproduces the stored k = 100 result before extending) |
| `code/revision_exps.py` | Revision controls: five-seed ensemble of identically configured BPR models, fixed- and re-selected-weight post-processing contrasts, score-normalised ensembles, TPDC recency controls, filtered negatives, non-overlapping member seeds, negative-sampling counts, timings |
| `code/build_outputs.py`, `code/build_supp.py`, `code/build_rev.py`, `code/gen_pgf.py` | Generate every table, macro and figure of the article and supplement from the run files |
| `code/rebuild_artifacts.py` | Rebuilds the frozen split, the knowledge-graph triples and the complete candidate sets from MovieLens-1M and verifies them against `checksums.json` |
| `code/export_artifacts.py` | Exports the artefacts from a full run and checks that the exported candidates reproduce the stored results |
| `code/run_rev_chain.sh` | Runs the revision experiments for a list of seeds |
| `code/time_stages.py`, `code/make_mainrefs.py` | Stage timings for the complexity table; cross-document references for the supplement |
| `results/timing.json` | Measured stage times |
| `checksums.json` | SHA-256 checksums of the frozen split (train, validation, test), the 1,096,362 knowledge-graph triples and the positives and negatives of every candidate set |
| `candidates/seed*.npz` | The 99 sampled negatives per user of the validation and test candidate sets for each seed; the positive is each user's held-out item, restored by `code/rebuild_artifacts.py` |
| `seed_mapping.json` | Candidate, tie-breaking and member seeds for every run, under the original and the non-overlapping mapping |
| `results/seed*/` | Per-seed summaries (`*.json`) and per-user outputs (`*.npz`) used by the paired tests |

## Reproducing the results

1. Python 3.13 with NumPy 2.5, SciPy 1.18, pandas and PyTorch 2.5 (CPU). Download MovieLens-1M from https://grouplens.org/datasets/movielens/1m/ (MD5 of `ml-1m.zip`: `c4d9eecfca2ab87c1945afe126590906`) and unpack it so that `data/ml-1m/ratings.dat` exists; `data` is the `DATA_DIR` argument below. `python -I code/rebuild_artifacts.py data .` then rebuilds the split, the graph and the complete candidate sets into `rebuilt/` and checks them against `checksums.json` (about two minutes; verified with pandas 3.0, whose sort order decides the order of simultaneous ratings). The first run of the harness caches the processed split and graph in `runs/cache_data_kg.pkl`.
2. For each seed `s` in 42–46: `python -I code/run_audit.py s data runs/seed{s}`, then `python -I code/lightgcn.py s data runs/seed{s}`, `python -I code/knn_ext.py s data runs/seed{s}`, and `code/run_rev_chain.sh orig s` and `code/run_rev_chain.sh indep s`. `python -I code/time_stages.py data runs runs/timing.json` measures the stage times.
3. `python -I code/build_outputs.py runs paper`, `python -I code/build_supp.py runs paper/supplementary`, `python -I code/build_rev.py runs paper` and `python -I code/gen_pgf.py runs paper/figures` regenerate the tables, macros and figures; `python -I code/export_artifacts.py runs .` exports the complete artefacts of a full run (including the rated items, which must not be redistributed) and checks them against the stored results.

The revision script asserts that it reproduces the stored ensemble and BPR-MF results bit for bit before running any new control. One seed of the main harness takes about six minutes on two CPU cores, one seed of the revision experiments about eleven minutes, and one LightGCN run 44–56 minutes.

## Notes on the audited implementation

The original implementation is kept unchanged so that its behaviour can be audited. Its shared BPR trainer does not filter negatives against observed items, the split does not break timestamp ties explicitly, the knowledge-graph adjacency accumulates duplicate triples as edge weights, and member seeds are derived from the run seed by fixed offsets, so neighbouring runs share member seeds. The article documents each of these choices and reports controls for them.
