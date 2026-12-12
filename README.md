# ipf-ev-wnt-analysis

Analysis code and result artefacts for the preprint *"Identifiability-first estimation with
pre-registered abstention: a transferable rigour layer for quantitative bioscience, illustrated
on extracellular-vesicle-borne Wnt signalling in the IPF alveolar niche."*

This repository is the study-specific companion to the reusable rigour-layer package
[**preflight**](https://github.com/AKULA-PRASAD/preflight) (PyPI: `preflight-sci`). `preflight`
is the domain-agnostic core (locking, calibration-aware bootstrap, calibrated abstention,
fail-closed gates); this repository is the concrete IPF application built on top of it — the
locked estimators, the structural-identifiability analysis, the public-data target verification,
and the result files the manuscript reports.

> **Preprint:** link / DOI to be added on posting.
> **What the application found:** an **honest negative** — the candidate WNT3A → aberrant-basaloid
> edge did not survive an independent, controlled third-cohort test, which redirected the project
> toward a sharper experiment rather than a convenient claim. Negative and null results are
> reported here as prominently as any positive.

## What this backs

| Manuscript section | Code | Result artefact |
|---|---|---|
| §3 Structural identifiability | `src/hdt_phase1/vesicle_model.py`, `analysis/01_structural_identifiability.py`, `analysis/02_profile_likelihood.py` | `results/structural_identifiability.json`, `results/profile_likelihood.json`, `results/figures/profile_likelihood.png` |
| §4–6 Locked estimators, calibration, abstention | `src/hdt_phase1/ev_fraction_pipeline.py`, `src/hdt_phase1/ev_perturbation_pipeline.py`, `analysis/p2_lock_ev_fraction_pipeline.py`, `analysis/p2_lock_ev_perturbation_pipeline.py` | `results/p2_design/pipeline_validation.json`, `results/p2_design/perturbation_validation.json` |
| §7 Candidate edge (grading) | `analysis/wp3_run_liana.py`, `analysis/wp3_grade_edges.py` | `results/wp3/graded_edges*.csv` |
| §7 Honest negative (3rd-cohort test) | `analysis/p2_verify_target_reyfman.py` | `results/p2_verify/verification.json` |
| §7 Spatial co-localisation | `analysis/wp2_spatial_colocalization.py`, `analysis/wp2_xenium_adjacency.py` | `results/wp2_spatial/` |

Additional supporting documents are in `docs/`: the structural-identifiability proof
(`identifiability_proof.md`), the ligand–receptor grading report (`WP3_results.md`), the spatial
report (`WP2_SPATIAL_results.md`), and the pre-registered verification brief
(`P2_WP5_target_verification_brief.md`).

## Layout

```
src/hdt_phase1/   model + locked estimators (importable package)
analysis/         runnable analysis scripts (numbered / work-package prefixed)
tests/            test suite, including fingerprint-drift (lock) assertions
results/          locked result artefacts: JSON, CSV, figures
docs/             identifiability proof + selected result/brief documents
```

## Reproduce

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m pytest -q          # 50 tests, incl. lock assertions
```

The identifiability analysis and the synthetic-data validation are self-contained and need no
external data:

```bash
PYTHONPATH=src python analysis/01_structural_identifiability.py
PYTHONPATH=src python analysis/02_profile_likelihood.py
PYTHONPATH=src python analysis/p2_lock_ev_fraction_pipeline.py
PYTHONPATH=src python analysis/p2_lock_ev_perturbation_pipeline.py
```

The single-cell / spatial steps (`wp1_*`, `wp3_*`, `wp2_*`, `p2_verify_*`) require the public
datasets below to be downloaded first; see each script's header for the expected inputs. Large
LIANA intermediates (`results/wp3/liana_*.csv`, `results/wp3/meanexpr_*.csv.gz`) are not committed
— regenerate them with `analysis/wp3_run_liana.py`. The graded output (`results/wp3/graded_edges*.csv`)
is committed.

## Data availability

All data are public, reused under their original terms; no new data were generated. Gene
Expression Omnibus accessions:

- **GSE135893** (Habermann et al., 2020) — IPF single-cell, selection cohort
- **GSE136831** (Adams et al., 2020) — IPF single-cell, selection cohort
- **GSE122960** (Reyfman et al., 2019) — IPF single-cell, independent verification cohort
- **GSE292956** — 10x Visium spatial
- **GSE250346** — Xenium spatial

Only derived/aggregated artefacts (summary statistics, grading tables, validation JSON) are
included here; no individual-level raw data are redistributed.

## Relationship to `preflight`

The reusable rigour layer is released separately as [`preflight`](https://github.com/AKULA-PRASAD/preflight)
so it carries none of this study's biology. The estimators here are the locked, concrete
instances of that generic machinery.

## Citing

If you use this code, please cite the preprint (details to be added on posting). A
`CITATION.cff` is included and will be updated with the DOI.

## License

MIT (see `LICENSE`).

## Note on authorship

Portions of the code and documentation were developed with the assistance of a large language
model (Anthropic Claude) under the author's direction and review. The model is a tool, not an
author; the author is responsible for all content, including every quantitative result. All
bibliographic references in the manuscript were individually verified against primary sources.
