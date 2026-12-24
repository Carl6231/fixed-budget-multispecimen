# Fixed-Budget Multi-Specimen Prediction in Quantitative Pathology

Deterministic theory verification, Monte Carlo simulation, empirical benchmark, and figure-generation code accompanying the manuscript:

> **Estimating the predictive value of a second specimen at a fixed sampling budget in quantitative pathology**  
> Na Li, Jingwu Chen, Shan Liu, and Nansong Xu

## Repository Structure

- `theory/` — Closed-form mathematical verification, shared-partition simulations, and small-sample confidence interval coverage simulations:
  - `derive_and_simulate.py` → `phase_diagram.csv`, `verification_summary.json` (Theorems 1–5 and finite-$R$ identities)
  - `run_track_b_theory.py` → `shared_partition_vs_indep.csv`, `ci_coverage_sim.csv`, `track_b_verification.json`
  - `run_vc_blup_coverage_sim.py` → `vc_blup_coverage_sim.csv`, `vc_blup_coverage_summary.json` (4,000-cohort targeted empirical-pipeline coverage simulation)
- `empirical/` — Multi-cohort evaluation scripts, C++ partition enumeration, and derived summary tables across CPTAC-CCRCC, NeoTRIP, Zürich, FDZS-1, and PUCH:
  - `run_empirical_audit.py` & `partition_overlap.cpp` (exact partition enumeration and role-separated mismatch audits)
  - `run_lopo_blup.py` (leave-one-patient-out variance-component empirical Bayes and OLS evaluation with full-refit delete-1 jackknife inference)
  - Derived summary tables: `cohort_summary.csv`, `lopo_blup_results.csv`, `puch_discrepancy_audit.csv`, `fixed_ref_role_swaps.csv`, `single_vs_double_partitions.csv`, `undiluted_single_swaps.csv`
- `positioning/` — Structured literature audit table (`audited_papers.csv`), `panel_d_ratio_jackknife.csv`, and publication figure scripts:
  - Main figures: `plot_track_b_figure.py` (Figure 1), `plot_fig2_fig5.py` (Figures 2 and 5), `plot_fig3_fig4.py` (Figures 3 and 4)
  - Supporting figures: `plot_supp_s1_s2.py` (Figures S1 and S2), `plot_supp_s3_s4.py` (Figures S3 and S4)
  - Graphical abstract: `plot_graphical_abstract.py`

## Environment & Reproduction

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Theory verification and coverage simulations (fully self-contained)
python -B -W error theory/derive_and_simulate.py
python -B -W error theory/run_track_b_theory.py
python -B -W error theory/run_vc_blup_coverage_sim.py

# 2. Regenerate all main figures, supporting figures, and graphical abstract from included summary CSVs
python -B -W error positioning/plot_track_b_figure.py
python -B -W error positioning/plot_fig2_fig5.py
python -B -W error positioning/plot_fig3_fig4.py
python -B -W error positioning/plot_supp_s1_s2.py
python -B -W error positioning/plot_supp_s3_s4.py
python -B -W error positioning/plot_graphical_abstract.py
```

### Upstream Cohort Data
Re-running `empirical/run_empirical_audit.py` and `empirical/run_lopo_blup.py` from raw cell-level / slide-level tables requires downloading the five publicly available de-identified source cohorts from their respective primary publications (CPTAC-CCRCC, NeoTRIP, Zürich, FDZS-1, and PUCH; see Data Availability and Supporting Information Part S4) and compiling `empirical/partition_overlap.cpp` (`g++ -O3 -std=c++17 empirical/partition_overlap.cpp -o empirical/partition_overlap`). All derived cohort-level summary tables needed to reproduce every reported table and figure are included directly in this repository.

## License
MIT License (code); derived summary tables retain the license terms of their respective source publications.
