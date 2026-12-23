# Governed slice auditing and targeted retraining

This directory contains the source-cohort analyses for the revised study. The experiment map in Table 3 separates fixed-rule repair from discovery inside grouped training folds. Use the results in this directory for the revised analyses. Other project directories describe separate experiments.

The [output map](OUTPUT_MAP.csv) links manuscript exhibits to the relevant files. Start in [Aggregates](Aggregates/) to inspect the results. Refitting requires local source inputs.

## Guide to the results

- Comparators contains the adapted 05b searches for Tables 6 and 8. The five fixed phenotypes are defined in Appendix A9.
- Registry contains the distinct-rule audit, 39 coefficient combinations and full-cohort results for Tables 9–10.
- Locked reports the five development, validation and test splits. Both arms in the primary split selected 0.315.
- Nested and Thresholds describe 376 candidate rules evaluated within grouped training folds. Prevalence reports the sensitivity of the top five to four admission proportions. A target of 0 denotes the empirical mix.
- Robust contains the fixed-rule experiment with training-only selection. Its minimum over 15 rules and its worst-decile loss represent separate endpoints.
- Construct reports induced underrepresentation experiments. Transport includes source rankings and aggregate NHAMCS results.

The clinical predicate for an unclassified presentation with three or more missing vital fields is distinct from the error-guided predicate requiring two. Only the matching abdominal-pain and chronic-kidney-disease rules have dual provenance in the fixed-rule runs. The invalid raw temperature predicate is excluded before fixed-rule scaling.

## Local input requirements

Use a separate Python 3.12 environment. From the repository root run `python -m pip install -r R1/requirements.txt`. The root requirements describe the initial workflow. Follow [Source cohort and field definitions](SOURCE.md) to generate the cleaned CSV before fitting. The revised scripts expect R1 beside basic_slice_prem. The scripts use the project input layout and require locally generated source files. No encounter records are included.

- basic_slice_prem/Data/Raw requires triage_cleaned_working.csv and approved_slice_registry_FINAL.csv.
- basic_slice_prem/Notebooks requires triage_train_diagnostics.csv, slice_membership.csv, df_with_diagnostics.csv, slice_harm.csv, nb8_asap_candidate_pool_with_ablations.csv and nb8_asap_constrained_weight_grid_summary.csv from the original workflow. Preserve source row order.
- Nested discovery and the construct analysis require the cleaned source data. Locked and registry analyses also require the corresponding definitions and generated files.

## Running the source analyses

Run from the R1 directory with a fresh output directory for each distinct protocol. Checkpoints are specific to the code and protocol files used to produce them.

```
python R1_Work/locked.py
python R1_Work/registry.py
python R1_Work/tree_check.py
python Code/independent_discovery.py
python R1_Work/prevalence.py
python Code/aggregate_independent_discovery.py
python Code/independent_discovery_comparator_intervals.py
python Code/threshold_sensitivity.py
python Code/profile_refit.py 1 1
python Code/construct_matched.py
python R1_Work/robust.py run
python R1_Work/robust.py summarize
python R1_Work/uncertainty.py
```

For the diagnostic-tree check, use the original development diagnostics in source order. The script fits three trees with each set of temperature flags and checks that leaf partitions and predicted probabilities are identical. The profile-refit arguments select the first replicate and step size, covering replicates 1 through 50.

## Figures 3 and 4

Run python R1_Work/figures34.py with ReportLab, pypdfium2, Pillow and Windows Arial fonts. In a clean copy it reads the five required aggregate CSVs in Aggregates/Registry/. A completed local registry run takes precedence. The reference top ten recur in 38 of 39 weight combinations. The minimum AUPRC is 0.5314 for ERM and 0.5729 for P3.

## Figure 9 and Appendices A12–A13

For the 16 fixed definitions in Appendix A12, see the function `reconstruct_membership` in [locked.py](R1_Work/locked.py) and the [membership check](Aggregates/Locked/membership_alignment_audit.csv). The check includes the archived temperature flag. Fixed-registry selection excludes this flag before scaling.

[Figure 9 results](Aggregates/Construct/construct_matched.csv) report the validation rank, the three selected rules and paired test metrics. The ranking includes the target rule without identifying it as the target. A rank of 1–3 allows direct selection. The fraction in each cell of Figure 9 counts retained target admissions matching at least one selected rule, divided by all retained target admissions. Multiple matches count once in this fraction. Repair success is evaluated on the held-out test set, independently of rank.

To reproduce the fractions and check the success decisions against the archived results, run the following from the R1 directory with the ordered source file described in [SOURCE.md](SOURCE.md).

    python -B Code/verify_figure9.py

This reads the matched comparison results and reconstructs the fitting partitions and removals from the source data. It writes a local aggregate CSV in the ignored Local_Outputs directory. Keep small subgroup counts local. The check does not refit models. To repeat the fits, run Code/construct_matched.py with the recorded versions, seed 20260828 and three workers for XGBoost. A single-worker run can change an individual rank. Reruns write to Experiments/construct_matched.csv within R1.

## NHAMCS intervals

From R1 run `python Code/nhamcs_intervals.py /private/path/predictions.csv`. The script starts from frozen probabilities, without refitting. Results in Experiments/NHAMCS can be compared with Aggregates/Transport/nhamcs_paired.csv and nhamcs_precision.csv. The initial external validation script in the root Code directory uses a different protocol.

Use one row per encounter, arm and model. Include model (Logistic Regression, Random Forest, XGBoost or LightGBM), arm (ERM or BASiC_ASAP), source_row (visit key), profile_group (exact 15-predictor profile key), y (admission 1 or discharge 0) and probability (0 to 1). Use the same 12,598 visits and 12,364 profiles across arms. Keep the original profile keys to reproduce the random draws.

The same sampled profile counts weight both arms. The first 500 draws estimate paired average precision differences and calibration intervals. Extending the sequence to 5,000 draws assesses interval stability for average precision. This routine does not derive the input predictions from the CDC file. The release supplies aggregate results, without encounter predictions or restricted site outputs.

## Reproducibility

The model helper functions are extracted from the project implementation. Paths and the protocol file are adapted for this directory. Aggregates are supplied as reference results. Local code can produce encounter-level files. Keep the runtime output directories private.
